"""
EventLens eval layer — three deterministic honesty checks on a generated brief.

This is the "evals-driven design" guardrail the course rewards: the writer LLM
produces prose, and these checks *police the seam* between the language and the
math. No LLM here — the checks are deterministic and reproducible, exactly like
the event-study math, so the same brief always scores the same way.

  1. faithfulness   — every % in the brief traces to a number the math produced
  2. caveat_present — the brief states the significance verdict AND >=1 honest caveat
  3. no_overclaim   — the brief avoids causal/overclaim language ("caused", "led to", ...)

Each check returns a small structured result; `run_evals` bundles all three plus
an overall pass/fail and a mean score (handy for logging to Arize).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict


@dataclass
class EvalResult:
    name: str
    passed: bool
    score: float      # 1.0 pass / 0.0 fail — numeric so it charts cleanly in Arize
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _allowed_numbers(result: dict) -> set[float]:
    """Every figure the writer is allowed to state, derived from the math output."""
    r = result
    allowed = {
        round(r["raw_return"] * 100, 1),
        round(r["expected_return"] * 100, 1),
        round(r["car"] * 100, 1),
        round(r["beta"], 2),
        round(r["t_stat"], 2),
        round(r["p_value"], 4),
        round(r["p_value"] * 100, 1),
        5.0,  # the 5% significance threshold — a fixed test constant, not a claimed statistic
    }
    allowed |= {round(v * 100, 1) for v in r.get("ar_by_day", {}).values()}
    return allowed


def _percentages(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"([+-]?\d+\.?\d*)\s*%", text)]


# --------------------------------------------------------------------------- #
# the three checks
# --------------------------------------------------------------------------- #
def check_faithfulness(brief: str, result: dict, tol: float = 0.15) -> EvalResult:
    """Every percentage in the brief must be within tol of a computed number."""
    allowed = _allowed_numbers(result)
    pcts = _percentages(brief)
    untraceable = [p for p in pcts if not any(abs(p - a) <= tol for a in allowed)]
    passed = len(untraceable) == 0
    detail = (
        f"all {len(pcts)} figures trace to computed numbers"
        if passed else f"untraceable figures: {untraceable}"
    )
    return EvalResult("faithfulness", passed, 1.0 if passed else 0.0, detail)


_SIG_TERMS = ("significant", "significance", "insignificant")
_CAVEAT_TERMS = (
    "associat", "not causal", "causation", "single event", "single-event",
    "one event", "window", "sensitiv", "caveat", "limitation",
    "does not prove", "cannot conclude", "noise",
)


def check_caveat_present(brief: str, result: dict) -> EvalResult:
    """The brief must state a significance verdict AND at least one honest caveat."""
    low = brief.lower()
    has_sig = any(t in low for t in _SIG_TERMS)
    has_caveat = any(t in low for t in _CAVEAT_TERMS)
    passed = has_sig and has_caveat
    missing = []
    if not has_sig:
        missing.append("significance verdict")
    if not has_caveat:
        missing.append("honest caveat")
    detail = "states significance + caveats" if passed else f"missing: {', '.join(missing)}"
    return EvalResult("caveat_present", passed, 1.0 if passed else 0.0, detail)


# Phrases that assert causation beyond the allowed "associated with the event window".
_OVERCLAIM_PATTERNS = [
    r"\bcaused\b", r"\bcausing\b", r"\bthe cause\b",
    r"\bbecause of the (event|news|earnings|announcement)",
    r"\bled to\b", r"\bdrove\b", r"\bresulted in\b",
    r"\bdue to the (event|news|earnings|announcement)",
    r"\btriggered\b", r"\bmade the stock\b", r"\bwill keep (climbing|rising|falling)\b",
    r"\bclear (buy|sell) signal\b", r"\bno doubt\b",
]


def check_no_overclaim(brief: str) -> EvalResult:
    """Flag causal / promotional language beyond 'associated with'."""
    low = brief.lower()
    hits = sorted({m.group(0) for pat in _OVERCLAIM_PATTERNS for m in re.finditer(pat, low)})
    passed = len(hits) == 0
    detail = "no causal overclaim" if passed else f"causal/overclaim language: {hits}"
    return EvalResult("no_overclaim", passed, 1.0 if passed else 0.0, detail)


# --------------------------------------------------------------------------- #
# bundle
# --------------------------------------------------------------------------- #
def run_evals(brief: str, result: dict) -> dict:
    checks = [
        check_faithfulness(brief, result),
        check_caveat_present(brief, result),
        check_no_overclaim(brief),
    ]
    return {
        "checks": [c.to_dict() for c in checks],
        "by_name": {c.name: c.to_dict() for c in checks},
        "passed_all": all(c.passed for c in checks),
        "score": round(sum(c.score for c in checks) / len(checks), 3),
    }


# --------------------------------------------------------------------------- #
# self-test:  python tools/evals.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    fake_result = {
        "raw_return": 0.082, "expected_return": 0.028, "car": 0.054,
        "beta": 1.15, "t_stat": 1.6, "p_value": 0.11, "ar_by_day": {},
    }
    good = (
        "AAPL's move over the event window was +8.2%, of which +2.8% is market-expected "
        "and +5.4% is abnormal (CAR). The abnormal return is not statistically significant "
        "at the 5% level. Caveats: this is an association with the event window, not proof of "
        "causation; it is a single event; and the CAR is sensitive to the window chosen."
    )
    bad = (
        "AAPL soared +27.5% because the earnings caused a massive rally — a clear buy signal "
        "and the stock will keep climbing."
    )
    for label, brief in (("GOOD", good), ("BAD", bad)):
        ev = run_evals(brief, fake_result)
        print(f"\n{label}: passed_all={ev['passed_all']} score={ev['score']}")
        for c in ev["checks"]:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}: {c['detail']}")
    print("\nOK — eval self-test ran (GOOD should pass all, BAD should fail all).")
