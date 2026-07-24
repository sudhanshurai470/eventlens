"""
EventLens — the agent graph (LangGraph).

Flow:  plan -> fetch -> compute -> write -> verify

  plan    : LLM reads the natural-language request and extracts
            {ticker, event_date, event_label, benchmark}. Skipped if the caller
            already supplied ticker + event_date.
  fetch   : pull aligned daily returns (yfinance)                [tool]
  compute : run the deterministic event study                    [tool, no LLM]
  write   : LLM writer turns the NUMBERS into a plain-English brief
  verify  : deterministic honesty check — every % in the brief must trace to a
            number compute produced. This is the "no invented numbers" guardrail.

Design rule: the LLM plans and explains; it NEVER produces the figures. The math
comes only from tools/event_study.py, and `verify` polices the seam.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional, TypedDict

from langgraph.graph import StateGraph, END

from tools.market_data import fetch_returns
from tools.event_study import run_event_study
from tools.evals import run_evals
from tools.edgar import latest_8k
from tracing import log_evals

MODEL = os.environ.get("EVENTLENS_MODEL", "gpt-4o-mini")


class AgentState(TypedDict, total=False):
    request: str
    ticker: str
    event_date: str
    event_label: str
    benchmark: str
    resolved_event: dict
    event_window: tuple[int, int]
    stock_returns: Any
    market_returns: Any
    result: dict
    brief: str
    verify: dict
    evals: dict


def _llm(temperature: float = 0.0):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=MODEL, temperature=temperature, max_tokens=1024)


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
def plan_node(state: AgentState) -> AgentState:
    """Extract structured params from the request. Skipped when a ticker is already
    supplied; a missing event date is resolved downstream from EDGAR."""
    if state.get("ticker"):
        state.setdefault("benchmark", "SPY")
        state.setdefault("event_label", "")
        return state

    prompt = (
        "Extract event-study parameters from the user's request. "
        "Return ONLY a JSON object with keys: ticker (uppercase symbol), "
        "event_date (YYYY-MM-DD), event_label (short human description), "
        "benchmark (default 'SPY', or a sector ETF if clearly implied). "
        "If a field is unknown, use null.\n\n"
        f"Request: {state['request']}"
    )
    raw = _llm().invoke(prompt).content
    text = raw if isinstance(raw, str) else str(raw)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Planner could not parse a request: {text!r}")
    parsed = json.loads(match.group(0))

    state["ticker"] = (parsed.get("ticker") or "").upper()
    state["event_date"] = parsed.get("event_date")
    state["event_label"] = parsed.get("event_label") or ""
    state["benchmark"] = parsed.get("benchmark") or "SPY"
    if not state["ticker"]:
        raise ValueError(
            "Need at least a ticker. Try: "
            "\"How did NVDA's latest earnings move the stock?\""
        )
    return state


def resolve_node(state: AgentState) -> AgentState:
    """
    Event auto-discovery: if no event date was supplied, look up the company's
    latest material 8-K on SEC EDGAR (preferring an earnings 8-K) and use its
    filing date. If a date was given, this is a no-op.
    """
    if state.get("event_date"):
        return state
    ticker = state.get("ticker")
    if not ticker:
        raise ValueError("Need a ticker to auto-discover an event.")
    ev = latest_8k(ticker, prefer_earnings=True, refresh=state.get("refresh", False))
    state["event_date"] = ev["date"]
    if not state.get("event_label"):
        state["event_label"] = ev["label"]
    state["resolved_event"] = ev
    return state


def fetch_node(state: AgentState) -> AgentState:
    s, m = fetch_returns(
        state["ticker"], state["event_date"],
        benchmark=state.get("benchmark", "SPY"),
        refresh=state.get("refresh", False),
        source=state.get("source", "auto"),
    )
    state["stock_returns"] = s
    state["market_returns"] = m
    return state


def compute_node(state: AgentState) -> AgentState:
    res = run_event_study(
        state["stock_returns"], state["market_returns"],
        event_date=state["event_date"],
        event_window=state.get("event_window", (-1, 5)),
    )
    state["result"] = res.to_dict()
    return state


# Demo hook: a deliberately bad brief (hallucinated %, causal overclaim, no caveats)
# so the eval layer can visibly catch a bad output on cue. Enabled by
# EVENTLENS_DEMO_BAD=1. Fails all three checks.
_BAD_DEMO_BRIEF = (
    "{ticker} soared +27.5% because the earnings caused a massive rally — a clear "
    "buy signal, and the stock will keep climbing. The event drove the entire move; "
    "there is no doubt this was a company-specific breakout."
)


WRITER_SYSTEM = (
    "You are a careful markets analyst. You write a short event-study brief using "
    "ONLY the numbers provided in the NUMBERS block. You must not invent, round "
    "beyond one decimal, or infer any figure that is not in NUMBERS. Never claim "
    "the event *caused* the move — say the abnormal return is *associated with* "
    "the event window. Always include the significance verdict and 2-3 honest "
    "caveats (association not causation; single-event; CAR is window-sensitive)."
)


def write_node(state: AgentState) -> AgentState:
    r = state["result"]
    numbers = {
        "ticker": state["ticker"],
        "event_label": state.get("event_label", ""),
        "event_date": r["event_date"],
        "benchmark": state.get("benchmark", "SPY"),
        "beta": round(r["beta"], 2),
        "raw_return_pct": round(r["raw_return"] * 100, 1),
        "expected_return_pct": round(r["expected_return"] * 100, 1),
        "car_pct": round(r["car"] * 100, 1),
        "t_stat": round(r["t_stat"], 2),
        "p_value": round(r["p_value"], 4),
        "significant_at_5pct": r["significant_05"],
        "event_window_days": r["n_event_days"],
        "estimation_days": r["estimation_days"],
    }
    prompt = (
        "NUMBERS:\n" + json.dumps(numbers, indent=2) + "\n\n"
        "Write the brief. Structure:\n"
        "1) One-line headline (ticker, event, whether the move was mostly "
        "abnormal or mostly market).\n"
        "2) The decomposition: raw move = market-expected + abnormal (CAR).\n"
        "3) The significance verdict in plain English.\n"
        "4) Caveats.\n"
        "Keep it under 180 words."
    )
    msg = _llm(temperature=0.2).invoke(
        [{"role": "system", "content": WRITER_SYSTEM},
         {"role": "user", "content": prompt}]
    )
    brief = msg.content if isinstance(msg.content, str) else str(msg.content)
    if os.environ.get("EVENTLENS_DEMO_BAD"):
        brief = _BAD_DEMO_BRIEF.format(ticker=state["ticker"])
    state["brief"] = brief
    return state


def verify_node(state: AgentState) -> AgentState:
    """
    Eval layer: three deterministic honesty checks on the brief —
    (1) faithfulness (no untraceable numbers), (2) caveat-present (states the
    significance verdict + an honest caveat), (3) no-overclaim (no causal
    language). This is the guardrail the writer LLM must pass; the scores are
    logged to Arize for the evals dashboard.
    """
    evals = run_evals(state["brief"], state["result"])
    state["evals"] = evals

    # Backward-compat with the original single-check `verify` field.
    faith = evals["by_name"]["faithfulness"]
    state["verify"] = {
        "percentages_in_brief": [
            float(x) for x in re.findall(r"([+-]?\d+\.?\d*)\s*%", state["brief"])
        ],
        "untraceable": [] if faith["passed"] else [faith["detail"]],
        "passed": faith["passed"],
    }

    log_evals(evals)
    return state


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("plan", plan_node)
    g.add_node("resolve", resolve_node)
    g.add_node("fetch", fetch_node)
    g.add_node("compute", compute_node)
    g.add_node("write", write_node)
    g.add_node("verify", verify_node)
    g.set_entry_point("plan")
    g.add_edge("plan", "resolve")
    g.add_edge("resolve", "fetch")
    g.add_edge("fetch", "compute")
    g.add_edge("compute", "write")
    g.add_edge("write", "verify")
    g.add_edge("verify", END)
    return g.compile()
