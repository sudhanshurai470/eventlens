"""
EventLens CLI — the demo entry point.

Examples:
  # natural language (planner LLM extracts ticker + date)
  python app.py "How did NVDA's 2024-02-21 earnings move the stock?"

  # explicit params (skips the planner LLM)
  python app.py --ticker NVDA --date 2024-02-22 --label "Q4 earnings"

  # market-confounded demo case (raw move mostly market, not the event)
  python app.py --ticker AAPL --date 2024-05-03 --label "Q2 earnings"
"""

from __future__ import annotations

import argparse
import sys

try:  # load API keys (OPENAI_API_KEY / ARIZE_*) from a local .env if python-dotenv is available
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from graph import build_graph
from tracing import maybe_start_tracing


def _fmt_pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def print_report(state: dict) -> None:
    r = state["result"]
    v = state.get("verify", {})
    print("\n" + "=" * 66)
    print(f"  EVENT STUDY — {state['ticker']}  ·  {state.get('event_label','') or 'event'}")
    print(f"  Event date {r['event_date']}  ·  Benchmark {state.get('benchmark','SPY')}"
          f"  ·  Window {r['event_window']}  ·  Est. {r['estimation_days']}d")
    if state.get("resolved_event"):
        re_ = state["resolved_event"]
        print(f"  (auto-discovered from EDGAR — latest 8-K {re_['date']}: {re_['label']})")
    print("=" * 66)
    print(f"  Raw move (event window)      {_fmt_pct(r['raw_return']):>10}")
    print(f"  Expected (market model, β={r['beta']:.2f}) {_fmt_pct(r['expected_return']):>10}")
    print(f"  {'-'*44}")
    print(f"  ABNORMAL return (CAR)        {_fmt_pct(r['car']):>10}")
    print(f"  t = {r['t_stat']:.2f}   p = {r['p_value']:.4f}   "
          f"{'SIGNIFICANT @5%' if r['significant_05'] else 'not significant @5%'}")
    print("=" * 66)
    print("\n  BRIEF")
    print("  " + "\n  ".join(state["brief"].strip().splitlines()))
    ev = state.get("evals", {})
    print("\n  EVAL LAYER — 3 honesty checks")
    for c in ev.get("checks", []):
        tag = "PASS" if c["passed"] else "FLAG"
        print(f"  [{tag}] {c['name']:<14} {c['detail']}")
    print(f"  {'-'*44}")
    overall = "PASS" if ev.get("passed_all") else "FLAG"
    print(f"  OVERALL: {overall}   (score {ev.get('score', 0)})")
    print()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="EventLens — event-study agent")
    ap.add_argument("request", nargs="?", help="natural-language request")
    ap.add_argument("--ticker")
    ap.add_argument("--date", help="event date YYYY-MM-DD")
    ap.add_argument("--label", default="")
    ap.add_argument("--benchmark", default="SPY")
    ap.add_argument("--pre", type=int, default=-1)
    ap.add_argument("--post", type=int, default=5)
    ap.add_argument("--refresh", action="store_true",
                    help="ignore cache and re-fetch live (then re-cache)")
    ap.add_argument("--source", default="auto", choices=["auto", "stooq", "yfinance"],
                    help="live data source when the cache misses (default: auto = stooq then yfinance)")
    args = ap.parse_args(argv)

    if not args.request and not args.ticker:
        ap.error("provide a request string, or --ticker "
                 "(with optional --date; omit the date to auto-find the latest 8-K)")

    maybe_start_tracing()  # no-op unless PHOENIX_ENABLED=1

    graph = build_graph()
    state: dict = {
        "request": args.request or "",
        "benchmark": args.benchmark,
        "event_label": args.label,
        "event_window": (args.pre, args.post),
        "refresh": args.refresh,
        "source": args.source,
    }
    if args.ticker:
        state["ticker"] = args.ticker.upper()
    if args.date:
        state["event_date"] = args.date

    final = graph.invoke(state)
    print_report(final)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
