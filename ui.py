"""
EventLens web UI — lightweight Streamlit front-end.

Run alongside the existing CLI (app.py is unchanged):
  streamlit run ui.py
"""

from __future__ import annotations

import re
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import altair as alt
import pandas as pd
import streamlit as st

from graph import build_graph
from tracing import maybe_start_tracing


@dataclass(frozen=True)
class ExampleCase:
    ticker: str
    date: str
    event: str          # concise label shown on the button
    label: str = ""     # optional longer label for the form (defaults to event)
    cached: bool = False

    @property
    def form_label(self) -> str:
        return self.label or self.event


OFFLINE_EXAMPLES = [
    ExampleCase("NVDA", "2024-02-22", "Q4 earnings beat", cached=True),
    ExampleCase("META", "2024-02-02", "Q4 earnings surge", cached=True),
    ExampleCase("AAPL", "2024-05-03", "Q2 earnings", cached=True),
    ExampleCase("NFLX", "2024-04-19", "Q1 earnings miss", cached=True),
    ExampleCase("MSFT", "2024-04-25", "Q3 earnings", cached=True),
]

MORE_EXAMPLES = [
    ExampleCase("INTC", "2024-08-01", "Layoffs announced"),
    ExampleCase("GOOGL", "2024-01-17", "Layoffs announced"),
    ExampleCase("SNAP", "2024-02-06", "Layoffs announced"),
    ExampleCase("BA", "2024-01-08", "737 door plug incident"),
    ExampleCase("SMCI", "2024-08-28", "Hindenburg report"),
    ExampleCase("COF", "2024-02-19", "Discover merger announced"),
    ExampleCase("HPE", "2024-01-18", "Juniper acquisition"),
    ExampleCase("MSFT", "2023-11-17", "OpenAI board crisis"),
    ExampleCase("DIS", "2024-04-03", "Proxy fight resolved"),
    ExampleCase("RTX", "2023-07-25", "Engine recall"),
]


# Fallback when yfinance is unreachable (offline demos + example tickers).
KNOWN_COMPANY_NAMES: dict[str, str] = {
    "AAPL": "Apple",
    "AMZN": "Amazon",
    "BA": "Boeing",
    "COIN": "Coinbase",
    "COF": "Capital One",
    "DIS": "Walt Disney",
    "GOOGL": "Alphabet",
    "HPE": "Hewlett Packard Enterprise",
    "INTC": "Intel",
    "JPM": "JPMorgan Chase",
    "META": "Meta Platforms",
    "MSFT": "Microsoft",
    "NFLX": "Netflix",
    "NVDA": "NVIDIA",
    "RTX": "RTX",
    "SMCI": "Super Micro Computer",
    "SNAP": "Snap",
    "TSLA": "Tesla",
}


def _fmt_pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def _run_study(state: dict) -> dict:
    graph = build_graph()
    return graph.invoke(state)


@st.cache_data(ttl=86_400, show_spinner=False)
def _company_name(ticker: str) -> str | None:
    try:
        import yfinance as yf

        info = yf.Ticker(ticker).info
        return info.get("longName") or info.get("shortName")
    except Exception:
        return None


def _display_company(ticker: str) -> str:
    name = _company_name(ticker) or KNOWN_COMPANY_NAMES.get(ticker.upper())
    if name:
        return f"{name} ({ticker})"
    return ticker


def _first_sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    match = re.match(r"^(.+?[.!?])(?:\s|$|\n)", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.splitlines()[0].strip()


def _apply_example(case: ExampleCase) -> None:
    st.session_state["prefill"] = {
        "ticker": case.ticker,
        "date": case.date,
        "label": case.form_label,
        "mode": "Explicit parameters",
    }


def _example_buttons(cases: list[ExampleCase], cols_per_row: int = 3) -> None:
    for row_start in range(0, len(cases), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, case in zip(cols, cases[row_start : row_start + cols_per_row]):
            suffix = " · offline" if case.cached else ""
            label = f"{case.ticker} · {case.date} · {case.event}{suffix}"
            if col.button(label, key=f"ex_{case.ticker}_{case.date}", use_container_width=True):
                _apply_example(case)
                st.rerun()


def _indexed_prices(returns: pd.Series, base: float = 100.0) -> pd.Series:
    return base * (1 + returns).cumprod()


def _render_price_chart(final: dict) -> None:
    stock = final.get("stock_returns")
    market = final.get("market_returns")
    if stock is None or market is None:
        return

    r = final["result"]
    ticker = final["ticker"]
    benchmark = final.get("benchmark", "SPY")
    ev_date = pd.Timestamp(r["event_date"])
    pre, post = r["event_window"]

    # Focused window: standard event-study practice is ~±30 trading days around
    # the event for price/return plots. The 120-day estimation window drives
    # the regression; the chart only needs enough pre-event context to see trend.
    CHART_DAYS_BEFORE = 30
    CHART_DAYS_AFTER = 15

    dates = stock.index
    event_idx = int(dates.searchsorted(ev_date, side="left"))
    ev_start = event_idx + pre
    ev_end = event_idx + post
    window_start = dates[ev_start]
    window_end = dates[ev_end]

    chart_start = max(0, event_idx - CHART_DAYS_BEFORE)
    chart_end = min(len(dates) - 1, ev_end + CHART_DAYS_AFTER)
    view_dates = dates[chart_start : chart_end + 1]
    s_view = stock.loc[view_dates]
    m_view = market.loc[view_dates]

    plot_df = pd.DataFrame(
        {
            "date": view_dates,
            ticker: _indexed_prices(s_view).to_numpy(),
            benchmark: _indexed_prices(m_view).to_numpy(),
        }
    ).melt("date", var_name="Series", value_name="Indexed price")

    lines = (
        alt.Chart(plot_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("date:T", title=""),
            y=alt.Y("Indexed price:Q", title="Indexed price (start = 100)", scale=alt.Scale(zero=False)),
            color=alt.Color("Series:N", title=""),
            tooltip=["date:T", "Series:N", alt.Tooltip("Indexed price:Q", format=".1f")],
        )
    )

    window_band = (
        alt.Chart(pd.DataFrame([{"start": window_start, "end": window_end}]))
        .mark_rect(color="#f59e0b", opacity=0.18)
        .encode(x="start:T", x2="end:T")
    )

    event_line = (
        alt.Chart(pd.DataFrame({"date": [ev_date]}))
        .mark_rule(color="#dc2626", strokeWidth=2, strokeDash=[6, 4])
        .encode(x="date:T")
    )

    chart = (window_band + lines + event_line).properties(height=320)
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        f"Focused view: {CHART_DAYS_BEFORE} trading days before the event through "
        f"{CHART_DAYS_AFTER} after the event window. "
        f"Prices rebased to 100 at the start of this window. "
        f"Orange band = event window ({pre} to +{post} trading days)."
    )


def main() -> None:
    st.set_page_config(
        page_title="EventLens",
        page_icon="📊",
        layout="centered",
    )

    st.title("EventLens")
    st.markdown(
        "EventLens measures how much a stock moved around a specific event **after "
        "accounting for normal market movement**. It fits a market model on pre-event "
        "data, then computes the **cumulative abnormal return (CAR)** over your chosen "
        "window and tests whether that move is statistically unusual. The brief below "
        "is written from those computed numbers only."
    )

    prefill = st.session_state.get("prefill", {})

    st.markdown("**Offline demos** — pre-cached earnings cases (no network needed):")
    _example_buttons(OFFLINE_EXAMPLES)

    st.markdown(
        "**More examples** — layoffs, M&A, scandals, and other news "
        "(fetched live on first run):"
    )
    _example_buttons(MORE_EXAMPLES, cols_per_row=2)

    _MODES = ["Explicit parameters", "Auto — latest 8-K", "Natural language"]
    input_mode = st.radio(
        "Input mode",
        _MODES,
        index=_MODES.index(prefill["mode"]) if prefill.get("mode") in _MODES else 0,
        horizontal=True,
        help="Explicit skips the planner LLM. Auto finds the company's latest "
             "earnings 8-K from SEC EDGAR (no date needed). Natural language uses the planner LLM.",
    )

    with st.form("eventlens_form"):
        if input_mode == "Natural language":
            request = st.text_area(
                "Question",
                placeholder='How did NVDA\'s 2024-02-22 earnings move the stock?',
                height=80,
            )
            ticker = None
            event_date = None
            event_label = ""
        elif input_mode == "Auto — latest 8-K":
            request = ""
            ticker = st.text_input(
                "Ticker",
                value=prefill.get("ticker", "NVDA"),
                max_chars=10,
            ).upper().strip()
            event_date = None
            event_label = ""
            st.caption(
                "We'll pull this company's latest earnings 8-K from SEC EDGAR "
                "and study that event — no date needed."
            )
        else:
            request = ""
            col1, col2 = st.columns(2)
            with col1:
                ticker = st.text_input(
                    "Ticker",
                    value=prefill.get("ticker", "NVDA"),
                    max_chars=10,
                ).upper().strip()
            with col2:
                event_date = st.text_input(
                    "Event date",
                    value=prefill.get("date", "2024-02-22"),
                    placeholder="YYYY-MM-DD",
                )
            event_label = st.text_input(
                "Event label (optional)",
                value=prefill.get("label", "Q4 earnings"),
                placeholder="Q4 earnings",
            )

        st.markdown("**Options**")
        opt1, opt2, opt3 = st.columns(3)
        with opt1:
            benchmark = st.selectbox("Benchmark", ["SPY", "QQQ", "IWM"], index=0)
        with opt2:
            pre = st.number_input("Days before event", value=-1, min_value=-10, max_value=0, step=1)
        with opt3:
            post = st.number_input("Days after event", value=5, min_value=0, max_value=20, step=1)

        opt4, opt5 = st.columns(2)
        with opt4:
            source = st.selectbox("Data source", ["auto", "stooq", "yfinance"], index=0)
        with opt5:
            refresh = st.checkbox("Refresh cache (re-fetch live data)")

        submitted = st.form_submit_button("Run event study", type="primary", use_container_width=True)

    if not submitted:
        return

    if input_mode == "Natural language":
        if not request.strip():
            st.error("Enter a question describing the ticker and event date.")
            return
    elif input_mode == "Auto — latest 8-K":
        if not ticker:
            st.error("Enter a ticker.")
            return
    else:
        if not ticker or not event_date:
            st.error("Ticker and event date are required.")
            return

    state: dict = {
        "request": request.strip(),
        "benchmark": benchmark,
        "event_label": event_label.strip(),
        "event_window": (int(pre), int(post)),
        "refresh": refresh,
        "source": source,
    }
    if input_mode == "Explicit parameters":
        state["ticker"] = ticker
        state["event_date"] = event_date
    elif input_mode == "Auto — latest 8-K":
        state["ticker"] = ticker  # no event_date → the EDGAR resolve node fills it

    maybe_start_tracing()

    with st.spinner("Running plan → fetch → compute → write → verify …"):
        try:
            final = _run_study(state)
        except Exception as e:
            st.error(str(e))
            return

    r = final["result"]
    v = final.get("verify", {})
    ticker = final["ticker"]
    takeaway = _first_sentence(final["brief"])

    st.divider()
    st.subheader(f"{_display_company(ticker)} · {final.get('event_label') or 'event'}")
    st.caption(
        f"Event {r['event_date']} · Benchmark {final.get('benchmark', 'SPY')} · "
        f"Window {r['event_window']} · Est. {r['estimation_days']}d"
    )
    if final.get("resolved_event"):
        _re = final["resolved_event"]
        st.caption(f"🔎 Auto-discovered from SEC EDGAR — latest 8-K {_re['date']}: {_re['label']}")

    if takeaway:
        st.markdown(f"**{takeaway}**")

    st.markdown("#### Price chart")
    _render_price_chart(final)

    m1, m2, m3 = st.columns(3)
    m1.metric("Raw move", _fmt_pct(r["raw_return"]))
    m2.metric("Expected (β model)", _fmt_pct(r["expected_return"]))
    m3.metric("Abnormal (CAR)", _fmt_pct(r["car"]))

    sig_label = "Significant @ 5%" if r["significant_05"] else "Not significant @ 5%"
    st.write(f"**β = {r['beta']:.2f}** · t = {r['t_stat']:.2f} · p = {r['p_value']:.4f} · **{sig_label}**")

    st.markdown("#### Brief")
    st.write(final["brief"])

    st.markdown("#### Eval layer — 3 honesty checks")
    ev = final.get("evals", {})
    checks = ev.get("checks", [])
    if checks:
        cols = st.columns(len(checks))
        for col, c in zip(cols, checks):
            (col.success if c["passed"] else col.error)(
                f"{'✓' if c['passed'] else '✗'} {c['name']}"
            )
        for c in checks:
            st.caption(f"**{c['name']}** — {c['detail']}")
        if ev.get("passed_all"):
            st.success(f"All checks passed (score {ev.get('score', 0)}).")
        else:
            st.warning(f"One or more checks flagged (score {ev.get('score', 0)}).")


if __name__ == "__main__":
    main()
