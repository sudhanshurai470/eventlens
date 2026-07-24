# EventLens

**An event-study research agent.** Give it a company and an event — or just a ticker — and it runs a
real market-model event study on public data and returns a plain-English brief that separates the
**event-driven move** from **market noise**, with a significance test and honest caveats.

The design principle throughout: **the LLM reasons, deterministic code computes every number, and
automatic evals police the seam** — the writer can never report a figure the math didn't produce.

> Built for the *Building Agentic AI Applications with a Problem-First Approach* capstone.

📊 **Project poster:** [`docs/index.html`](docs/index.html) — designed to be served live via GitHub Pages.

---

## Why it's not obvious
"Stock up 6% on earnings, so earnings were great" is often wrong: if the market rose 5% that week,
only ~1% was about the company. A 2% *drop* on a day the market fell 6% is actually strong
*out*performance. EventLens computes the **cumulative abnormal return (CAR)** — the move with the
market stripped out — and tests whether it exceeds the stock's normal noise (standard market-model
event study, MacKinlay / Brown-Warner).

## How it works
A LangGraph pipeline of six steps over a shared state:

```
plan → resolve → fetch → compute → write → verify
```

| Step | Type | What it does |
|------|------|--------------|
| **plan** | LLM | Extract `{ticker, date, benchmark}` from the request (skipped if a ticker is supplied). |
| **resolve** | tool | If no date, look up the company's latest earnings **8-K** on SEC EDGAR and use its date. |
| **fetch** | tool | Daily returns for the stock + benchmark, **cache-first** (stooq → yfinance, then offline CSV). |
| **compute** | tool · no LLM | Market model `R = α + β·Rₘ`, CAR over the event window, significance test. Numbers only. |
| **write** | LLM | Plain-English brief using **only** the computed numbers, with required caveats. |
| **verify** | tool · no LLM | Three deterministic evals gate the brief (below); scores logged to Arize. |

## Features
- **Deterministic event-study core** (`tools/event_study.py`) — auditable math, no LLM; self-tests by recovering a known injected shock.
- **Event auto-discovery** (`tools/edgar.py`) — pass just a ticker; the agent finds the latest earnings 8-K from SEC EDGAR (free, no key).
- **3-check eval layer** (`tools/evals.py`) — every brief is scored on **faithfulness** (no untraceable numbers), **caveat-present**, and **no-overclaim** (no causal language). Logged to **Arize** when configured.
- **Two interfaces** — a CLI (`app.py`) and a Streamlit web UI (`ui.py`) over the same pipeline.
- **Cache-first data** — demos run fully offline and can't be broken by a rate-limit.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add your OPENAI_API_KEY (+ optional ARIZE_* creds)
```

```bash
# 1) validate the math — no API key, no network
python tools/event_study.py

# 2) auto mode — just a ticker (EDGAR finds the latest earnings 8-K)
python app.py --ticker META

# 3) explicit event
python app.py --ticker NVDA --date 2024-02-22 --label "Q4 earnings"

# 4) natural language (planner LLM extracts ticker + date)
python app.py "How did NVDA's 2024-02-22 earnings move the stock?"

# 5) web UI
streamlit run ui.py
```

`OPENAI_API_KEY` is required for the plan/write steps (`gpt-4o-mini` by default). Arize tracing
auto-enables when `ARIZE_SPACE_ID` + `ARIZE_API_KEY` are set, and is a no-op otherwise.

## Example results (raw move ≠ abnormal move)
| Command | Raw | Abnormal (CAR) | Significant? | Takeaway |
|---|---|---|---|---|
| `--ticker META --date 2024-02-02` | +20.2% | +13.7% | yes | genuine large event |
| `--ticker AAPL --date 2024-05-03` | +8.2% | +5.4% | **no** | raw **overstates** — a market rally did much of it |
| `--ticker NFLX --date 2024-04-19` | −8.3% | **−12.2%** | yes | raw **understates** — market was up, true damage worse |

## Reliable demos (cache-first)
The first fetch for a `(ticker, benchmark, date)` is saved to `cache/` and every later run reads that
CSV with no network. Seed a case once, then it's offline and deterministic:
```bash
python tools/market_data.py NVDA 2024-02-22 SPY     # fetch live once → caches it
```
If both data sources are blocked, drop a hand-made `cache/TICKER_BENCH_YYYY-MM-DD.csv` with columns
`date,stock,market` (daily simple returns). The math doesn't care where the returns came from.

## Project structure
```
app.py                CLI entry point
ui.py                 Streamlit web UI
graph.py              the LangGraph agent (6 nodes + the writer prompt)
tracing.py            optional Arize / OpenTelemetry tracing (no-op if unconfigured)
tools/
  event_study.py      the math: market model, CAR, significance (+ self-test)
  market_data.py      cache-first data fetcher (stooq → yfinance)
  edgar.py            SEC EDGAR event auto-discovery (+ self-test)
  evals.py            the 3 deterministic honesty checks (+ self-test)
cache/                seeded demo cases (public data) — offline reproducibility
docs/index.html       the project poster (served via GitHub Pages)
```

## Roadmap
- **Precedent RAG** — a vector store of past events for "similar filings moved this name ~X% historically."
- **Sector-ETF benchmark** — benchmark vs XLK/XLE/XLV, not just SPY, so "abnormal" means beyond the sector.
- **Autonomous, portfolio-scale** — a watchlist orchestrator with Quant / Writer / **Critic** agents and per-ticker memory.

## Stack
Python 3.11 · LangGraph · LangChain · OpenAI (`gpt-4o-mini`) · pandas / numpy / scipy · Streamlit ·
Arize + OpenTelemetry. Public market data (yfinance / stooq) and SEC EDGAR — all free, no private data.

## License
MIT — see [`LICENSE`](LICENSE). Public market data only; no private data.
