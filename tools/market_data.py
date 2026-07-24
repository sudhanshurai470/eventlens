"""
Public market-data fetcher — CACHE-FIRST, multi-source (stooq + yfinance).

fetch_returns() order of operations:
  1. If a cache CSV exists for (ticker, benchmark, event_date) and refresh=False,
     load the aligned daily returns from disk. NO network. Bulletproof for a live
     demo — the source can be down/rate-limited and the demo still runs.
  2. Otherwise fetch live. source="auto" tries **stooq** first (no key, usually
     reachable), then **yfinance**; source="stooq"/"yfinance" force one. Align
     stock+benchmark on common trading days, SAVE to cache/, and return.

Seed the cache ONCE from any machine that can reach a source, and it's offline
after that. If BOTH sources are blocked on your network, drop a hand-made CSV into
cache/ named  {TICKER}_{BENCHMARK}_{YYYY-MM-DD}.csv  with columns date,stock,market
(daily simple returns, aligned on the same trading days).

Notes:
  * stooq US symbols get a ".us" suffix automatically (NVDA -> nvda.us, SPY -> spy.us).
    Some networks/IPs hit stooq's anti-bot page — we detect it and fall through.
  * yfinance: if it returns empty, `pip install -U yfinance` (0.2.50 breaks on Yahoo's API).
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/122.0 Safari/537.36")


def _cache_path(ticker, benchmark, event_date, cache_dir=None) -> Path:
    d = Path(cache_dir) if cache_dir else CACHE_DIR
    return d / f"{ticker.upper()}_{benchmark.upper()}_{event_date}.csv"


# ---------------------------------------------------------------- sources ----
def _stooq_symbol(t: str) -> str:
    t = t.strip().lower()
    return t if "." in t else t + ".us"          # US equities/ETFs


def _daily_returns_stooq(ticker: str, start: str, end: str) -> pd.Series:
    sym = _stooq_symbol(ticker)
    url = (f"https://stooq.com/q/d/l/?s={sym}"
           f"&d1={start.replace('-', '')}&d2={end.replace('-', '')}&i=d")
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        text = r.read().decode("utf-8", "replace")
    if not text.lstrip().lower().startswith("date"):
        raise ValueError(f"stooq did not return CSV for '{sym}' "
                         f"(anti-bot/HTML page). Try source='yfinance' or seed the cache.")
    df = pd.read_csv(io.StringIO(text))
    if df.empty or "Close" not in df.columns:
        raise ValueError(f"stooq returned no rows for '{sym}'.")
    df["Date"] = pd.to_datetime(df["Date"])
    ret = df.set_index("Date").sort_index()["Close"].pct_change().dropna()
    ret.name = ticker
    return ret


def _daily_returns_yf(ticker: str, start: str, end: str) -> pd.Series:
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end,
                     progress=False, auto_adjust=True, threads=False)
    if df is None or df.empty:
        raise ValueError(f"yfinance empty for '{ticker}' — try `pip install -U yfinance`.")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index)
    ret = close.pct_change().dropna()
    ret.name = ticker
    return ret


def _fetch_one(ticker: str, start: str, end: str, source: str) -> pd.Series:
    order = {"auto": ["stooq", "yfinance"],
             "stooq": ["stooq"], "yfinance": ["yfinance"]}[source]
    errs = []
    for src in order:
        try:
            fn = _daily_returns_stooq if src == "stooq" else _daily_returns_yf
            s = fn(ticker, start, end)
            if len(s) >= 100:
                print(f"[data] {ticker} via {src} ({len(s)} days)")
                return s
            errs.append(f"{src}: only {len(s)} rows")
        except Exception as e:                     # try the next source
            errs.append(f"{src}: {type(e).__name__}: {e}")
    raise ValueError(f"could not fetch '{ticker}' — " + " | ".join(errs))


# ------------------------------------------------------------------- main ----
def fetch_returns(ticker, event_date, benchmark="SPY", lookback_days=400,
                  lookforward_days=20, cache_dir=None, refresh=False, source="auto"):
    """Return (stock_returns, market_returns) aligned on common trading days.
    Cache-first; otherwise fetch via `source` and cache the result."""
    ticker, benchmark = ticker.upper(), benchmark.upper()
    cpath = _cache_path(ticker, benchmark, event_date, cache_dir)

    if cpath.exists() and not refresh:
        c = pd.read_csv(cpath, parse_dates=["date"]).set_index("date")
        print(f"[data] using cache {cpath.name} ({len(c)} trading days)")
        return c["stock"], c["market"]

    ev = pd.Timestamp(event_date)
    start = (ev - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    end = (ev + pd.Timedelta(days=lookforward_days)).strftime("%Y-%m-%d")
    stock = _fetch_one(ticker, start, end, source)
    market = _fetch_one(benchmark, start, end, source)

    common = stock.index.intersection(market.index)
    if len(common) < 130:
        raise ValueError(f"Only {len(common)} common trading days for {ticker}/{benchmark} "
                         f"around {event_date}; need ~130+.")
    s, m = stock.loc[common], market.loc[common]

    cpath.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": s.index, "stock": s.to_numpy(), "market": m.to_numpy()}).to_csv(cpath, index=False)
    print(f"[data] cached -> {cpath.name}")
    return s, m


if __name__ == "__main__":
    # Seed the cache for a demo case:  python tools/market_data.py NVDA 2024-02-22 SPY [auto|stooq|yfinance]
    import sys
    t = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    d = sys.argv[2] if len(sys.argv) > 2 else "2024-02-22"
    b = sys.argv[3] if len(sys.argv) > 3 else "SPY"
    src = sys.argv[4] if len(sys.argv) > 4 else "auto"
    s, m = fetch_returns(t, d, benchmark=b, refresh=True, source=src)
    print(f"OK — {t}/{b} around {d}: {len(s)} trading days cached (source={src}).")
