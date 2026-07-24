"""
EDGAR event resolver — turn a ticker into its latest material event (8-K) date.

This is the "event auto-discovery" stretch goal: instead of the user supplying a
date, the agent looks up the company's most recent **8-K** filing on SEC EDGAR
(free, no API key) and uses its filing date as the event to study.

Cache-first, exactly like market_data: the ticker->CIK map and each company's
submissions JSON are cached under cache/edgar/, so repeat runs (and the demo) work
with no network. SEC asks for a descriptive User-Agent with contact info.

Public endpoints used:
  https://www.sec.gov/files/company_tickers.json        (ticker -> CIK)
  https://data.sec.gov/submissions/CIK##########.json   (recent filings)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import requests

_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "edgar"
_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

# SEC requires a User-Agent identifying the requester (name + contact).
_HEADERS = {
    "User-Agent": os.environ.get(
        "SEC_USER_AGENT", "EventLens educational project (contact: student@example.edu)"
    ),
    "Accept-Encoding": "gzip, deflate",
}

# Common 8-K item codes -> plain-English descriptions (the "what happened").
ITEM_LABELS: dict[str, str] = {
    "1.01": "Material definitive agreement",
    "1.02": "Termination of a material agreement",
    "2.01": "Completion of acquisition/disposition",
    "2.02": "Results of operations (earnings)",
    "2.03": "New financial obligation",
    "3.01": "Notice of delisting",
    "4.01": "Change in accountant",
    "5.01": "Change in control",
    "5.02": "Officer/director change",
    "5.03": "Amendment to bylaws/charter",
    "7.01": "Regulation FD disclosure",
    "8.01": "Other event",
    "9.01": "Financial statements & exhibits",
}


def _get_json(url: str, cache_path: Path, refresh: bool = False) -> dict:
    """Cache-first JSON GET. Reads the cached copy unless refresh or missing."""
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text())
    resp = requests.get(url, headers=_HEADERS, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data))
    return data


def _cik_for_ticker(ticker: str, refresh: bool = False) -> int:
    data = _get_json(_TICKERS_URL, _CACHE_DIR / "company_tickers.json", refresh)
    t = ticker.upper()
    for row in data.values():
        if row.get("ticker", "").upper() == t:
            return int(row["cik_str"])
    raise ValueError(f"Ticker {ticker!r} not found in SEC EDGAR ticker map.")


def describe_items(items_str: str) -> str:
    """'2.02,9.01' -> 'Results of operations (earnings); Financial statements & exhibits'."""
    codes = [c.strip() for c in (items_str or "").split(",") if c.strip()]
    parts = [ITEM_LABELS.get(c, f"Item {c}") for c in codes]
    return "; ".join(dict.fromkeys(parts)) or "Material event"


def recent_8ks(ticker: str, n: int = 5, refresh: bool = False) -> list[dict]:
    """The n most recent 8-K filings for a ticker, newest first."""
    cik = _cik_for_ticker(ticker, refresh)
    subs = _get_json(
        _SUBMISSIONS_URL.format(cik=cik),
        _CACHE_DIR / f"CIK{cik:010d}.json",
        refresh,
    )
    recent = subs.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    items = recent.get("items", [])
    accns = recent.get("accessionNumber", [])

    out: list[dict] = []
    for i, form in enumerate(forms):
        if form != "8-K":
            continue
        item_str = items[i] if i < len(items) else ""
        out.append(
            {
                "ticker": ticker.upper(),
                "date": dates[i],
                "items": item_str,
                "label": f"8-K: {describe_items(item_str)}",
                "accession": accns[i] if i < len(accns) else "",
            }
        )
        if len(out) >= n:
            break
    if not out:
        raise ValueError(f"No 8-K filings found for {ticker!r} in EDGAR.")
    return out


def latest_8k(ticker: str, prefer_earnings: bool = False, refresh: bool = False) -> dict:
    """
    The most recent 8-K for a ticker. If prefer_earnings, return the most recent
    8-K that reports results of operations (item 2.02) — the cleanest event-study
    case — falling back to the latest 8-K of any kind if none is found recently.
    """
    filings = recent_8ks(ticker, n=25, refresh=refresh)
    if prefer_earnings:
        for f in filings:
            if "2.02" in (f["items"] or ""):
                return f
    return filings[0]


# --------------------------------------------------------------------------- #
# self-test / cache warmer:  python tools/edgar.py NVDA META AAPL NFLX MSFT
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys

    tickers = sys.argv[1:] or ["NVDA"]
    for tk in tickers:
        try:
            ev = latest_8k(tk)
            print(f"{tk:6} latest 8-K  {ev['date']}  ·  {ev['label']}")
        except Exception as e:
            print(f"{tk:6} ERROR: {type(e).__name__}: {e}")
