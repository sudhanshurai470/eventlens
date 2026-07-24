"""
Deterministic event-study math — the rigorous core of EventLens.

No LLM here. Given a stock's returns and a market benchmark's returns around an
event, this computes:
  - a market model  R_stock = alpha + beta * R_market   (fit on a clean pre-event
    "estimation window")
  - the ABNORMAL RETURN on each event-window day = actual - model-predicted
  - the CUMULATIVE ABNORMAL RETURN (CAR) over the event window
  - a significance test: is the CAR bigger than this stock's normal noise?

Method follows the standard market-model event study (MacKinlay 1997 /
Brown & Warner). The point of isolating this file: the *numbers* are auditable
and reproducible; the LLM elsewhere may only *report* what this returns.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class EventStudyResult:
    event_date: str
    estimation_days: int          # N days used to fit the market model
    event_window: tuple[int, int] # (pre, post) trading days around the event, inclusive
    alpha: float                  # market-model intercept (daily)
    beta: float                   # market sensitivity
    raw_return: float             # actual cumulative return over the event window
    expected_return: float        # market-model-predicted cumulative return
    car: float                    # cumulative ABNORMAL return = raw - expected
    car_std: float                # std error of the CAR under the null
    t_stat: float
    p_value: float                # two-sided
    significant_05: bool
    n_event_days: int
    ar_by_day: dict               # {offset_from_event: abnormal_return}

    def to_dict(self) -> dict:
        return asdict(self)


def run_event_study(
    stock_returns: pd.Series,
    market_returns: pd.Series,
    event_date: str | pd.Timestamp,
    estimation_days: int = 120,
    gap_days: int = 5,
    event_window: tuple[int, int] = (-1, 5),
) -> EventStudyResult:
    """
    stock_returns / market_returns : daily simple returns, indexed by trading date
        (DatetimeIndex), already aligned to the same calendar of trading days.
    event_date     : the event's trading date (or nearest prior trading day is used).
    estimation_days: length of the pre-event window used to fit the market model.
    gap_days       : trading days left OUT between the estimation window and the
                     event window, so pre-event leakage doesn't contaminate the fit.
    event_window   : (pre, post) offsets in trading days, inclusive. (-1, 5) means
                     from 1 day before to 5 days after the event.
    """
    stock_returns = stock_returns.dropna().sort_index()
    market_returns = market_returns.dropna().sort_index()

    # Align both series on their common trading days.
    common = stock_returns.index.intersection(market_returns.index)
    s = stock_returns.loc[common]
    m = market_returns.loc[common]

    dates = s.index
    ev = pd.Timestamp(event_date)

    # Event index = first trading day on or after the event date.
    pos = dates.searchsorted(ev, side="left")
    if pos >= len(dates):
        raise ValueError("Event date is after the available price history.")
    event_idx = int(pos)

    pre, post = event_window
    ev_start = event_idx + pre
    ev_end = event_idx + post  # inclusive
    if ev_start < 0 or ev_end >= len(dates):
        raise ValueError("Not enough price history around the event for this window.")

    # Estimation window: `estimation_days` trading days ending `gap_days` before
    # the start of the event window.
    est_end = ev_start - gap_days          # exclusive
    est_start = est_end - estimation_days
    if est_start < 0:
        raise ValueError(
            f"Need {estimation_days + gap_days} trading days before the event "
            f"window; only {ev_start} available."
        )

    s_est = s.iloc[est_start:est_end].to_numpy()
    m_est = m.iloc[est_start:est_end].to_numpy()

    # --- Fit the market model on the estimation window (OLS) ---
    beta, alpha = np.polyfit(m_est, s_est, 1)  # slope, intercept
    resid = s_est - (alpha + beta * m_est)
    dof = len(s_est) - 2
    sigma = float(np.sqrt(np.sum(resid**2) / dof))  # residual std (daily AR noise)

    # --- Abnormal returns over the event window ---
    s_ev = s.iloc[ev_start:ev_end + 1].to_numpy()
    m_ev = m.iloc[ev_start:ev_end + 1].to_numpy()
    ar = s_ev - (alpha + beta * m_ev)
    car = float(np.sum(ar))
    n_days = len(ar)

    raw_return = float(np.sum(s_ev))
    expected_return = float(np.sum(alpha + beta * m_ev))

    # --- Significance: Var(CAR) = n_days * sigma^2 (AR ~ iid under the null) ---
    car_std = float(np.sqrt(n_days) * sigma)
    t_stat = car / car_std if car_std > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t_stat), df=dof))

    offsets = list(range(pre, post + 1))
    ar_by_day = {int(o): float(a) for o, a in zip(offsets, ar)}

    return EventStudyResult(
        event_date=str(dates[event_idx].date()),
        estimation_days=int(len(s_est)),
        event_window=event_window,
        alpha=float(alpha),
        beta=float(beta),
        raw_return=raw_return,
        expected_return=expected_return,
        car=car,
        car_std=car_std,
        t_stat=float(t_stat),
        p_value=p_value,
        significant_05=bool(p_value < 0.05),
        n_event_days=n_days,
        ar_by_day=ar_by_day,
    )


# --------------------------------------------------------------------------- #
# Self-test: build synthetic data with a KNOWN injected shock and confirm the
# math recovers it. Run:  python tools/event_study.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 400
    dates = pd.bdate_range("2024-01-01", periods=n)

    # Market returns: small daily noise.
    mkt = pd.Series(rng.normal(0.0004, 0.008, n), index=dates)

    # Stock truly follows: alpha=0.0002, beta=1.3, plus idiosyncratic noise.
    true_alpha, true_beta = 0.0002, 1.3
    idio = rng.normal(0, 0.010, n)
    stock = pd.Series(true_alpha + true_beta * mkt.to_numpy() + idio, index=dates)

    # Inject a +6% abnormal shock ON the event day (offset 0).
    event_i = 300
    injected = 0.06
    stock.iloc[event_i] += injected

    res = run_event_study(
        stock, mkt,
        event_date=dates[event_i],
        estimation_days=120,
        event_window=(-1, 5),
    )

    print("Recovered beta   :", round(res.beta, 3), "  (true 1.3)")
    print("Recovered alpha  :", round(res.alpha, 5), " (true 0.0002)")
    print("Raw return       :", f"{res.raw_return:+.2%}")
    print("Expected return  :", f"{res.expected_return:+.2%}")
    print("CAR (abnormal)   :", f"{res.car:+.2%}", " (injected +6.00%)")
    print("t-stat / p-value :", round(res.t_stat, 2), "/", round(res.p_value, 4))
    print("Significant @5%  :", res.significant_05)
    assert abs(res.beta - true_beta) < 0.15, "beta not recovered"
    assert abs(res.car - injected) < 0.03, "CAR did not recover the injected shock"
    assert res.significant_05, "injected 6% shock should be significant"
    print("\nOK — math recovers the injected shock and flags it significant.")
