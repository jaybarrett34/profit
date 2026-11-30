"""Monte Carlo MNQ-like sessions, for testing and for a demo with no licensed data in it.

Each bar's move is drawn from a fat-tailed (Student-t) distribution. Volatility clusters
(GARCH(1,1)-style) and follows the intraday U shape: busy at the 08:30 CT open and into the
close, quiet at lunch and overnight. Volume follows the same shape.
Prices sit on the 0.25 tick grid. Nothing here is fitted to real data: it only has to look
and behave like a futures tape so the whole pipeline can run end to end.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEFAULT


def _intraday_scale(mod: np.ndarray) -> np.ndarray:
    rth = (mod >= 510) & (mod < 900)
    u = np.where(rth, 1.0 + 1.6 * np.exp(-(mod - 510) / 25) + 0.8 * np.exp(-(900 - mod) / 30), 0.35)
    return u


def session(day: str = "2026-11-30", seed: int = 0, start_price: float = 21000.0,
            prior_hours: int = 30) -> pd.DataFrame:
    """1-minute bars for `day`'s session (17:00 CT the evening before to 16:00 CT), plus warm-up."""
    rng = np.random.default_rng(seed)
    tick = DEFAULT.contract.tick
    end = pd.Timestamp(f"{day} 16:00", tz=DEFAULT.session.tz)
    start = end - pd.Timedelta(hours=23 + prior_hours)
    t = pd.date_range(start, end, freq="min", inclusive="left")
    t = t[t.hour != 16]                                   # CME daily maintenance break 16:00-17:00 CT
    mod = (t.hour * 60 + t.minute).to_numpy()
    n = len(t)
    scale = _intraday_scale(mod)
    omega, alpha, beta, base = 0.02, 0.06, 0.92, 8.0     # unit long-run variance; base sigma ~8 ticks a minute
    var = np.empty(n)
    var[0] = 1.0
    shocks = rng.standard_t(4, n) / np.sqrt(2.0)
    ret = np.empty(n)
    for i in range(n):
        if i:
            var[i] = omega + alpha * (ret[i - 1] / base) ** 2 + beta * var[i - 1]
        ret[i] = base * scale[i] * np.sqrt(var[i]) * shocks[i]
    c = start_price + np.round(np.cumsum(ret)) * tick
    o = np.r_[start_price, c[:-1]]
    wick = np.abs(rng.normal(0, base * scale * 0.6, (2, n))).round() * tick
    h = np.maximum(o, c) + wick[0]
    l = np.minimum(o, c) - wick[1]
    v = rng.poisson(120 * scale * np.sqrt(var)) + 1
    return pd.DataFrame({"t": t.tz_convert("UTC"), "o": o, "h": h, "l": l, "c": c, "v": v})
