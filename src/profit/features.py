"""Bar-level microstructure proxies. Every feature uses only the current and past bars.

With 1-minute OHLCV there is no queue or book, so these are proxies:
order-flow imbalance from signed volume, bar shape, local volatility,
distance to session reference levels and cyclical time of day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEFAULT, Config

# features that flip sign with trade direction (see side_adjust)
DIRECTIONAL = ["r1", "r5", "r15", "r60", "ofi5", "ofi15", "clv5", "vwap_dist"]
NEUTRAL = ["rv30", "atr14", "range_ratio", "vol_rel", "tod_sin", "tod_cos", "dow", "mins_to_flat"]
PAIRED = ("room_up", "room_down")       # become room_with / room_against after side_adjust


def bar_features(df: pd.DataFrame, cfg: Config = DEFAULT) -> pd.DataFrame:
    tick = cfg.contract.tick
    c, o, h, l, v = (df[k].to_numpy(float) for k in "cohlv")
    inst = df["instrument_id"].to_numpy()
    out = pd.DataFrame(index=df.index)

    def lagged_ret(n: int) -> np.ndarray:
        prev = np.roll(c, n)
        same = np.roll(inst, n) == inst
        r = (c - prev) / tick
        r[:n] = np.nan
        r[~same] = np.nan          # never difference across a contract roll
        return r

    for n in (1, 5, 15, 60):
        out[f"r{n}"] = lagged_ret(n)

    s = pd.Series
    out["rv30"] = s(out["r1"]).rolling(30, min_periods=20).std().to_numpy()
    rng = (h - l) / tick
    atr = s(rng).rolling(14, min_periods=10).mean().to_numpy()
    out["atr14"] = atr
    out["range_ratio"] = rng / np.where(atr > 0, atr, np.nan)
    clv = np.where(h > l, (c - l) / np.where(h > l, h - l, 1.0) - 0.5, 0.0)
    out["clv5"] = s(clv).rolling(5, min_periods=1).mean().to_numpy()
    signed = np.sign(c - o) * v
    for n in (5, 15):
        num = s(signed).rolling(n, min_periods=1).sum()
        den = s(v).rolling(n, min_periods=1).sum().replace(0, np.nan)
        out[f"ofi{n}"] = (num / den).to_numpy()
    out["vol_rel"] = np.log1p(v) - s(np.log1p(v)).rolling(60, min_periods=20).median().to_numpy()

    day = df["day"]
    typical = (h + l + c) / 3
    pv = s(typical * v).groupby(day.values).cumsum()
    cv = s(v).groupby(day.values).cumsum().replace(0, np.nan)
    vwap = (pv / cv).to_numpy()
    safe_atr = np.where(atr > 0, atr, np.nan)
    out["vwap_dist"] = (c - vwap) / tick / safe_atr
    out["room_up"] = (s(h).groupby(day.values).cummax().to_numpy() - c) / tick / safe_atr
    out["room_down"] = (c - s(l).groupby(day.values).cummin().to_numpy()) / tick / safe_atr

    mod = df["mod"].to_numpy()
    ang = 2 * np.pi * mod / 1440.0
    out["tod_sin"], out["tod_cos"] = np.sin(ang), np.cos(ang)
    out["dow"] = df["local"].dt.day_of_week.to_numpy()
    flat = cfg.session.flat_by.hour * 60 + cfg.session.flat_by.minute
    out["mins_to_flat"] = (flat - mod) % 1440
    return out


def side_adjust(feats: pd.DataFrame, side: np.ndarray) -> pd.DataFrame:
    """Express features from the trader's side: +1 long, -1 short.

    After this, positive r5 means price moved in the trade's favour, and
    room_against is distance to the session extreme the limit sits toward.
    """
    out = feats.copy()
    out[DIRECTIONAL] = out[DIRECTIONAL].mul(side, axis=0)
    long = side > 0
    up, down = out.pop(PAIRED[0]).to_numpy(), out.pop(PAIRED[1]).to_numpy()
    out["room_with"] = np.where(long, up, down)
    out["room_against"] = np.where(long, down, up)
    return out


FEATURES = DIRECTIONAL + NEUTRAL + ["room_with", "room_against"]
