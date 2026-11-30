"""Decision points, limit-fill labels and bracket (TP/SL) outcomes.

Conventions, all conservative:
- A limit counts as filled only when price trades `trade_through` ticks past it.
  Touching the price is not enough, since we cannot see our place in the queue.
- In the fill bar we count the adverse extreme but not the favourable one.
- If one bar reaches both the target and the stop, the stop wins.
- Nothing looks past the end of its segment (same contract, same trading day)
  or past the session flatten time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .config import DEFAULT, Config
from .data import minutes
from .features import FEATURES, bar_features, side_adjust


def _windows(a: np.ndarray, n: int) -> np.ndarray:
    """Row i holds a[i+1 : i+1+n]; tail rows are padded with NaN."""
    pad = np.concatenate([a.astype(float), np.full(n + 1, np.nan)])
    return sliding_window_view(pad[1:], n)[: len(a)]


def decision_index(df: pd.DataFrame, cfg: Config = DEFAULT) -> np.ndarray:
    s = cfg.session
    mod = df["mod"].to_numpy()
    ok = (mod >= minutes(s.rth_open)) & (mod <= minutes(s.last_decision))
    ok &= (mod % cfg.labels.decision_every) == 0
    ok &= df["local"].dt.day_of_week.to_numpy() < 5
    return np.flatnonzero(ok)


def build_fill_table(df: pd.DataFrame, cfg: Config = DEFAULT) -> pd.DataFrame:
    """One row per (decision, side, offset): features, filled, fill_bar, markout ticks."""
    L, tick = cfg.labels, cfg.contract.tick
    feats = bar_features(df, cfg)
    idx = decision_index(df, cfg)
    seg = df["segment"].to_numpy()
    mod = df["mod"].to_numpy()
    flat = minutes(cfg.session.flat_by)
    H, M = L.fill_horizon, L.markout

    lo, hi, cl = (df[k].to_numpy(float) for k in "lhc")
    # bars we may look at: same contract and day, not past the flatten time
    valid = (_windows(seg, H + M)[idx] == seg[idx, None]) & (_windows(mod, H + M)[idx] <= flat)
    lw = np.where(valid[:, :H], _windows(lo, H)[idx], np.nan)
    hw = np.where(valid[:, :H], _windows(hi, H)[idx], np.nan)
    cw = np.where(valid, _windows(cl, H + M)[idx], np.nan)
    usable = valid[:, :H].all(axis=1)                         # full resting window available

    fee_ticks = cfg.contract.fee_round_trip / cfg.contract.tick_value
    c0 = cl[idx]
    frames = []
    for side in (1, -1):
        base = side_adjust(feats.iloc[idx].reset_index(drop=True), np.full(len(idx), side))
        for k in L.offsets:
            price = c0 - side * k * tick
            through = price - side * L.trade_through * tick
            hit = (lw <= through[:, None]) if side > 0 else (hw >= through[:, None])
            filled = hit.any(axis=1) & usable
            first = np.where(filled, hit.argmax(axis=1), -1)  # 0-based bar after decision
            mark_col = np.clip(first + M, 0, H + M - 1)
            mark_px = cw[np.arange(len(idx)), mark_col]
            markout = np.where(filled, side * (mark_px - price) / tick - fee_ticks, np.nan)
            f = base.copy()
            f["bar"] = idx
            f["side"] = side
            f["offset"] = k
            f["filled"] = filled.astype(np.int8)
            f["fill_bar"] = np.where(filled, idx + 1 + first, -1)
            f["price"] = price
            f["markout"] = markout
            f["usable"] = usable
            frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out = out[out["usable"]].drop(columns="usable")
    out["t"] = df["t"].to_numpy()[out["bar"].to_numpy()]
    out["day"] = df["day"].to_numpy()[out["bar"].to_numpy()]
    return out.sort_values(["t", "side", "offset"], kind="stable").reset_index(drop=True)


def bracket_outcomes(df: pd.DataFrame, entries: pd.DataFrame, cfg: Config = DEFAULT,
                     chunk: int = 20_000) -> pd.DataFrame:
    """For filled entries, net P&L in ticks of every TP/SL pair on the grid.

    entries needs fill_bar, side, price. Returns one row per entry with columns
    pnl_{tp}_{sl}, plus mfe and mae over the hold window.
    """
    L, tick = cfg.labels, cfg.contract.tick
    n = L.max_hold
    seg = df["segment"].to_numpy()
    mod = df["mod"].to_numpy()
    flat = minutes(cfg.session.flat_by)
    lo, hi, cl = (df[k].to_numpy(float) for k in "lhc")
    fee_ticks = cfg.contract.fee_round_trip / cfg.contract.tick_value
    tps, sls = np.array(L.tp_grid), np.array(L.sl_grid)

    res = []
    for s in range(0, len(entries), chunk):
        e = entries.iloc[s : s + chunk]
        j = e["fill_bar"].to_numpy()
        side = e["side"].to_numpy()[:, None]
        px = e["price"].to_numpy()[:, None]
        cols = j[:, None] + np.arange(n + 1)[None, :]          # fill bar, then n bars after
        cols = np.clip(cols, 0, len(df) - 1)
        ok = (seg[cols] == seg[j][:, None]) & (mod[cols] <= flat)
        ok = np.logical_and.accumulate(ok, axis=1)
        fav_px = np.where(side > 0, hi[cols], -lo[cols])
        adv_px = np.where(side > 0, -lo[cols], hi[cols])
        fav = (fav_px - side * px) / tick
        adv = (adv_px + side * px) / tick
        fav[:, 0] = -np.inf                                    # no favourable credit inside the fill bar
        fav = np.where(ok, fav, -np.inf)
        adv = np.where(ok, adv, -np.inf)
        fav = np.maximum.accumulate(fav, axis=1)
        adv = np.maximum.accumulate(adv, axis=1)
        last = ok.sum(axis=1) - 1
        exit_px = cl[cols[np.arange(len(e)), last]]
        timeout = (side[:, 0] * (exit_px - px[:, 0])) / tick

        big = n + 10
        tp_t = np.where((fav[:, :, None] >= tps).any(1), (fav[:, :, None] >= tps).argmax(1), big)
        sl_t = np.where((adv[:, :, None] >= sls).any(1), (adv[:, :, None] >= sls).argmax(1), big)
        block = {"mfe": fav[np.arange(len(e)), last], "mae": adv[np.arange(len(e)), last]}
        for a, tp in enumerate(tps):
            for b, sl in enumerate(sls):
                t_hit, s_hit = tp_t[:, a], sl_t[:, b]
                pnl = np.where(s_hit <= t_hit, np.where(s_hit < big, -sl, timeout),
                               np.where(t_hit < big, tp, timeout))
                block[f"pnl_{tp}_{sl}"] = pnl - fee_ticks
        res.append(pd.DataFrame(block, index=e.index))
    return pd.concat(res)


def grid_pairs(cfg: Config = DEFAULT) -> list[tuple[int, int]]:
    return [(tp, sl) for tp in cfg.labels.tp_grid for sl in cfg.labels.sl_grid]


__all__ = ["build_fill_table", "bracket_outcomes", "decision_index", "grid_pairs", "FEATURES"]
