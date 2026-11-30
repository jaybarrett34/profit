"""Take-profit / stop-loss selection.

Step 1: for filled entries, label the net P&L of every (TP, SL) pair on the grid.
Step 2: fit one regressor of P&L on entry features plus (TP, SL). The pair is an
        input, so one model scores the whole grid.
Step 3: per trade, pick the pair with the best predicted P&L whose stop fits
        the account's risk budget. Baseline: the single best fixed pair on train.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEFAULT, Config
from .data import minutes
from .labels import bracket_outcomes, grid_pairs
from .models import design


def long_table(entries: pd.DataFrame, outcomes: pd.DataFrame, cfg: Config = DEFAULT) -> pd.DataFrame:
    """Wide pnl_{tp}_{sl} columns -> one row per (entry, pair)."""
    parts = []
    for tp, sl in grid_pairs(cfg):
        p = entries.copy()
        p["tp"], p["sl"] = tp, sl
        p["pnl"] = outcomes[f"pnl_{tp}_{sl}"].to_numpy()
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def bracket_design(frame: pd.DataFrame) -> pd.DataFrame:
    X = design(frame, extra=("offset", "offset_atr"))
    atr = frame["atr14"].clip(lower=1)
    X["tp"], X["sl"] = frame["tp"], frame["sl"]
    X["tp_atr"], X["sl_atr"] = frame["tp"] / atr, frame["sl"] / atr
    X["rr"] = frame["tp"] / frame["sl"]
    return X


def score_grid(model, entries: pd.DataFrame, cfg: Config = DEFAULT) -> np.ndarray:
    """Predicted P&L, shape (n_entries, n_pairs) in grid_pairs order."""
    pairs = grid_pairs(cfg)
    cols = []
    for tp, sl in pairs:
        e = entries.copy()
        e["tp"], e["sl"] = tp, sl
        cols.append(model.predict(bracket_design(e)))
    return np.column_stack(cols)


def choose(pred: np.ndarray, max_sl: float | None = None, cfg: Config = DEFAULT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pairs = np.array(grid_pairs(cfg))
    allowed = np.ones(len(pairs), bool) if max_sl is None else pairs[:, 1] <= max_sl
    masked = np.where(allowed[None, :], pred, -np.inf)
    j = masked.argmax(axis=1)
    return pairs[j, 0], pairs[j, 1], masked[np.arange(len(j)), j]


def bracket_path(df: pd.DataFrame, entries: pd.DataFrame, tp: np.ndarray, sl: np.ndarray,
                 cfg: Config = DEFAULT) -> pd.DataFrame:
    """Realised net P&L, exit bar and worst open loss for a per-row (tp, sl)."""
    tick, n = cfg.contract.tick, cfg.labels.max_hold
    seg, mod = df["segment"].to_numpy(), df["mod"].to_numpy()
    lo, hi, cl = (df[k].to_numpy(float) for k in "lhc")
    flat = minutes(cfg.session.flat_by)
    fee = cfg.contract.fee_round_trip / cfg.contract.tick_value
    j = entries["fill_bar"].to_numpy()
    side = entries["side"].to_numpy()[:, None]
    px = entries["price"].to_numpy()[:, None]
    cols = np.clip(j[:, None] + np.arange(n + 1)[None, :], 0, len(df) - 1)
    ok = np.logical_and.accumulate((seg[cols] == seg[j][:, None]) & (mod[cols] <= flat), axis=1)
    fav = np.where(side > 0, hi[cols] - px, px - lo[cols]) / tick
    adv = np.where(side > 0, px - lo[cols], hi[cols] - px) / tick
    fav[:, 0] = -np.inf
    fav, adv = np.where(ok, fav, -np.inf), np.where(ok, adv, -np.inf)
    tp_hit = fav >= tp[:, None]
    sl_hit = adv >= sl[:, None]
    big = n + 10
    t_tp = np.where(tp_hit.any(1), tp_hit.argmax(1), big)
    t_sl = np.where(sl_hit.any(1), sl_hit.argmax(1), big)
    last = ok.sum(1) - 1
    rows = np.arange(len(j))
    timeout = side[:, 0] * (cl[cols[rows, last]] - px[:, 0]) / tick
    stop_first = t_sl <= t_tp
    pnl = np.where(stop_first, np.where(t_sl < big, -sl, timeout), np.where(t_tp < big, tp, timeout))
    k = np.minimum(np.minimum(t_tp, t_sl), last)
    adv_run = np.maximum.accumulate(np.maximum(adv, 0), axis=1)
    mae = np.minimum(adv_run[rows, k], sl)          # the stop caps the open loss
    return pd.DataFrame({"pnl": pnl - fee, "exit_bar": j + k, "mae": mae}, index=entries.index)


def non_overlapping(trades: pd.DataFrame) -> pd.DataFrame:
    """One position at a time: drop entries whose decision comes before the previous exit."""
    keep, busy_until = [], -1
    for i, (bar, ex) in enumerate(zip(trades["bar"].to_numpy(), trades["exit_bar"].to_numpy())):
        if bar > busy_until:
            keep.append(i)
            busy_until = ex
    return trades.iloc[keep]


__all__ = ["bracket_outcomes", "long_table", "bracket_design", "score_grid", "choose",
           "bracket_path", "non_overlapping"]
