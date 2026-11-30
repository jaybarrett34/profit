"""Metrics, stratified breakdowns and the curves the course uses for diagnosis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (brier_score_loss, log_loss, mean_absolute_error, r2_score,
                             roc_auc_score)


def clf_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    base = np.full_like(p, y.mean())
    return {
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "log_loss_base": float(log_loss(y, base, labels=[0, 1])),
        "auroc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan"),
        "brier": float(brier_score_loss(y, p)),
    }


def reg_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    order = np.argsort(yhat)
    top = order[-max(1, len(order) // 5):]
    bot = order[: max(1, len(order) // 5)]
    return {
        "n": int(len(y)),
        "mae": float(mean_absolute_error(y, yhat)),
        "mae_zero": float(mean_absolute_error(y, np.zeros_like(y))),
        "r2": float(r2_score(y, yhat)),
        "corr": float(np.corrcoef(y, yhat)[0, 1]) if np.std(yhat) > 0 else 0.0,
        # does the ranking carry money? mean realised value of top vs bottom quintile
        "top_quintile_mean": float(y[top].mean()),
        "bottom_quintile_mean": float(y[bot].mean()),
    }


def by_strata(y: np.ndarray, p: np.ndarray, groups: pd.DataFrame, kind: str = "clf") -> pd.DataFrame:
    fn = clf_metrics if kind == "clf" else reg_metrics
    rows = []
    for col in groups.columns:
        for level, idx in groups.groupby(col).indices.items():
            if len(idx) < 200:
                continue
            rows.append({"stratum": col, "level": level, **fn(y[idx], p[idx])})
    return pd.DataFrame(rows)


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(p, bins, duplicates="drop")
    return pd.DataFrame({"p": p, "y": y}).groupby(q, observed=True).mean().reset_index(drop=True)
