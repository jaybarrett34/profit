"""Turn bars from any feed into model signals: where to rest a limit, how likely it fills,
what it should earn, and which TP/SL pair to attach."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import DEFAULT, Config
from .features import bar_features, side_adjust
from .labels import decision_index
from .models import design
from .tpsl import choose, score_grid

MODEL_DIR = DEFAULT.artifacts / "models"


@dataclass
class Brain:
    fill: dict
    markout: dict
    tpsl: dict
    threshold: float
    max_sl: float | None = None

    @classmethod
    def load(cls, folder: Path = MODEL_DIR) -> "Brain":
        b = joblib.load(folder / "brain.joblib")
        return cls(**b)

    def p_fill(self, X: pd.DataFrame) -> np.ndarray:
        models = self.fill["models"]
        if self.fill["pick"] == "vote":
            return np.mean([models[k].predict_proba(X)[:, 1] for k in ("logit", "rf", "xgb")], axis=0)
        return models[self.fill["pick"]].predict_proba(X)[:, 1]

    def mu(self, X: pd.DataFrame) -> np.ndarray:
        return self.markout["models"][self.markout["pick"]].predict(X)


def candidates(bars: pd.DataFrame, day, cfg: Config = DEFAULT) -> pd.DataFrame:
    """Every (decision, side, offset) for one trading day, features only (no future bars)."""
    feats = bar_features(bars, cfg)
    idx = decision_index(bars, cfg)
    idx = idx[bars["day"].to_numpy()[idx] == day]
    frames = []
    for side in (1, -1):
        base = side_adjust(feats.iloc[idx].reset_index(drop=True), np.full(len(idx), side))
        base["rv30"] = feats["rv30"].to_numpy()[idx]
        for k in cfg.labels.offsets:
            f = base.copy()
            f["bar"], f["side"], f["offset"] = idx, side, k
            f["close"] = bars["c"].to_numpy()[idx]
            f["price"] = f["close"] - side * k * cfg.contract.tick
            f["t"] = bars["t"].to_numpy()[idx]
            frames.append(f)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def signals(bars: pd.DataFrame, day, brain: Brain, cfg: Config = DEFAULT) -> pd.DataFrame:
    """One row per decision: the best limit and its bracket. `trade` marks EV above threshold."""
    cand = candidates(bars, day, cfg)
    if cand.empty:
        return cand
    X = design(cand)
    cand["p_fill"], cand["mu"] = brain.p_fill(X), brain.mu(X)
    cand["ev"] = cand["p_fill"] * cand["mu"]
    best = cand.loc[cand.groupby("bar")["ev"].idxmax()].sort_values("bar").reset_index(drop=True)
    tp, sl, ev_b = choose(score_grid(brain.tpsl["model"], best, cfg), brain.max_sl, cfg)
    tick = cfg.contract.tick
    best["tp"], best["sl"], best["bracket_ev"] = tp, sl, ev_b
    best["tp_price"] = best["price"] + best["side"] * tp * tick
    best["sl_price"] = best["price"] - best["side"] * sl * tick
    best["trade"] = best["ev"] > brain.threshold
    # relative levels, for displays that must not show raw prices
    best["limit_rel"] = -best["side"] * best["offset"]
    best["tp_rel"] = best["limit_rel"] + best["side"] * tp
    best["sl_rel"] = best["limit_rel"] - best["side"] * sl
    return best
