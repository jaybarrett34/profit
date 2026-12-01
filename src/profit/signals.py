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
    direction: object | None = None              # Pipeline: Regime -> DecisionTree, says -1 / 0 / +1
    mu_table: dict | None = None                 # (side, offset) -> mean markout on training fills

    @classmethod
    def load(cls, folder: Path = MODEL_DIR) -> "Brain":
        b = joblib.load(folder / "brain.joblib")
        return cls(**b)

    def p_fill(self, X: pd.DataFrame) -> np.ndarray:
        models = self.fill["models"]
        if self.fill["pick"] == "vote":
            return np.mean([models[k].predict_proba(X)[:, 1] for k in ("logit", "rf", "xgb")], axis=0)
        return models[self.fill["pick"]].predict_proba(X)[:, 1]

    def mu(self, X: pd.DataFrame, side=None, offset=None) -> np.ndarray:
        """Expected ticks after a fill. With a mu_table this is the training average for that
        (side, offset): the return models showed no skill beyond it, so we shrink all the way."""
        if self.mu_table is not None and side is not None:
            return np.array([self.mu_table.get((int(s), int(o)), 0.0) for s, o in zip(side, offset)])
        return self.markout["models"][self.markout["pick"]].predict(X)


def candidates(bars: pd.DataFrame, day, cfg: Config = DEFAULT, idx: np.ndarray | None = None) -> pd.DataFrame:
    """Every (decision, side, offset) for one trading day, features only (no future bars)."""
    feats = bar_features(bars, cfg)
    if idx is None:
        idx = decision_index(bars, cfg)
        idx = idx[bars["day"].to_numpy()[idx] == day]
    idx = np.asarray(idx)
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


def directions(bars: pd.DataFrame, day, brain: Brain, cfg: Config = DEFAULT,
               idx: np.ndarray | None = None) -> pd.DataFrame:
    """Direction call (-1/0/+1), its probabilities and the regime id per decision bar."""
    from .direction import direction_table
    d = direction_table(bars, cfg, idx=idx)
    if idx is None:
        d = d[d["day"] == day].reset_index(drop=True)
    if d.empty or brain.direction is None:
        return d
    proba = brain.direction.predict_proba(d)
    d["dir"] = brain.direction.predict(d)
    d["p_short"], d["p_flat"], d["p_long"] = proba[:, 0], proba[:, 1], proba[:, 2]
    d["regime"] = brain.direction.named_steps["regime"].regime(d)
    return d[["bar", "dir", "p_short", "p_flat", "p_long", "regime"]]


def signals(bars: pd.DataFrame, day, brain: Brain, cfg: Config = DEFAULT,
            idx: np.ndarray | None = None) -> pd.DataFrame:
    """One row per decision: direction, the best limit on that side and its bracket.

    With a direction model, `trade` = the model calls long or short; the limit offset maximises
    P(fill) x expected ticks on that side. Without one, the old rule: best EV over both sides."""
    cand = candidates(bars, day, cfg, idx)
    if cand.empty:
        return cand
    X = design(cand)
    cand["p_fill"] = brain.p_fill(X)
    cand["mu"] = brain.mu(X, cand["side"], cand["offset"])
    cand["ev"] = cand["p_fill"] * cand["mu"]
    if brain.direction is not None:
        dirs = directions(bars, day, brain, cfg, idx)
        cand = cand.merge(dirs, on="bar", how="left")
        cand["dir"] = cand["dir"].fillna(0).astype(int)
        on_side = cand[(cand["side"] == cand["dir"]) | (cand["dir"] == 0)]
        best = on_side.loc[on_side.groupby("bar")["ev"].idxmax()].sort_values("bar").reset_index(drop=True)
    else:
        best = cand.loc[cand.groupby("bar")["ev"].idxmax()].sort_values("bar").reset_index(drop=True)
    tp, sl, ev_b = choose(score_grid(brain.tpsl["model"], best, cfg), brain.max_sl, cfg)
    tick = cfg.contract.tick
    best["tp"], best["sl"], best["bracket_ev"] = tp, sl, ev_b
    best["tp_price"] = best["price"] + best["side"] * tp * tick
    best["sl_price"] = best["price"] - best["side"] * sl * tick
    best["trade"] = (best["dir"] != 0) if "dir" in best else best["ev"] > brain.threshold
    # relative levels, for displays that must not show raw prices
    best["limit_rel"] = -best["side"] * best["offset"]
    best["tp_rel"] = best["limit_rel"] + best["side"] * tp
    best["sl_rel"] = best["limit_rel"] - best["side"] * sl
    return best


def latest(bars: pd.DataFrame, brain: Brain, cfg: Config = DEFAULT) -> pd.Series:
    """The call for the last bar on the chart, whatever its time: what to do right now."""
    i = np.array([len(bars) - 1])
    day = bars["day"].iloc[-1]
    return signals(bars, day, brain, cfg, idx=i).iloc[0]


def every_bar(bars: pd.DataFrame, step: int = 5) -> np.ndarray:
    """Decision points on every `step`-minute bar of an uploaded chart (not padding), any session.
    The model was trained on 08:30-14:30 CT; outside that it still answers, just out of its range."""
    keep = bars["mod"].to_numpy() % step == 0
    if "padded" in bars:
        keep &= ~bars["padded"].to_numpy(bool)
    return np.flatnonzero(keep)
