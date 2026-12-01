"""Direction: ICT-style flags, regimes from clustering, and readable tree strategies.

Flow per decision point (every 5 min, 08:30-14:30 CT):
  bar features + ICT flags + PCA of the last 30 bars  ->  KMeans regime id
  -> shallow DecisionTree says long / short / flat     (the "strategies" are its rules)
Contenders on the same walk-forward folds: majority class, logistic, XGBoost, and a
Darts LightGBM forecaster of the forward return (sign -> direction).
Every transformer (scaler, PCA, KMeans) is fit on training folds only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from .config import DEFAULT, Config
from .data import minutes
from .features import bar_features
from .labels import decision_index

WINDOW = 30
HORIZONS = (5, 15, 30)
ICT = ["fvg_net15", "disp_net15", "sweep_pdh", "sweep_pdl", "sweep_onh", "sweep_onl", "prem_disc", "killzone"]
CORE = ["r5", "r15", "r60", "ofi15", "clv5", "vwap_dist", "rv30", "atr14", "vol_rel", "tod_sin", "tod_cos"]


# ------------------------------------------------------------------ ICT flags (past bars only)
def ict_features(df: pd.DataFrame, feats: pd.DataFrame, cfg: Config = DEFAULT) -> pd.DataFrame:
    h, l, c, o = (df[k].to_numpy(float) for k in "hlco")
    atr = feats["atr14"].to_numpy()
    out = pd.DataFrame(index=df.index)
    # fair value gap: this bar's low above the high two bars back (bull), or the mirror (bear)
    bull = l > np.roll(h, 2)
    bear = h < np.roll(l, 2)
    bull[:2] = bear[:2] = False
    same = (df["segment"].to_numpy() == np.roll(df["segment"].to_numpy(), 2))
    fvg = np.where(same, bull.astype(int) - bear.astype(int), 0)
    out["fvg_net15"] = pd.Series(fvg).rolling(15, min_periods=1).sum().to_numpy()
    # displacement: a bar more than 2 ATR long, signed by its body
    disp = np.where((h - l) / cfg.contract.tick > 2 * np.nan_to_num(atr, nan=1e9), np.sign(c - o), 0)
    out["disp_net15"] = pd.Series(disp).rolling(15, min_periods=1).sum().to_numpy()

    # reference levels: prior trading day high/low, and today's overnight (17:00 to 08:30) high/low
    day = df["day"].to_numpy()
    daily = df.groupby("day").agg(dh=("h", "max"), dl=("l", "min"))
    prev = daily.shift(1)
    pdh = prev["dh"].reindex(day).to_numpy()
    pdl = prev["dl"].reindex(day).to_numpy()
    rth = df["mod"].to_numpy() >= minutes(cfg.session.rth_open)
    rth &= df["mod"].to_numpy() < minutes(cfg.session.day_start)
    on = df[~rth].groupby("day").agg(oh=("h", "max"), ol=("l", "min"))
    onh = np.where(rth, on["oh"].reindex(day).to_numpy(), np.nan)
    onl = np.where(rth, on["ol"].reindex(day).to_numpy(), np.nan)
    hi15 = pd.Series(h).rolling(15, min_periods=1).max().to_numpy()
    lo15 = pd.Series(l).rolling(15, min_periods=1).min().to_numpy()
    # sweep: ran a level in the last 15 bars, now back on the other side (+1 bullish reclaim, -1 bearish)
    out["sweep_pdh"] = np.where((hi15 > pdh) & (c < pdh), -1, 0)
    out["sweep_pdl"] = np.where((lo15 < pdl) & (c > pdl), 1, 0)
    out["sweep_onh"] = np.where((hi15 > onh) & (c < onh), -1, 0)
    out["sweep_onl"] = np.where((lo15 < onl) & (c > onl), 1, 0)
    dhi = pd.Series(h).groupby(day).cummax().to_numpy()
    dlo = pd.Series(l).groupby(day).cummin().to_numpy()
    out["prem_disc"] = np.where(dhi > dlo, (c - dlo) / np.where(dhi > dlo, dhi - dlo, 1) - 0.5, 0.0)
    mod = df["mod"].to_numpy()
    out["killzone"] = np.select([(mod >= 510) & (mod < 600), (mod >= 660) & (mod < 750), (mod >= 810) & (mod < 900)],
                                [1, 2, 3], 0)
    return out


def window_returns(df: pd.DataFrame, feats: pd.DataFrame, idx: np.ndarray, cfg: Config = DEFAULT) -> np.ndarray:
    """Last WINDOW one-bar returns at each decision, in ATR units (shape: n x WINDOW)."""
    r1 = np.nan_to_num(feats["r1"].to_numpy())
    atr = np.clip(np.nan_to_num(feats["atr14"].to_numpy(), nan=1.0), 1, None)
    cols = idx[:, None] - np.arange(WINDOW)[None, ::-1]
    cols = np.clip(cols, 0, len(df) - 1)
    return r1[cols] / atr[idx][:, None]


def direction_table(df: pd.DataFrame, cfg: Config = DEFAULT, flat_scale: float = 4.0,
                    idx: np.ndarray | None = None) -> pd.DataFrame:
    """One row per decision: core + ICT features, the return window, and forward-move labels."""
    feats = bar_features(df, cfg)
    ict = ict_features(df, feats, cfg)
    idx = decision_index(df, cfg) if idx is None else np.asarray(idx)
    seg, mod, c = df["segment"].to_numpy(), df["mod"].to_numpy(), df["c"].to_numpy(float)
    flat = minutes(cfg.session.flat_by)
    out = pd.concat([feats.iloc[idx][CORE].reset_index(drop=True),
                     ict.iloc[idx].reset_index(drop=True)], axis=1)
    W = window_returns(df, feats, idx, cfg)
    for j in range(WINDOW):
        out[f"w{j}"] = W[:, j]
    out["bar"], out["t"], out["day"] = idx, df["t"].to_numpy()[idx], df["day"].to_numpy()[idx]
    out["close"] = c[idx]
    for hzn in HORIZONS:
        j = np.clip(idx + hzn, 0, len(df) - 1)
        ok = (seg[j] == seg[idx]) & (mod[j] <= flat)
        fwd = np.where(ok, (c[j] - c[idx]) / cfg.contract.tick, np.nan)
        out[f"fwd{hzn}"] = fwd
        band = flat_scale * np.sqrt(hzn)          # flat = a move too small to pay fees and slippage
        out[f"y{hzn}"] = np.where(np.isnan(fwd), np.nan, np.select([fwd > band, fwd < -band], [1, -1], 0))
    return out.replace([np.inf, -np.inf], np.nan)


# ------------------------------------------------------------------ regimes
class Regime(BaseEstimator, TransformerMixin):
    """Scale + PCA the return window, KMeans it, and append the one-hot regime id.

    Fit only ever sees training rows (it lives inside the Pipeline)."""

    def __init__(self, k: int = 6, n_pca: int = 5, seed: int = DEFAULT.seed):
        self.k, self.n_pca, self.seed = k, n_pca, seed

    def _w(self, X: pd.DataFrame) -> np.ndarray:
        return X[[f"w{j}" for j in range(WINDOW)]].to_numpy()

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler().fit(self._w(X))
        self.pca_ = PCA(self.n_pca, random_state=self.seed).fit(self.scaler_.transform(self._w(X)))
        Z = self.pca_.transform(self.scaler_.transform(self._w(X)))
        self.km_ = KMeans(self.k, n_init=5, random_state=self.seed).fit(Z)
        return self

    def regime(self, X) -> np.ndarray:
        return self.km_.predict(self.pca_.transform(self.scaler_.transform(self._w(X))))

    def transform(self, X):
        base = X[CORE + ICT].fillna(0.0).to_numpy()
        onehot = np.eye(self.k)[self.regime(X)]
        Z = self.pca_.transform(self.scaler_.transform(self._w(X)))
        return np.hstack([base, Z, onehot])

    def get_feature_names_out(self, input_features=None):
        return np.array(CORE + ICT + [f"pc{i + 1}" for i in range(self.n_pca)] + [f"regime_{i}" for i in range(self.k)])


def choose_k(X: pd.DataFrame, ks=range(3, 9), n: int = 8000, seed: int = DEFAULT.seed) -> pd.DataFrame:
    """Silhouette per K on a training sample (course week 10)."""
    s = X.sample(min(n, len(X)), random_state=seed)
    reg = Regime(k=3, seed=seed).fit(s)
    Z = reg.pca_.transform(reg.scaler_.transform(reg._w(s)))
    rows = []
    for k in ks:
        lab = KMeans(k, n_init=5, random_state=seed).fit_predict(Z)
        rows.append({"k": k, "silhouette": float(silhouette_score(Z, lab))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ models
def direction_models(k: int, seed: int) -> dict[str, tuple[Pipeline, dict]]:
    def pipe(est):
        return Pipeline([("regime", Regime(k=k, seed=seed)), ("clf", est)])
    return {
        "majority": (pipe(DummyClassifier(strategy="most_frequent")), {}),
        "logit": (Pipeline([("regime", Regime(k=k, seed=seed)), ("sc", StandardScaler()),
                            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
                  {"clf__C": [0.01, 0.1]}),
        "tree": (pipe(DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=400, random_state=seed)),
                 {"clf__max_depth": [2, 3, 4, 5]}),
        "xgb": (pipe(LabelShift(XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8,
                                              colsample_bytree=0.8, tree_method="hist", random_state=seed))),
                {"clf__est__max_depth": [2, 4]}),
    }


def tree_rules(pipe: Pipeline) -> str:
    names = list(pipe.named_steps["regime"].get_feature_names_out())
    return export_text(pipe.named_steps["clf"], feature_names=names, decimals=2, show_weights=False)


class LabelShift(BaseEstimator):
    """XGBoost wants classes 0..2; map -1/0/1 <-> 0/1/2 around any classifier."""

    def __init__(self, est):
        self.est = est

    def fit(self, X, y):
        self.est_ = clone(self.est).fit(X, np.asarray(y) + 1)
        self.classes_ = np.array([-1, 0, 1])
        return self

    def predict(self, X):
        return self.est_.predict(X) - 1

    def predict_proba(self, X):
        return self.est_.predict_proba(X)
