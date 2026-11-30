"""Model zoo: pipelines and their tuning grids.

Every model is a Pipeline so scaling and encoding are fit inside each CV fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from .features import FEATURES

CATEGORICAL = ["dow"]


def design(frame: pd.DataFrame, extra: tuple[str, ...] = ("offset", "offset_atr")) -> pd.DataFrame:
    X = frame[FEATURES].copy()
    if "offset_atr" in extra:
        X["offset"] = frame["offset"]
        X["offset_atr"] = frame["offset"] / frame["atr14"].clip(lower=1)
    for c in extra:
        if c not in X:
            X[c] = frame[c]
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _pre(X: pd.DataFrame, scale: bool) -> ColumnTransformer:
    num = [c for c in X.columns if c not in CATEGORICAL]
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def classifiers(X: pd.DataFrame, seed: int) -> dict[str, tuple[Pipeline, dict]]:
    """name -> (pipeline, GridSearchCV param grid)."""
    logit = Pipeline([("pre", _pre(X, True)),
                      ("clf", LogisticRegression(max_iter=2000, C=1.0))])
    rf = Pipeline([("pre", _pre(X, False)),
                   ("clf", RandomForestClassifier(n_estimators=150, max_samples=0.1,
                                                  min_samples_leaf=50, n_jobs=-1, random_state=seed))])
    xgb = Pipeline([("pre", _pre(X, False)),
                    ("clf", XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6,
                                          subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                          n_jobs=-1, random_state=seed, eval_metric="logloss"))])
    # naive baseline: distance only (offset in ticks and in ATRs), nothing about the market state
    naive = Pipeline([("pre", ColumnTransformer([("d", StandardScaler(), ["offset", "offset_atr"])])),
                      ("clf", LogisticRegression(max_iter=1000))])
    return {
        "naive": (naive, {"clf__C": [1.0]}),
        "logit": (logit, {"clf__C": [0.01, 0.1, 1.0]}),
        "rf": (rf, {"clf__max_depth": [8, 14], "clf__max_features": ["sqrt", 0.5]}),
        "xgb": (xgb, {"clf__max_depth": [4, 6, 8], "clf__reg_lambda": [1.0, 10.0]}),
    }


def regressors(X: pd.DataFrame, seed: int) -> dict[str, tuple[Pipeline, dict]]:
    ridge = Pipeline([("pre", _pre(X, True)), ("reg", Ridge(alpha=10.0))])
    rf = Pipeline([("pre", _pre(X, False)),
                   ("reg", RandomForestRegressor(n_estimators=150, max_samples=0.1,
                                                 min_samples_leaf=200, n_jobs=-1, random_state=seed))])
    xgb = Pipeline([("pre", _pre(X, False)),
                    ("reg", XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=4,
                                         subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                         n_jobs=-1, random_state=seed))])
    # naive baseline: mean markout per offset bucket, learned on train
    naive = Pipeline([("pre", ColumnTransformer([("d", OneHotEncoder(handle_unknown="ignore"), ["offset"])])),
                      ("reg", Ridge(alpha=1e-6))])
    return {
        "naive": (naive, {"reg__alpha": [1e-6]}),
        "ridge": (ridge, {"reg__alpha": [1.0, 100.0]}),
        "rf": (rf, {"reg__max_depth": [6, 12]}),
        "xgb": (xgb, {"reg__max_depth": [3, 5], "reg__reg_lambda": [1.0, 30.0]}),
    }
