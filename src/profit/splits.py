"""Time-aware out-of-sample splits and strata.

The course uses shuffled, stratified splits. For bars that leaks the future:
neighbouring minutes share information, and labels look forward. So:
- 2025 is a holdout, scored once at the end.
- Model selection uses expanding walk-forward folds, one test quarter each,
  with a purge gap of whole trading days between train and test.
- Results are then broken out by strata (session bucket, volatility regime,
  year, side), with regime cut-offs fitted on training rows only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from .config import DEFAULT, Config


def holdout_mask(frame: pd.DataFrame, cfg: Config = DEFAULT) -> np.ndarray:
    return pd.to_datetime(frame["day"]).to_numpy() >= np.datetime64(cfg.splits.holdout_start)


@dataclass
class WalkForward:
    """sklearn-compatible CV splitter over rows ordered by `days`.

    Each fold tests one calendar quarter and trains on every day before it,
    minus `purge_days`. Pass `last` to keep only the most recent folds.
    """
    days: np.ndarray
    first_test: str = DEFAULT.splits.first_test
    end: str = DEFAULT.splits.holdout_start
    purge_days: int = DEFAULT.splits.purge_days
    last: int | None = None

    def _quarters(self) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        starts = pd.date_range(self.first_test, self.end, freq="QS")
        pairs = list(zip(starts[:-1], starts[1:]))
        return pairs[-self.last:] if self.last else pairs

    def split(self, X=None, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        d = pd.to_datetime(pd.Series(self.days)).to_numpy()
        uniq = np.unique(d)
        for lo, hi in self._quarters():
            lo64, hi64 = np.datetime64(lo), np.datetime64(hi)
            test = np.flatnonzero((d >= lo64) & (d < hi64))
            prior = uniq[uniq < lo64]
            if len(test) == 0 or len(prior) <= self.purge_days:
                continue
            cut = prior[-self.purge_days - 1] if self.purge_days else prior[-1]
            train = np.flatnonzero(d <= cut)
            yield train, test

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return sum(1 for _ in self.split())


SESSION_BUCKETS = [(510, 570, "open"), (570, 810, "midday"), (810, 900, "close")]


def session_bucket(t: pd.Series, cfg: Config = DEFAULT) -> pd.Series:
    local = pd.to_datetime(t, utc=True).dt.tz_convert(cfg.session.tz)
    mod = local.dt.hour * 60 + local.dt.minute
    out = pd.Series("other", index=t.index)
    for lo, hi, name in SESSION_BUCKETS:
        out[(mod >= lo) & (mod < hi)] = name
    return out


@dataclass
class Regimes:
    """Volatility terciles of rv30, cut-offs learned on training rows only."""
    edges: np.ndarray | None = None

    def fit(self, rv: pd.Series) -> "Regimes":
        self.edges = np.nanquantile(rv, [1 / 3, 2 / 3])
        return self

    def transform(self, rv: pd.Series) -> pd.Series:
        lab = np.digitize(rv.to_numpy(), self.edges)
        return pd.Series(np.array(["low_vol", "mid_vol", "high_vol"])[lab], index=rv.index)


def strata(frame: pd.DataFrame, regimes: Regimes, cfg: Config = DEFAULT) -> pd.DataFrame:
    return pd.DataFrame({
        "session": session_bucket(frame["t"], cfg),
        "regime": regimes.transform(frame["rv30"]),
        "year": pd.to_datetime(frame["t"]).dt.year.astype(str),
        "side": np.where(frame["side"] > 0, "long", "short"),
    }, index=frame.index)
