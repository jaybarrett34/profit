"""Load 1-minute bars and attach the exchange clock.

Input: Databento GLBX.MDP3 ohlcv-1m, front month picked by daily volume,
columns t (naive UTC), o, h, l, c, v, instrument_id. Prices are NOT back-adjusted,
so anything that looks forward must not cross an instrument_id change.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT, Config


def load_bars(path: Path | str | None = None, cfg: Config = DEFAULT) -> pd.DataFrame:
    path = Path(path or cfg.raw_path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Copy the Databento extract there (it is gitignored, "
            "the license does not allow redistributing raw bars)."
        )
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return with_clock(df, cfg)


def with_clock(df: pd.DataFrame, cfg: Config = DEFAULT) -> pd.DataFrame:
    """Add local time, trading-day id, minute-of-day and a segment id.

    A segment is a run of bars with the same contract inside one trading day.
    Forward-looking labels stay inside a segment.
    """
    df = df.rename(columns=str.lower).copy()
    t = pd.to_datetime(df["t"], utc=True)
    local = t.dt.tz_convert(cfg.session.tz)
    df["t"] = t
    df["local"] = local
    start = cfg.session.day_start
    after_start = (local.dt.hour * 60 + local.dt.minute) >= start.hour * 60 + start.minute
    # bars from 17:00 CT belong to the next calendar day's session
    df["day"] = (local.dt.normalize() + pd.to_timedelta(after_start.astype(int), unit="D")).dt.date
    df["mod"] = local.dt.hour * 60 + local.dt.minute          # minute of day, local
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    key = df["day"].astype(str) + "|" + df["instrument_id"].astype(str)
    df["segment"] = (key != key.shift()).cumsum().astype(np.int64)
    return df


def minutes(t) -> int:
    return t.hour * 60 + t.minute
