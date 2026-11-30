"""Chart feeds. Anything that yields 1-minute OHLCV bars can drive the model.

- ReplayFeed: the local Databento extract (never shipped, license).
- CSVFeed: any chart export with t, o, h, l, c, v columns.
- BrokerFeed: TopstepX / ProjectX Gateway 1-minute bars via the local, read-only token
  broker (profit.broker). The key and token stay inside the broker process.

Every feed returns bars with the exchange clock attached (data.with_clock), so the
rest of the code never knows where the bars came from.
"""
from __future__ import annotations

import io
import json
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

import pandas as pd

from .config import DEFAULT, Config
from .data import with_clock

WARMUP = timedelta(hours=30)     # the prior trading day (for its high/low) plus 60-bar features


class Feed(Protocol):
    def session(self, day: date) -> pd.DataFrame: ...
    def days(self) -> list[date]: ...


def _normalise(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = df.rename(columns=str.lower)
    df = df.rename(columns={"time": "t", "timestamp": "t", "open": "o", "high": "h",
                            "low": "l", "close": "c", "volume": "v"})
    missing = {"t", "o", "h", "l", "c", "v"} - set(df.columns)
    if missing:
        raise ValueError(f"bars need columns t,o,h,l,c,v; missing {sorted(missing)}")
    if "instrument_id" not in df:
        df["instrument_id"] = 0
    return with_clock(df[["t", "o", "h", "l", "c", "v", "instrument_id"]], cfg)


@dataclass
class FrameFeed:
    """Feed over an in-memory frame that already has the clock columns."""
    bars: pd.DataFrame
    cfg: Config = DEFAULT

    def days(self) -> list[date]:
        return sorted(pd.unique(self.bars["day"]))

    def session(self, day: date) -> pd.DataFrame:
        d = self.bars["day"].to_numpy()
        idx = (d == day).nonzero()[0]
        if len(idx) == 0:
            raise KeyError(day)
        lo = max(0, idx[0] - int(WARMUP.total_seconds() // 60))
        return self.bars.iloc[lo: idx[-1] + 1].reset_index(drop=True)


def ReplayFeed(path: Path | str, cfg: Config = DEFAULT, since: str | None = None) -> FrameFeed:
    bars = pd.read_parquet(path)
    if "day" not in bars:
        bars = with_clock(bars, cfg)
    if since:
        bars = bars[pd.to_datetime(bars["day"]) >= pd.Timestamp(since)].reset_index(drop=True)
    return FrameFeed(bars, cfg)


def CSVFeed(source: str | Path | io.IOBase, cfg: Config = DEFAULT) -> FrameFeed:
    return FrameFeed(_normalise(pd.read_csv(source), cfg), cfg)


@dataclass
class BrokerFeed:
    """1-minute TopstepX bars through the local token broker (profit.broker).

    The app never sees the API key or the session token: it only knows the broker's
    per-run secret, read from ~/.profit/broker.secret (mode 0600)."""
    url: str = "http://127.0.0.1:8799"
    cfg: Config = DEFAULT

    def _get(self, path: str) -> dict:
        from .broker import SECRET_PATH
        if not SECRET_PATH.exists():
            raise RuntimeError("broker not running: uv run python -m profit.broker --user <username>")
        req = urllib.request.Request(self.url + path, headers={"X-Profit-Secret": SECRET_PATH.read_text().strip()})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def bars(self, start: datetime, end: datetime) -> pd.DataFrame:
        q = f"/bars?start={start.astimezone(timezone.utc):%Y-%m-%dT%H:%M:%SZ}&end={end.astimezone(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
        raw = pd.DataFrame(self._get(q)["bars"])
        raw["t"] = pd.to_datetime(raw["t"], utc=True)
        return _normalise(raw.sort_values("t"), self.cfg)

    def days(self) -> list[date]:
        today = datetime.now(timezone.utc).date()
        return [today - timedelta(days=i) for i in range(7)][::-1]

    def session(self, day: date) -> pd.DataFrame:
        end = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=22)
        frame = self.bars(end - timedelta(hours=54), min(end, datetime.now(timezone.utc)))
        return FrameFeed(frame, self.cfg).session(day)
