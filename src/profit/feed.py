"""Chart feeds. Anything that yields 1-minute OHLCV bars can drive the model.

- ReplayFeed: the local Databento extract (never shipped, license).
- CSVFeed: any chart export with t, o, h, l, c, v columns.
- ProjectXFeed: TopstepX / ProjectX Gateway REST bars (POST /api/History/retrieveBars,
  unit 2 = minute). Needs PROJECTX_USER and PROJECTX_API_KEY; read-only, places no orders.

Every feed returns bars with the exchange clock attached (data.with_clock), so the
rest of the code never knows where the bars came from.
"""
from __future__ import annotations

import io
import json
import os
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

import pandas as pd

from .config import DEFAULT, Config
from .data import with_clock

WARMUP = timedelta(hours=3)      # enough history for the 60-bar features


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
class ProjectXFeed:
    """Polls 1-minute bars from the ProjectX Gateway (TopstepX)."""
    symbol: str = "MNQ"
    base: str = "https://api.topstepx.com"
    live: bool = False
    cfg: Config = DEFAULT
    _token: str | None = field(default=None, repr=False)
    _contract: str | None = None

    def _post(self, path: str, body: dict) -> dict:
        headers = {"Content-Type": "application/json", "accept": "text/plain"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        req = urllib.request.Request(self.base + path, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=20) as r:
            out = json.loads(r.read())
        if not out.get("success", True):
            raise RuntimeError(f"{path}: {out.get('errorCode')} {out.get('errorMessage')}")
        return out

    def login(self) -> "ProjectXFeed":
        user, key = os.environ.get("PROJECTX_USER"), os.environ.get("PROJECTX_API_KEY")
        if not (user and key):
            raise RuntimeError("set PROJECTX_USER and PROJECTX_API_KEY")
        self._token = self._post("/api/Auth/loginKey", {"userName": user, "apiKey": key})["token"]
        found = self._post("/api/Contract/search", {"searchText": self.symbol, "live": self.live})
        self._contract = found["contracts"][0]["id"]
        return self

    def bars(self, start: datetime, end: datetime) -> pd.DataFrame:
        if not self._token:
            self.login()
        body = {"contractId": self._contract, "live": self.live,
                "startTime": start.astimezone(timezone.utc).isoformat(),
                "endTime": end.astimezone(timezone.utc).isoformat(),
                "unit": 2, "unitNumber": 1, "limit": 20_000, "includePartialBar": False}
        raw = pd.DataFrame(self._post("/api/History/retrieveBars", body)["bars"])
        raw["t"] = pd.to_datetime(raw["t"], utc=True)
        return _normalise(raw.sort_values("t"), self.cfg)

    def days(self) -> list[date]:
        today = datetime.now(timezone.utc).date()
        return [today - timedelta(days=i) for i in range(7)][::-1]

    def session(self, day: date) -> pd.DataFrame:
        end = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=22)
        frame = self.bars(end - timedelta(hours=27), min(end, datetime.now(timezone.utc)))
        return FrameFeed(frame, self.cfg).session(day)
