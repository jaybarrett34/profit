"""Shared fixtures. Seeds are drawn lazily: a test asks for `rng` and gets its own stream
derived from the test's node id, so adding tests never shifts another test's data."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from profit.config import DEFAULT
from profit.data import with_clock

TICK = DEFAULT.contract.tick
FEE_TICKS = DEFAULT.contract.fee_round_trip / DEFAULT.contract.tick_value


@pytest.fixture
def rng(request) -> np.random.Generator:
    digest = hashlib.sha256(request.node.nodeid.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def frame_from_closes(start_utc: str, closes, *, spread: float = 0.0, lows=None, highs=None,
                      instrument=None) -> pd.DataFrame:
    """1-minute bars from explicit closes. Open = previous close; high/low default to the
    max/min of open and close widened by `spread` points."""
    c = np.asarray(closes, float)
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) + spread if highs is None else np.asarray(highs, float)
    l = np.minimum(o, c) - spread if lows is None else np.asarray(lows, float)
    t = pd.date_range(start_utc, periods=len(c), freq="min")
    inst = np.full(len(c), 1) if instrument is None else np.asarray(instrument)
    return with_clock(pd.DataFrame({"t": t, "o": o, "h": h, "l": l, "c": c, "v": 100,
                                    "instrument_id": inst}))


@pytest.fixture
def flat_morning():
    """A quiet RTH morning, 09:00 to 10:59 CT on a Tuesday, price pinned at 20000."""
    return lambda **kw: frame_from_closes("2024-03-05 15:00", np.full(120, 20000.0), **kw)


@pytest.fixture
def random_walk(rng):
    """Lazily built random-walk sessions; call with the number of days."""
    def make(days: int = 3) -> pd.DataFrame:
        parts = []
        start = pd.Timestamp("2024-03-04 23:00")      # 17:00 CT Monday -> Tuesday session
        for d in range(days):
            n = 1380
            steps = rng.choice([-1, 0, 1], size=n, p=[0.3, 0.4, 0.3]) * TICK * rng.integers(1, 9, n)
            c = 20000 + np.cumsum(steps)
            o = np.concatenate([[c[0]], c[:-1]])
            wick = rng.integers(0, 5, n) * TICK
            t = pd.date_range(start + pd.Timedelta(days=d), periods=n, freq="min")
            parts.append(pd.DataFrame({"t": t, "o": o, "h": np.maximum(o, c) + wick,
                                       "l": np.minimum(o, c) - wick, "c": c,
                                       "v": rng.integers(50, 500, n), "instrument_id": 7}))
        return with_clock(pd.concat(parts, ignore_index=True))
    return make
