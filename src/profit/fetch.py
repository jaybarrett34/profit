"""Fetch 1-minute bars to a CSV that the hosted app accepts. Runs only on your own machine.

    uv run python -m profit.fetch --day 2026-11-30 --out mnq.csv              # TopstepX, via the local broker
    uv run python -m profit.fetch --day 2025-06-16 --source replay --out d.csv # from the local Databento extract

The CSV has t (UTC ISO), o, h, l, c, v and includes the 30 hours before the session that the
features need. Raw bars are yours to use; don't commit or publish them (exchange data terms).
"""
from __future__ import annotations

import argparse
from datetime import date

from .config import DEFAULT

COLUMNS = ["t", "o", "h", "l", "c", "v"]


def fetch(day: date, source: str = "broker"):
    if source == "replay":
        from .feed import ReplayFeed
        feed = ReplayFeed(DEFAULT.artifacts / "cache" / "bars.parquet")
    else:
        from .feed import BrokerFeed
        feed = BrokerFeed()
    bars = feed.session(day)
    out = bars[COLUMNS].copy()
    out["t"] = out["t"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", required=True, type=date.fromisoformat, help="trading day (sessions start 17:00 CT the evening before)")
    ap.add_argument("--source", choices=["broker", "replay"], default="broker")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = fetch(a.day, a.source)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} bars to {a.out}")


if __name__ == "__main__":
    main()
