"""One place for every constant. Everything else takes a Config."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Contract:
    """MNQ contract spec."""
    symbol: str = "MNQ"
    tick: float = 0.25
    tick_value: float = 0.50          # dollars per tick per contract
    fee_round_trip: float = 0.74      # dollars per contract, commission + exchange


@dataclass(frozen=True)
class Session:
    """Exchange clock in America/Chicago. The trading day starts at 17:00 CT."""
    tz: str = "America/Chicago"
    day_start: time = time(17, 0)
    rth_open: time = time(8, 30)
    last_decision: time = time(14, 30)
    flat_by: time = time(15, 5)       # own flatten, before Topstep's 15:08 auto-flatten


@dataclass(frozen=True)
class Labels:
    offsets: tuple[int, ...] = (0, 8, 16, 24, 32, 48, 64, 96, 128)  # ticks from the decision close
    fill_horizon: int = 15                       # bars the limit may rest
    trade_through: int = 1                       # ticks price must trade past the limit to count a fill
    markout: int = 10                            # bars after the fill to mark the position
    decision_every: int = 5                      # minutes between decision points
    tp_grid: tuple[int, ...] = (8, 12, 16, 24, 32, 48)
    sl_grid: tuple[int, ...] = (8, 12, 16, 24, 32, 48)
    max_hold: int = 90                           # bars before a bracket is closed at market


@dataclass(frozen=True)
class PropRules:
    """Topstep 50K Trading Combine. Re-verify on help.topstep.com before relying on it."""
    start_balance: float = 50_000.0
    profit_target: float = 3_000.0
    max_loss: float = 2_000.0                    # trails end-of-day balance, locks at start balance
    daily_loss: float = 1_000.0
    consistency: float = 0.50                    # best day must be below this share of the target
    max_micros: int = 50


@dataclass(frozen=True)
class Splits:
    holdout_start: str = "2025-01-01"            # untouched until the final score
    first_test: str = "2023-01-01"               # walk-forward test quarters start here
    purge_days: int = 1


@dataclass(frozen=True)
class Config:
    contract: Contract = field(default_factory=Contract)
    session: Session = field(default_factory=Session)
    labels: Labels = field(default_factory=Labels)
    rules: PropRules = field(default_factory=PropRules)
    splits: Splits = field(default_factory=Splits)
    seed: int = 545
    raw_path: Path = ROOT / "data" / "mnq_history_full.csv.gz"
    artifacts: Path = ROOT / "artifacts"


DEFAULT = Config()
