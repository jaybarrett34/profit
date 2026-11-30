"""Prop-firm account simulator and the Monte Carlo that scores a trading policy.

Rules modelled (Topstep 50K Combine, see config.PropRules):
- Max loss limit trails the end-of-day balance, never moves down, locks at the
  starting balance, and is checked intraday on open P&L: a trade's worst
  adverse excursion counts before it closes.
- Daily loss limit stops trading for the day (not a fail in the Combine).
- Consistency: best day must stay below `consistency * target`, otherwise the
  target rises to best_day / consistency.
- Positions are flat by the session flatten time (enforced in labels.py).

The policy layer on top adds the trader's own stops: a daily stop below the
DLL, a daily take-profit below the consistency ceiling, and a trade cap.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .config import DEFAULT, PropRules


@dataclass(frozen=True)
class DayPolicy:
    contracts: int = 2
    daily_stop: float = 400.0       # stop for the day once down this much
    daily_take: float = 600.0       # stop for the day once up this much
    max_trades: int = 6


@dataclass
class Outcome:
    passed: bool
    failed: bool
    days: int
    profit: float
    best_day: float


def trade_days(trades: pd.DataFrame) -> list[np.ndarray]:
    """Group trades into days. Each day is an array of (pnl_ticks, mae_ticks) in time order."""
    return [g[["pnl", "mae"]].to_numpy(float) for _, g in trades.sort_values("t").groupby("day")]


def run_account(days: list[np.ndarray], policy: DayPolicy, rules: PropRules = DEFAULT.rules,
                tick_value: float = DEFAULT.contract.tick_value) -> Outcome:
    bal = rules.start_balance
    floor = bal - rules.max_loss
    best = 0.0
    for n, day in enumerate(days, start=1):
        pnl_day = 0.0
        for i, (pnl, mae) in enumerate(day):
            if i >= policy.max_trades:
                break
            usd = policy.contracts * tick_value
            if bal + pnl_day - mae * usd <= floor:            # intraday breach on open P&L
                return Outcome(False, True, n, bal + pnl_day - mae * usd - rules.start_balance, best)
            pnl_day += pnl * usd
            if pnl_day <= -min(policy.daily_stop, rules.daily_loss):
                break
            if pnl_day >= policy.daily_take:
                break
        bal += pnl_day
        best = max(best, pnl_day)
        if bal <= floor:
            return Outcome(False, True, n, bal - rules.start_balance, best)
        floor = min(max(floor, bal - rules.max_loss), rules.start_balance)
        target = max(rules.profit_target, best / rules.consistency)
        if bal - rules.start_balance >= target:
            return Outcome(True, False, n, bal - rules.start_balance, best)
    return Outcome(False, False, len(days), bal - rules.start_balance, best)


def monte_carlo(days: list[np.ndarray], policy: DayPolicy, n_paths: int = 2000,
                horizon: int = 60, seed: int = 0, rules: PropRules = DEFAULT.rules) -> dict:
    """Resample whole trading days with replacement (keeps intraday order)."""
    if not days:
        return {"p_pass": 0.0, "p_fail": 0.0, "p_open": 1.0, "median_days_to_pass": None}
    rng = np.random.default_rng(seed)
    res = [run_account([days[i] for i in rng.integers(0, len(days), horizon)], policy, rules)
           for _ in range(n_paths)]
    passed = np.array([r.passed for r in res])
    failed = np.array([r.failed for r in res])
    d = np.array([r.days for r in res])
    return {
        "policy": asdict(policy),
        "p_pass": float(passed.mean()),
        "p_fail": float(failed.mean()),
        "p_open": float(1 - passed.mean() - failed.mean()),
        "median_days_to_pass": float(np.median(d[passed])) if passed.any() else None,
        "n_days_pool": len(days),
    }


def policy_grid(max_micros: int = DEFAULT.rules.max_micros) -> list[DayPolicy]:
    out = []
    for c in (1, 2, 4, 8):
        for stop in (200.0, 400.0, 800.0):
            for take in (300.0, 600.0, 1_200.0):
                for mt in (3, 6):
                    if c <= max_micros:
                        out.append(DayPolicy(c, stop, take, mt))
    return out


def best_policy(days: list[np.ndarray], n_paths: int = 600, seed: int = 0) -> tuple[DayPolicy, dict, pd.DataFrame]:
    """Pick the policy that maximises pass probability on these (validation) days."""
    rows = [monte_carlo(days, p, n_paths=n_paths, seed=seed) for p in policy_grid()]
    table = pd.DataFrame([{**r["policy"], **{k: v for k, v in r.items() if k != "policy"}} for r in rows])
    # highest pass rate; ties (often all zero) go to the lowest blow-up rate
    order = sorted(range(len(rows)), key=lambda k: (-rows[k]["p_pass"], rows[k]["p_fail"]))
    i = order[0]
    return policy_grid()[i], rows[i], table.iloc[order]
