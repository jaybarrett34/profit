import numpy as np
import pytest

from profit.config import PropRules
from profit.rules import DayPolicy, monte_carlo, run_account

RULES = PropRules()
LOOSE = DayPolicy(contracts=1, daily_stop=10_000, daily_take=10_000, max_trades=100)


def day(*trades):
    """trades as (pnl_ticks, mae_ticks); 1 contract -> $0.50 per tick."""
    return np.array(trades, float).reshape(-1, 2)


def test_open_loss_breaches_before_the_trade_closes():
    # the trade ends green, but its worst point was $2,000 under start
    out = run_account([day((10, 4000))], LOOSE, RULES)
    assert out.failed and out.days == 1


def test_floor_trails_eod_and_never_moves_down():
    up = day((2400, 0))                        # +$1,200
    down = day((-1600, 0))                     # -$800: survives only because floor stays put
    big_loss = day((-2400, 0))                 # -$1,200 from $50,400 -> 49,200, floor is 49,200
    out = run_account([up, down, big_loss], LOOSE, RULES)
    assert out.failed and out.days == 3


def test_consistency_raises_the_target():
    one_big = day((5000, 0))                   # +$2,500 in one day, above 50% of $3,000
    small = day((400, 0))                      # +$200 per day afterwards
    out = run_account([one_big] + [small] * 20, LOOSE, RULES)
    # needs best_day / 0.5 = $5,000 total, i.e. 13 more small days
    assert out.passed and out.days == 14


def test_daily_take_caps_the_day():
    pol = DayPolicy(contracts=1, daily_stop=10_000, daily_take=600, max_trades=100)
    out = run_account([day((800, 0), (800, 0), (800, 0))] * 10, pol, RULES)
    assert out.passed and out.best_day == pytest.approx(800 * 0.5 * 2)


def test_monte_carlo_is_deterministic_per_seed():
    days = [day((40, 10), (-20, 25)), day((-30, 40)), day((60, 5))]
    a = monte_carlo(days, LOOSE, n_paths=200, seed=3)
    b = monte_carlo(days, LOOSE, n_paths=200, seed=3)
    assert a == b
    assert a["p_pass"] + a["p_fail"] + a["p_open"] == pytest.approx(1.0)
