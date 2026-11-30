import numpy as np
import pandas as pd
import pytest

from conftest import FEE_TICKS, TICK, frame_from_closes
from profit.labels import bracket_outcomes, build_fill_table
from profit.tpsl import bracket_path


def _row(table, bar, side, offset):
    r = table[(table.bar == bar) & (table.side == side) & (table.offset == offset)]
    assert len(r) == 1
    return r.iloc[0]


@pytest.mark.parametrize("extra_ticks, filled", [(1, 1), (0, 0)])
def test_limit_needs_trade_through(flat_morning, extra_ticks, filled):
    lows = np.full(120, 20000.0)
    lows[3] = 20000 - (8 + extra_ticks) * TICK          # 8-tick buy limit, touched or traded through
    table = build_fill_table(flat_morning(lows=lows))
    assert _row(table, 0, 1, 8).filled == filled


def test_markout_is_signed_and_net_of_fees(flat_morning):
    lows = np.full(120, 20000.0)
    lows[3] = 20000 - 9 * TICK
    r = _row(build_fill_table(flat_morning(lows=lows)), 0, 1, 8)
    assert r.fill_bar == 3
    # bought 8 ticks under a flat 20000 close -> +8 ticks before fees
    assert r.markout == pytest.approx(8 - FEE_TICKS)


def test_short_side_mirrors_long(flat_morning):
    highs = np.full(120, 20000.0)
    highs[4] = 20000 + 17 * TICK
    r = _row(build_fill_table(flat_morning(highs=highs)), 0, -1, 16)
    assert (r.filled, r.fill_bar) == (1, 4)
    assert r.markout == pytest.approx(16 - FEE_TICKS)


def test_no_label_crosses_a_contract_roll():
    inst = np.r_[np.full(5, 1), np.full(115, 2)]
    df = frame_from_closes("2024-03-05 15:00", np.full(120, 20000.0), instrument=inst)
    table = build_fill_table(df)
    assert 0 not in set(table.bar)                       # its resting window spans the roll
    assert 5 in set(table.bar)


def _entry(df, bar=0, side=1, price=20000.0):
    return pd.DataFrame({"fill_bar": [bar], "side": [side], "price": [price]})


def test_stop_wins_when_one_bar_hits_both():
    highs = np.full(30, 20000.0); lows = np.full(30, 20000.0)
    highs[2], lows[2] = 20000 + 8 * TICK, 20000 - 8 * TICK
    df = frame_from_closes("2024-03-05 15:00", np.full(30, 20000.0), highs=highs, lows=lows)
    out = bracket_outcomes(df, _entry(df))
    assert out["pnl_8_8"].iloc[0] == pytest.approx(-8 - FEE_TICKS)


def test_target_before_stop_pays_target():
    highs = np.full(30, 20000.0); lows = np.full(30, 20000.0)
    highs[2] = 20000 + 12 * TICK
    lows[5] = 20000 - 48 * TICK
    df = frame_from_closes("2024-03-05 15:00", np.full(30, 20000.0), highs=highs, lows=lows)
    out = bracket_outcomes(df, _entry(df))
    assert out["pnl_12_48"].iloc[0] == pytest.approx(12 - FEE_TICKS)
    assert out["pnl_16_48"].iloc[0] == pytest.approx(-48 - FEE_TICKS)


def test_favourable_wick_in_fill_bar_is_not_credited():
    highs = np.full(30, 20000.0)
    highs[0] = 20000 + 20 * TICK                           # same bar as the fill: unknown ordering
    df = frame_from_closes("2024-03-05 15:00", np.full(30, 20000.0), highs=highs)
    out = bracket_outcomes(df, _entry(df))
    assert out["pnl_8_8"].iloc[0] == pytest.approx(0 - FEE_TICKS)   # times out flat


def test_bracket_path_agrees_with_grid(random_walk, rng):
    df = random_walk(2)
    table = build_fill_table(df)
    entries = table[table.filled == 1].sample(300, random_state=1)
    grid = bracket_outcomes(df, entries)
    tp = rng.choice([8, 16, 32], len(entries)).astype(float)
    sl = rng.choice([12, 24, 48], len(entries)).astype(float)
    path = bracket_path(df, entries, tp, sl)
    expected = [grid.loc[i, f"pnl_{int(a)}_{int(b)}"] for i, a, b in zip(entries.index, tp, sl)]
    np.testing.assert_allclose(path["pnl"].to_numpy(), expected)
    assert (path["mae"] <= sl + 1e-9).all()
