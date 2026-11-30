import numpy as np
import pandas as pd
import pytest

from profit.overlay import DEFAULT_SCRIPT, OverlayError, Script, evaluate


@pytest.fixture
def table():
    return pd.DataFrame({
        "t": pd.date_range("2025-01-02 15:00", periods=4, freq="5min", tz="UTC"),
        "side": [1, -1, 1, -1], "offset": [8, 16, 48, 96], "price": [100.0, 101.0, 99.0, 103.0],
        "p_fill": [0.9, 0.1, 0.5, 0.3], "ev": [0.2, 1.0, -0.4, 0.6],
        "trade": [True, True, False, True], "tp": [16, 24, 8, 48], "sl": [12, 12, 8, 24],
        "tp_price": [104.0, 95.0, 101.0, 91.0], "sl_price": [97.0, 104.0, 97.0, 109.0],
    })


def test_default_script_selects_only_tradeable_rows(table):
    items = Script.parse(DEFAULT_SCRIPT).run(table)
    marker = next(i for i in items if i["type"] == "marker")
    assert list(marker["y"]) == [100.0, 103.0]               # row 1 fails min_fill, row 2 not a trade
    assert marker["text"][0].startswith("BUY 8t  fill 90%")


def test_expressions_vectorise_and_chain_comparisons(table):
    env = {c: table[c].to_numpy() for c in table}
    got = evaluate("0.2 <= p_fill < 0.6 and not trade or ev > 0.9", env)
    assert got.tolist() == [False, True, True, False]
    assert evaluate("where(side > 0, price - 1, price + 1)", env).tolist() == [99.0, 102.0, 98.0, 104.0]


@pytest.mark.parametrize("expr", ["__import__('os')", "price.__class__", "open('x')", "[1, 2]"])
def test_rejects_anything_outside_the_whitelist(table, expr):
    with pytest.raises(OverlayError):
        evaluate(expr, {c: table[c].to_numpy() for c in table})


def test_band_requires_two_levels():
    with pytest.raises(OverlayError):
        Script.parse("plots:\n  - {type: band, y: tp_price}")


def test_unknown_names_are_reported(table):
    with pytest.raises(OverlayError, match="unknown name 'vwap'"):
        Script.parse("plots:\n  - {type: level, y: vwap}").run(table)
