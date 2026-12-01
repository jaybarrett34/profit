import numpy as np
import pandas as pd
import pytest

from profit.normalize import to_bars
from profit.synth import session


def test_tradingview_style_export_with_local_times():
    df = pd.DataFrame({"Time": ["2025-03-04 09:00", "2025-03-04 09:01"], "Open": [1, 2], "High": [2, 3],
                       "Low": [0.5, 1.5], "Close": [2, 2.5], "Volume": [5, 6]})
    out = to_bars(df, tz="America/Chicago")
    assert str(out["t"].iloc[0]) == "2025-03-04 15:00:00+00:00"     # 09:00 CST -> UTC
    assert list(out.columns) == ["t", "o", "h", "l", "c", "v", "instrument_id"]


def test_projectx_json_and_epoch_and_fixed_point():
    px = [{"t": "2025-03-04T15:01:00+00:00", "o": 2, "h": 3, "l": 1, "c": 2, "v": 1},
          {"t": "2025-03-04T15:00:00+00:00", "o": 1, "h": 2, "l": 1, "c": 2, "v": 1}]
    assert to_bars(px)["t"].is_monotonic_increasing
    epoch = pd.DataFrame({"ts_event": [1741100400_000_000_000, 1741100460_000_000_000],
                          "close": [21497500000000, 21498000000000]})
    out = to_bars(epoch)
    assert out["c"].tolist() == [21497.5, 21498.0]
    assert str(out["t"].iloc[0]) == "2025-03-04 15:00:00+00:00"


def test_trades_resample_to_one_minute_bars_and_fix_wicks():
    t = pd.date_range("2025-03-04 15:00", periods=120, freq="1s")
    trades = pd.DataFrame({"timestamp": t, "price": np.r_[np.full(60, 100.0), np.full(60, 101.0)], "size": 1})
    out = to_bars(trades)
    assert len(out) == 2 and out["v"].tolist() == [60, 60]
    bad = pd.DataFrame({"t": ["2025-03-04 15:00", "2025-03-04 15:01"], "o": [10, 10], "h": [9, 12],
                        "l": [11, 8], "c": [10.5, 9]})
    fixed = to_bars(bad)
    assert (fixed["h"] >= fixed[["o", "c"]].max(axis=1)).all() and (fixed["l"] <= fixed[["o", "c"]].min(axis=1)).all()


def test_coarser_than_one_minute_is_refused():
    five = pd.DataFrame({"t": pd.date_range("2025-03-04", periods=3, freq="5min"), "c": [1, 2, 3]})
    with pytest.raises(ValueError, match="5-minute"):
        to_bars(five)


def test_synthetic_session_is_a_valid_tape_and_seeded():
    a, b = session(seed=3), session(seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert not session(seed=4).equals(a)
    assert ((a[["o", "h", "l", "c"]] / 0.25) % 1 == 0).all().all()          # on the tick grid
    assert (a["h"] >= a[["o", "c"]].max(axis=1)).all()
    hours = pd.to_datetime(a["t"]).dt.tz_convert("America/Chicago").dt.hour
    assert not (hours == 16).any()                                           # maintenance break


def test_synthetic_session_runs_through_the_saved_model():
    from pathlib import Path
    if not (Path(__file__).resolve().parents[1] / "artifacts/models/brain.joblib").exists():
        pytest.skip("run the pipeline first")
    from profit.feed import SynthFeed
    from profit.signals import Brain, signals
    day = pd.Timestamp("2026-11-30").date()
    out = signals(SynthFeed(str(day), 1).session(day), day, Brain.load())
    assert len(out) == 73 and out["p_fill"].between(0, 1).all()


def test_screenshot_csv_gets_upsampled_padded_and_a_latest_call():
    import io
    from pathlib import Path
    from profit.feed import CSVFeed
    csv = ("time,open,high,low,close,volume\n"
           "2026-11-30 10:00,21010.25,21022.00,21005.50,21018.75,900\n"
           "2026-11-30 10:05,21018.75,21030.50,21012.00,21027.25,850\n"
           "2026-11-30 10:10,21027.25,21031.00,21008.25,21011.50,1200\n")
    feed = CSVFeed(io.StringIO(csv), tz="America/Phoenix", allow_coarse=True, pad=600)
    real = feed.bars[~feed.bars["padded"]]
    assert len(real) == 15                                         # 3 five-minute bars -> 15 one-minute bars
    assert real["h"].max() == 21031.0 and real["l"].min() == 21005.5
    assert real["v"].sum() == pytest.approx(2950)
    assert feed.bars["padded"].iloc[599] and feed.bars["o"].iloc[600] == 21010.25
    if (Path(__file__).resolve().parents[1] / "artifacts/models/brain.joblib").exists():
        from profit.signals import Brain, latest
        now = latest(feed.bars, Brain.load())
        assert now["close"] == 21011.5 and now["dir"] in (-1, 0, 1)
