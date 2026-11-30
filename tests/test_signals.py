import numpy as np
import pandas as pd

from profit.features import FEATURES
from profit.feed import CSVFeed, FrameFeed
from profit.labels import build_fill_table
from profit.signals import candidates


def test_live_candidates_match_training_rows(random_walk):
    """The app scores exactly the feature rows the models were trained on."""
    bars = random_walk(3)
    day = sorted(bars["day"].unique())[1]
    live = candidates(bars, day).set_index(["bar", "side", "offset"])
    train = build_fill_table(bars).set_index(["bar", "side", "offset"])
    common = live.index.intersection(train.index)
    assert len(common) > 100
    pd.testing.assert_frame_equal(live.loc[common, FEATURES], train.loc[common, FEATURES], check_dtype=False)


def test_feed_session_includes_warmup_but_signals_only_that_day(random_walk):
    bars = random_walk(3)
    feed = FrameFeed(bars)
    day = feed.days()[1]
    sess = feed.session(day)
    assert sess["day"].iloc[0] != day                    # warm-up bars from the evening before
    assert set(candidates(sess, day)["t"]).issubset(set(bars.loc[bars.day == day, "t"]))


def test_csv_feed_accepts_common_chart_headers(tmp_path):
    t = pd.date_range("2025-03-04 15:00", periods=5, freq="min")
    pd.DataFrame({"time": t, "Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5, "Volume": 10}).to_csv(
        tmp_path / "chart.csv", index=False)
    feed = CSVFeed(tmp_path / "chart.csv")
    assert len(feed.days()) == 1
    assert np.allclose(feed.bars["c"], 1.5)
