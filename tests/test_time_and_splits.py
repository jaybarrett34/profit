import numpy as np
import pandas as pd

from conftest import frame_from_closes
from profit.features import bar_features
from profit.splits import Regimes, WalkForward


def test_evening_bars_belong_to_next_trading_day():
    df = frame_from_closes("2024-03-04 22:58", np.full(4, 1.0))   # 16:58 to 17:01 CT
    assert list(map(str, df["day"])) == ["2024-03-04", "2024-03-04", "2024-03-05", "2024-03-05"]


def test_features_do_not_look_ahead(random_walk):
    df = random_walk(2)
    k = 900
    before = bar_features(df).iloc[: k + 1]
    shocked = df.copy()
    shocked.loc[k + 1:, ["o", "h", "l", "c"]] += 500.0
    shocked.loc[k + 1:, "v"] *= 50
    after = bar_features(shocked).iloc[: k + 1]
    pd.testing.assert_frame_equal(before, after)


def test_walk_forward_trains_strictly_before_test_with_purge():
    days = pd.date_range("2021-01-04", "2024-12-31", freq="B").date
    days = np.repeat(days, 3)
    cv = WalkForward(days, purge_days=1)
    folds = list(cv.split())
    assert len(folds) == 8
    seen = set()
    for tr, te in folds:
        d = pd.to_datetime(pd.Series(days))
        last_train, first_test = d.iloc[tr].max(), d.iloc[te].min()
        gap = np.busday_count(last_train.date(), first_test.date())
        assert gap >= 2                       # one whole purged trading day in between
        assert seen.isdisjoint(te)
        seen.update(te)


def test_regime_cutoffs_come_only_from_fit_data():
    reg = Regimes().fit(pd.Series(np.arange(300.0)))
    labels = reg.transform(pd.Series([0.0, 150.0, 1e6]))
    assert list(labels) == ["low_vol", "mid_vol", "high_vol"]
