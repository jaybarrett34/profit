import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

from profit.broker import make_handler
from profit.direction import Regime, direction_table, ict_features
from profit.features import bar_features


class FakeGateway:
    symbol = "MNQ"

    def bars(self, start, end):
        return [{"t": start, "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 3}]


@pytest.fixture
def broker():
    from http.server import ThreadingHTTPServer
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeGateway(), "s3cret"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _call(url, secret=None, method="GET"):
    req = urllib.request.Request(url, method=method, headers={"X-Profit-Secret": secret} if secret else {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_broker_refuses_callers_without_the_run_secret(broker):
    assert _call(broker + "/health")[0] == 403
    assert _call(broker + "/health", "wrong")[0] == 403
    assert _call(broker + "/health", "s3cret") == (200, {"ok": True, "symbol": "MNQ"})


def test_broker_is_read_only(broker):
    assert _call(broker + "/bars", "s3cret", method="POST")[0] == 405


def test_broker_serves_bars_and_never_a_token(broker):
    code, body = _call(broker + "/bars?start=a&end=b", "s3cret")
    assert code == 200 and body["bars"][0]["c"] == 1.5
    assert "token" not in json.dumps(body).lower()


def test_ict_flags_do_not_look_ahead(random_walk):
    df = random_walk(3)
    k = 2500
    before = ict_features(df, bar_features(df)).iloc[: k + 1]
    shocked = df.copy()
    shocked.loc[k + 1:, ["o", "h", "l", "c"]] += 300.0
    after = ict_features(shocked, bar_features(shocked)).iloc[: k + 1]
    pd.testing.assert_frame_equal(before, after)


def test_regime_features_line_up_with_their_names(random_walk):
    table = direction_table(random_walk(3)).dropna()
    reg = Regime(k=3).fit(table.iloc[:100])
    out = reg.transform(table.iloc[100:])
    names = list(reg.get_feature_names_out())
    assert out.shape == (len(table) - 100, len(names))
    onehot = out[:, [names.index(f"regime_{i}") for i in range(3)]]
    assert (onehot.sum(axis=1) == 1).all()                  # every row lands in exactly one regime
