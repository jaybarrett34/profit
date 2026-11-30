"""Smoke test the Streamlit app with Streamlit's own AppTest (needs the exported models)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "artifacts/models/brain.joblib").exists(),
                                reason="run the pipeline first")


def test_app_renders_every_tab_without_exceptions():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert len(at.tabs) == 3
    assert any("Pass" == m.label for m in at.metric)


def test_app_has_no_live_data_plumbing():
    """The hosted app must not import the broker or read local bar extracts."""
    src = (ROOT / "app/streamlit_app.py").read_text()
    for banned in ("broker", "BrokerFeed", "ReplayFeed", "bars.parquet", "PROJECTX"):
        assert banned not in src, banned


def test_synthetic_session_renders_with_model_overlay():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=180).run()
    at.radio[0].set_value("Synthetic session (Monte Carlo)").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("Synthetic bars" in c.value for c in at.caption)
