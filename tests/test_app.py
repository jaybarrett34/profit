"""Smoke test the Streamlit app with Streamlit's own AppTest (needs the exported models)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "artifacts/models/brain.joblib").exists(),
                                reason="run the pipeline first")


@pytest.mark.parametrize("public", ["1", "0"])
def test_app_renders_every_tab_without_exceptions(monkeypatch, public):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("PROFIT_PUBLIC", public)
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert len(at.tabs) == 3
    assert any("Pass" == m.label for m in at.metric)
