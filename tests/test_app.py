from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_runs():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert any("Sharpe" in m.label for m in at.metric)
    at.button[0].click().run()  # parameter map
    assert not at.exception
