from pathlib import Path
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP=Path(__file__).resolve().parents[1]/"apps"/"assurance_workbench.py"

def test_synthetic_app_and_adaptation():
    app=AppTest.from_file(str(APP),default_timeout=30).run()
    assert not app.exception
    assert app.metric[0].value=="1"
    assert app.metric[1].value=="0"
    next(s for s in app.slider if s.label=="Hypothetical exposure (NAV bps)").set_value(800)
    app.run()
    assert not app.exception
    assert app.metric[0].value=="2"
    assert app.metric[1].value=="1"

def test_paid_mode_initially_no_execution(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY",raising=False)
    app=AppTest.from_file(str(APP),default_timeout=30).run()
    next(r for r in app.radio if r.label=="Execution mode").set_value("New native execution (paid)")
    app.run()
    assert not app.exception
    assert "last_native" not in app.session_state
    assert "last_native_path" not in app.session_state
