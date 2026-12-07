from pathlib import Path
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP=Path(__file__).resolve().parents[1]/"apps"/"intelligent_workbench.py"

def test_offline_submission_and_rerender(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    app=AppTest.from_file(str(APP),default_timeout=30).run()
    assert not app.exception
    assert "orchestration_path" not in app.session_state
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["orchestration_result"]["status"]=="finished_review_required"
    path=app.session_state["orchestration_path"]
    app.run()
    assert not app.exception
    assert app.session_state["orchestration_path"]==path
    assert len(list((tmp_path/"results"/"intelligent-orchestration").iterdir()))==1

def test_paid_mode_no_implicit_run(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY",raising=False)
    app=AppTest.from_file(str(APP),default_timeout=30).run()
    app.radio[0].set_value("LLM + native financial analysts (paid)").run()
    assert not app.exception
    assert "orchestration_path" not in app.session_state


def test_graph_ui_submission(tmp_path,monkeypatch):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    monkeypatch.chdir(tmp_path)
    app=AppTest.from_file(str(APP),default_timeout=30).run()
    next(s for s in app.selectbox if s.label=="Execution runtime").set_value("langgraph").run()
    app.button[0].click().run()
    assert not app.exception
    r=app.session_state["orchestration_result"]
    assert r["runtime"]=="langgraph" and r["status"]=="finished_review_required"
    root=Path(app.session_state["orchestration_path"])
    assert (root/"graph-checkpoints.sqlite").exists()
    app.run()
    assert not app.exception
    assert Path(app.session_state["orchestration_path"])==root
    assert len(list(root.parent.iterdir()))==1
