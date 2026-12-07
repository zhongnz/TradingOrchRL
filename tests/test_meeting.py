import json
from pathlib import Path
import pytest
from tradingorchrl.demo.meeting import run,load_suite
from tradingorchrl.workbench import fixture

def test_meeting_fixture_replay_and_tamper(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    path=tmp_path/"meeting"
    s=run(fixture(),path,updates=2,batch_size=8)
    assert s["complete"] and s["all_finished_review_required"] and s["total_api_calls"]==0
    p,r=load_suite(path)
    assert p["training_method"]=="imitation_finetune"
    assert len(r["rows"])==4 and r==s
    t=path/"summary.json";a=json.loads(t.read_text());a["total_api_calls"]=99;t.write_text(json.dumps(a))
    with pytest.raises(ValueError,match="fingerprint"):load_suite(path)

def test_meeting_native_requires_consent(tmp_path):
    with pytest.raises(ValueError,match="explicit paid consent"):
        run(fixture(),tmp_path/"native",mode="native")

def test_meeting_ui_without_local_archives():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"apps"/"meeting.py")).run()
    assert not a.exception
    assert a.title[0].value=="TradingOrchRL | Policy Arena"


def test_meeting_ui_with_loaded_fixture(tmp_path):
    pytest.importorskip("streamlit")
    pytest.importorskip("langgraph.checkpoint.sqlite")
    from streamlit.testing.v1 import AppTest
    root=tmp_path/"meeting";run(fixture(),root,updates=2,batch_size=8)
    a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"apps"/"meeting.py"),default_timeout=20).run()
    a.sidebar.text_input[0].set_value(str(root)).run()
    assert not a.exception
    assert any("SYNTHETIC FIXTURE" in x.value for x in a.markdown)
    a.sidebar.radio[0].set_value("02 · Risk & learning").run()
    assert not a.exception
    a.sidebar.radio[0].set_value("03 · Historical replay").run()
    assert not a.exception


def test_meeting_ui_populated_model_charts(tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from tradingorchrl.demo.native_learning import Spec,Environment,fixture_kernel
    from tradingorchrl.demo.convergence import PRESETS,compare
    k=fixture_kernel(10000,2)
    # Actual model schema and exact population metrics; minimal training
    # budget is sufficient to exercise the visualisation code path.
    sc=compare(Environment(k,Spec(loss_model="severity_mixture",**PRESETS["illustrative_separation"]),10000,2),
               updates=1,batch_size=8,seeds=(42,))
    b=dict(kind="demo_convergence_v1",scenarios={"illustrative_separation":sc})
    path=tmp_path/"convergence.json";path.write_text(json.dumps(b))
    a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"apps"/"meeting.py"),default_timeout=20).run()
    a.sidebar.text_input[1].set_value(str(path)).run()
    a.sidebar.radio[0].set_value("02 · Risk & learning").run()
    assert not a.exception
    assert any("HYPOTHETICAL PROXY" in x.value for x in a.markdown)
    # Streamlit versions expose the Vega-Lite protobuf with different names.
    charts=a.get("vega_lite_chart")+a.get("arrow_vega_lite_chart")
    assert len(charts)==2, str(a)
    assert not any("Load the offline convergence benchmark" in x.value for x in a.info)
