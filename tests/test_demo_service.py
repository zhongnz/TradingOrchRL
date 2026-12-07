import json
import pytest
from tradingorchrl.demo.service import execute
from tradingorchrl.demo.replay import load_single,steps
from tradingorchrl.demo.risk_lab import scenarios,recompute
from tradingorchrl.hybrid import Scenario
from tradingorchrl.orchestrator import Mandate
from tradingorchrl.workbench import fixture

def test_single_fixture_and_replay(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    r=execute(fixture(),Mandate("Risk review",max_executions=5),tmp_path/"demo",profile="position_risk")
    assert r["status"]=="finished_review_required"
    assert r["capability_counts"]["stress"]==1 and r["capability_counts"]["verify"]==1
    p,replayed=load_single(tmp_path/"demo")
    assert p["mode"]=="fixture" and replayed==json.loads(json.dumps(r)) and steps(r)
    with pytest.raises((ValueError,FileExistsError)):
        execute(fixture(),Mandate("Risk review"),tmp_path/"demo")

def test_fixed_fixture(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    r=execute(fixture(),Mandate("Risk",max_executions=5),tmp_path/"fixed",profile="position_risk",policy="fixed")
    assert r["status"]=="finished_review_required"
    assert [t["capability"] for t in r["tasks"]]==["retrieve","fundamentals","stress","verify"]

def test_injected_fixture_partial(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    r=execute(fixture(),Mandate("Summary",max_executions=3),tmp_path/"failure",profile="summary",inject_failure=True)
    assert r["status"]!="finished_review_required"
    assert r["partial_assessment"]["completed_tasks"]
    assert r["quality"]["report_format_or_coverage_issues"]

def test_native_requires_explicit_consent(tmp_path):
    with pytest.raises(ValueError,match="explicit consent"):
        execute(fixture(),Mandate("Risk"),tmp_path/"native",mode="native")
    assert not (tmp_path/"native").exists()

def test_risk_lab_recomputes():
    ds,cs=scenarios()
    a=recompute(ds,cs,next(iter(cs)),Scenario(lam=0.))
    b=recompute(ds,cs,next(iter(cs)),Scenario(lam=.5))
    assert len(a["rows"])==7
    assert a["rows"][0]["objective_bps"]!=b["rows"][0]["objective_bps"]
    assert all(x["mean_workers"]<=2 for x in b["rows"])
