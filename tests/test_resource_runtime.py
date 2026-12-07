import pytest
from tradingorchrl.orchestrator import Mandate,OfflineBackend
from tradingorchrl.plan_runtime import run_plan
from tradingorchrl.resource_runtime import ResourceRuntime
from tradingorchrl.workbench import fixture
from test_plan_runtime import Script,task,wave

def finish(v,ids):
    return dict(action="finish",rationale="Unreviewed",
        findings=[dict(claim_id=c["claim_id"],comment="Requires semantic review.") for c in v["claims"]],
        task_findings=[dict(task_id=i,comment="Task result requires review.") for i in ids],
        uncertainties=["No semantic validation."])

def test_auto_verification_and_analyst_reference(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    p=Script([wave(task("a","fundamentals"),task("b","stress")),
        lambda v:finish(v,["T000","T001"])])
    r=run_plan(fixture(),Mandate("Risk",max_executions=3),p,OfflineBackend(),profile="position_risk",
        runtime_cls=ResourceRuntime,checkpoint_path=tmp_path/"risk.sqlite")
    assert r["status"]=="finished_review_required"
    assert len(r["plans"])==2 and r["executions"]==3
    assert r["capability_counts"]["verify"]==1
    assert r["final"]["task_findings"][0]["evidence_class"]=="unreviewed_analyst_report"
    assert p.views[1]["claims"][0]["claim_id"]=="C001"
    assert not r["quality"]["completion_gaps"]

def test_resource_reservation_prevents_observed_dead_end():
    rt=ResourceRuntime(fixture(),Mandate("Risk",max_executions=3),Script([]),OfflineBackend(),profile="position_risk")
    s=rt.initial()
    with pytest.raises(ValueError,match="reserved"):
        rt.compile(s,wave(task("a","fundamentals"),task("b","stress"),task("c","retrieve")))
    assert not s["tasks"]
    assert rt.compile(s,wave(task("a","fundamentals"),task("b","stress")))["action"]=="plan"

def test_infeasible_returns_partial_without_another_model_call(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    # No verification permission, one slot: risk mandate cannot be completed.
    p=Script([])
    r=run_plan(fixture(),Mandate("Risk",max_executions=1,allowed=("fundamentals","stress")),p,OfflineBackend(),
        profile="position_risk",runtime_cls=ResourceRuntime,checkpoint_path=tmp_path/"partial.sqlite")
    assert r["status"]=="resource_infeasible_review_required"
    assert not p.views and r["partial_assessment"]["status"]=="partial_unreviewed"
    assert r["partial_assessment"]["completion_gaps"]

def test_partial_preserves_completed_results_after_invalid_synthesis(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    p=Script([wave(task("a","fundamentals"))]+[dict(action="finish",rationale="x",findings=[],
        task_findings=[dict(task_id="T999",comment="invented")],uncertainties=["x"])]*3)
    r=run_plan(fixture(),Mandate("Summary"),p,OfflineBackend(),profile="summary",runtime_cls=ResourceRuntime,
        checkpoint_path=tmp_path/"invalid.sqlite")
    assert r["status"]=="invalid_proposals_review_required"
    assert len(r["partial_assessment"]["completed_tasks"])==1
    assert len(r["partial_assessment"]["claims"])==1
    assert r["final"] is None

def test_strict_envelope_and_reference_validation(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    first=dict(wave(task("a","fundamentals")),findings=[],task_findings=[],uncertainties=[])
    def last(v):
        return dict(finish(v,["T000"]),tasks=[])
    p=Script([first,last])
    r=run_plan(fixture(),Mandate("Summary"),p,OfflineBackend(),profile="summary",runtime_cls=ResourceRuntime,
        checkpoint_path=tmp_path/"strict.sqlite")
    assert r["status"]=="finished_review_required"
    assert len(r["plans"])==2
    assert r["final"]["findings"][0]["claim_id"]==r["registry"]["claims"][0]["claim_id"]
