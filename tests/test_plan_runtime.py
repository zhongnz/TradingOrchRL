import json
import pytest
from tradingorchrl.orchestrator import Mandate,OfflineBackend
from tradingorchrl.plan_runtime import PlanRuntime,run_plan
from tradingorchrl.report_recovery import recover
from tradingorchrl.workbench import fixture,FixtureWorker

def task(key,cap,deps=(),ids=()):
    return dict(key=key,capability=cap,objective="Inspect revenue evidence",depends_on=list(deps),claim_ids=list(ids))
def wave(*tasks):
    return dict(action="plan",tasks=list(tasks),rationale="Research wave")
def finish(v,local=()):
    return dict(action="finish",rationale="Review required",findings=[dict(claim_id=c["claim_id"],comment="unreviewed") for c in v["claims"]],
                task_findings=[dict(task_id=t,comment="unreviewed") for t in local],uncertainties=["Synthetic example"])
class Script:
    kind="script"
    def __init__(self,actions): self.actions=iter(actions);self.views=[]
    def propose(self,v):
        self.views.append(v)
        a=next(self.actions)
        return a(v) if callable(a) else a

def test_recover_observed_unlabelled_fence_and_alias():
    e=fixture();r=FixtureWorker().run("fundamentals",e,[])
    r["report"]="Analyst prose\n"+chr(96)*3+"\n"+json.dumps(dict(claims=[dict(claim="Revenue was $100 million.",citations=[dict(source_id="SYNTHETIC-1",exact_quote="Revenue was $100 million.")])]))+"\n"+chr(96)*3
    obs=recover(e,r)
    assert obs["format_recovery"]=="single_unlabelled_json_block"
    assert obs["recovered_claims"]==1 and obs["exactly_quoted_claims"]==1
    assert obs["normalised_claims"][0]["citations"][0]["repairs"]==["exact_quote_alias"]
    r["evidence"]["served_source_ids"]=[]
    assert recover(e,r)["normalised_claims"][0]["citations"][0]["status"]=="not_served"
    r["report"]+="\n"+r["report"]
    assert recover(e,r)["parse_status"]=="ambiguous"

def test_invalid_plan_atomic_and_mask():
    e=fixture();rt=PlanRuntime(e,Mandate("Research"),Script([]),OfflineBackend(),profile="summary")
    s=rt.initial()
    assert "verify" not in rt.admissible(s)["capabilities"] and "finish" not in rt.admissible(s)["actions"]
    with pytest.raises(ValueError,match="dependency"):
        rt.compile(s,wave(task("a","retrieve"),task("b","fundamentals",["T999"])))
    assert not s["tasks"]
    with pytest.raises(ValueError,match="unavailable"):
        rt.compile(s,wave(task("a","verify")))

def test_risk_adaptation_scheduler_and_completion(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    e=fixture()
    policy=Script([wave(task("a","fundamentals"),task("b","stress")),
        lambda v: wave(task("c","verify",["T000"],v["admissible"]["unverified_claim_ids"][:1])),
        lambda v:finish(v,["T001"])])
    r=run_plan(e,Mandate("Assess risk"),policy,OfflineBackend(),profile="position_risk",checkpoint_path=tmp_path/"risk.sqlite")
    assert r["status"]=="finished_review_required"
    assert len(r["plans"])==3 and r["executions"]==3
    assert not r["quality"]["completion_gaps"]
    assert len(r["trace"])==7
    assert r["final"]["task_findings"][0]["task_id"]=="T001"
    assert all(x["origin"]=="deterministic_scheduler" for x in r["trace"])
    assert "finish" not in policy.views[1]["admissible"]["actions"]
    assert "finish" in policy.views[2]["admissible"]["actions"]

def test_failed_dependency_cancelled(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    class Broken(OfflineBackend):
        def execute(self,*args): raise ValueError("broken")
    r=run_plan(fixture(),Mandate("Research"),Script([wave(task("a","fundamentals"),task("b","retrieve",["a"])),dict(action="escalate",rationale="failure")]),
        Broken(),checkpoint_path=tmp_path/"failure.sqlite")
    assert r["status"]=="escalated_review_required"
    assert [t["status"] for t in r["tasks"]]==["failed","cancelled"]
    assert r["executions"]==1

def test_finish_missing_uncertainty_and_risk_reference(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    def bad(v):
        a=finish(v,["T001"]);a["uncertainties"]=[];return a
    p=Script([wave(task("a","fundamentals"),task("b","stress")),
        lambda v:wave(task("c","verify",ids=v["admissible"]["unverified_claim_ids"][:1])),
        bad,lambda v:finish(v),lambda v:finish(v,["T001"])])
    r=run_plan(fixture(),Mandate("Research"),p,OfflineBackend(),profile="position_risk",checkpoint_path=tmp_path/"invalid.sqlite")
    assert r["status"]=="finished_review_required"
    assert [x["status"] for x in r["plans"]].count("rejected")==2

def test_raw_report_preserved_with_recovery(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    class BrokenFormat(OfflineBackend):
        def execute(self,*args):
            r=super().execute(*args);r["report"]=r["report"].replace(chr(96)*3+"json",chr(96)*3)
            return r
    r=run_plan(fixture(),Mandate("Research"),Script([wave(task("a","fundamentals")),finish]),BrokenFormat(),
        profile="summary",checkpoint_path=tmp_path/"format.sqlite")
    assert r["status"]=="finished_review_required"
    assert r["registry"]["reports"][0]["format_recovery"]=="single_unlabelled_json_block"
    assert chr(96)*3+"json" not in r["analyst_records"][0]["record"]["report"]
