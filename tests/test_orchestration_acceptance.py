import pytest
from tradingorchrl.orchestration_acceptance import plan,execute,CaseBudget
from tradingorchrl.orchestrator import DemoSupervisor,OfflineBackend
from tradingorchrl.assurance_workbench import PaidTerms
from tradingorchrl.workbench import fixture
from tradingorchrl.budget import BudgetExceeded
from tradingorchrl.channels import read

def test_plan_is_deterministic_and_distinct():
    terms=PaidTerms("mock",1000,100,".4","1.6",30,"1")
    p=plan(fixture(),terms,case_calls=10)
    assert p==plan(fixture(),terms,case_calls=10)
    assert len({c["mandate"]["objective"] for c in p["cases"]})==3
    assert p["effective_call_ceiling"]==30

def test_suite_shared_budget_and_case_limit(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    terms=PaidTerms("mock",1000,100,".4","1.6",4,"1")
    class Mock:
        kind="mock"
        def __init__(self,b): self.b=b
        def propose(self,v):
            i=self.b.reserve({"role":"supervisor"})
            self.b.finish(i,{"input_tokens":10,"output_tokens":10})
            return DemoSupervisor().propose(v)
    out=tmp_path/"suite"
    with pytest.raises(ValueError,match="consent"):
        execute(fixture(),terms,out,case_calls=2,supervisor_factory=Mock,backend_factory=lambda b:OfflineBackend())
    assert not out.exists()
    r=execute(fixture(),terms,out,confirmed=True,case_calls=2,supervisor_factory=Mock,backend_factory=lambda b:OfflineBackend())
    assert r["budget"]["attempts"]==4
    assert [x["status"] for x in r["results"]]==["budget_review_required","budget_review_required","not_run_shared_budget"]
    assert len({x["context"]["acceptance_case"] for x in read(out/"budget.json")["attempts"]})==2
