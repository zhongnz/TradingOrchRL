import json
from types import SimpleNamespace
import pytest
from tradingorchrl.orchestrator import Mandate,Gate,DemoSupervisor,OfflineBackend,LLMSupervisor,run,launch
from tradingorchrl.assurance_workbench import Registry,PaidTerms
from tradingorchrl.workbench import fixture
from tradingorchrl.budget import atomic_json
from tradingorchrl.channels import read

def create(cap="fundamentals",deps=None,ids=None):
    return dict(action="create",capability=cap,objective="Research earnings.",depends_on=deps or [],claim_ids=ids or [],rationale="Test.")

def act(kind,**kw):
    return dict(action=kind,rationale="Test.",**kw)

class Script:
    kind="test_script"
    def __init__(self,actions): self.actions=iter(actions)
    def propose(self,view): return next(self.actions)

def test_offline_demo(tmp_path):
    r=launch(fixture(),Mandate("Assess earnings risks"),tmp_path/"demo")
    assert r["status"]=="finished_review_required"
    assert r["capability_counts"]=={"fundamentals":1,"verify":1,"stress":1,"news":1}
    assert len(r["registry"]["claims"])==2
    assert all(f["semantic_status"]=="unreviewed" for f in r["final"]["findings"])
    assert read(tmp_path/"demo"/"orchestration.json")["status"]==r["status"]

def test_gate_replan_cancel_and_dependency():
    s=Script([create(),create("news",["T000"]),act("execute",task_id="T001"),
        act("revise",task_id="T001",objective="Different question",depends_on=[],claim_ids=[]),
        act("cancel",task_id="T000"),act("execute",task_id="T001"),act("escalate")])
    r=run(fixture(),Mandate("Research"),s,OfflineBackend())
    assert r["trace"][2]["status"]=="rejected"
    assert r["tasks"][1]["revision"]==1
    assert r["tasks"][0]["status"]=="cancelled"
    assert r["tasks"][1]["status"]=="completed"
    assert r["status"]=="escalated_review_required"

def test_permissions_cycles_and_fabricated_claim():
    e=fixture();g=Gate(Mandate("Research",allowed=("news",)));reg=Registry(e)
    with pytest.raises(ValueError,match="prohibited"):
        g.check(create(),{},reg,0,{})
    tasks={"T000":dict(index=0,status="pending",capability="news",depends_on=[],claim_ids=[])}
    with pytest.raises(ValueError,match="cycles"):
        g.check(act("revise",task_id="T000",objective="x",depends_on=["T000"],claim_ids=[]),tasks,reg,0,{})
    tasks["T000"]["status"]="completed"
    with pytest.raises(ValueError,match="unknown"):
        g.check(act("finish",findings=[dict(claim_id="invented",comment="x")],uncertainties=["x"]),tasks,reg,1,{})

def test_invalid_limit_and_deadline():
    r=run(fixture(),Mandate("Research"),Script([{"action":"trade"}]*3),OfflineBackend())
    assert r["status"]=="invalid_proposals_review_required" and r["executions"]==0
    class Clock:
        t=0
        def __call__(self): self.t+=2;return self.t
    r=run(fixture(),Mandate("Research",deadline_seconds=1),Script([]),OfflineBackend(),clock=Clock())
    assert r["status"]=="deadline_review_required"

def test_paid_confirmation_and_shared_budget(tmp_path):
    terms=PaidTerms("mock",1000,100,".4","1.6",2,"1")
    def factory(budget):
        class Fake:
            def invoke(self,messages):
                return SimpleNamespace(content=json.dumps(create()),usage_metadata=dict(input_tokens=10,output_tokens=10))
        return LLMSupervisor(Fake(),budget,"mock")
    p=tmp_path/"paid"
    with pytest.raises(ValueError,match="consent"):
        launch(fixture(),Mandate("Research"),p,paid=True,terms=terms,supervisor_factory=factory,backend_factory=lambda b:OfflineBackend())
    r=launch(fixture(),Mandate("Research"),p,paid=True,confirmed=True,terms=terms,supervisor_factory=factory,backend_factory=lambda b:OfflineBackend())
    assert r["status"]=="budget_review_required" and r["budget"]["attempts"]==2
