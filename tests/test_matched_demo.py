import json
import pytest
from tradingorchrl.demo.service import execute
from tradingorchrl.demo.matched import Selector,POLICIES
from tradingorchrl.demo.replay import load_single
from tradingorchrl.orchestrator import Mandate
from tradingorchrl.workbench import fixture

def test_matched_four_fixture_policies(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    plans=[]
    for policy in POLICIES:
        d=tmp_path/policy
        r=execute(fixture(),Mandate("Risk",max_executions=5),d,profile="position_risk",
                  policy=policy,matched=True,loss_model="severity_mixture",training_updates=2,training_batch_size=8)
        assert r["status"]=="finished_review_required"
        assert r["capability_counts"]["stress"]==1 and r["capability_counts"]["verify"]==1
        assert all(t["capability"] in ("stress","verify","news","fundamentals") for t in r["tasks"])
        p,_=load_single(d);plans.append(p["matched_protocol"])
        choices=[x["learned_decision"] for x in r["plans"] if x.get("learned_decision")]
        assert choices[-1]["action"]=="stop"
    assert all(x==plans[0] for x in plans)

def test_invalid_llm_selector_fails_closed():
    class Ledger:
        def reserve(self,x):return 0
        def finish(self,i,u):pass
    class Reply:
        content='{"action":"fundamentals","rationale":"bad"}'
        usage_metadata={}
    class LLM:
        def invoke(self,x):return Reply()
    from tradingorchrl.demo.native_learning import Spec
    a=Selector(LLM(),Ledger()).choose({},["news","stop"],Spec(),1)
    assert a["action"]=="escalate"
