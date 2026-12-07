import json
import pytest
from tradingorchrl.demo.native_learning import Spec,prepare,features
from tradingorchrl.demo.learned_runtime import LearnedRuntime,LearnedSupervisor,MeasuredFixtureBackend
from tradingorchrl.demo.policy_adapter import FixtureSupervisor
from tradingorchrl.orchestrator import Mandate
from tradingorchrl.plan_runtime import run_plan
from tradingorchrl.workbench import fixture

def test_train_shared_encoder_and_governed_execution(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    e=fixture()
    env,p,a=prepare(e,Spec(lam=.5,allowed=("fundamentals",)),fixture=True,updates=2,batch_size=8)
    assert any(x!=0 for row in a["weights"] for x in row)
    sup=LearnedSupervisor(env,p,a,FixtureSupervisor())
    m=Mandate("Risk",allowed=("fundamentals","stress","verify"),max_executions=4)
    r=run_plan(e,m,sup,MeasuredFixtureBackend(),profile="position_risk",runtime_cls=LearnedRuntime,
               checkpoint_path=tmp_path/"learned.sqlite")
    assert r["status"]=="finished_review_required"
    decisions=[x["learned_decision"] for x in r["plans"] if "learned_decision" in x]
    assert decisions[0]["action"]=="stress"
    actions=[d for d in decisions if d["origin"]=="trained_policy"]
    assert actions[0]["action"]=="fundamentals"
    assert actions[-1]["action"]=="stop"
    assert all("news" not in d["allowed"] for d in actions)
    assert actions[-1]["observation"]["quoted"]==1
    assert r["capability_counts"]["verify"]==1
    assert r["capability_counts"]["fundamentals"]<=2

def test_no_initial_stop_and_masks():
    e=fixture();env,p,a=prepare(e,Spec(allowed=("news",),max_workers=1),fixture=True,updates=1,batch_size=8)
    assert env.actions(env.initial)==("news",)
    o=env.outcomes(env.initial,"news")[0][1]
    assert env.actions(o)==("stop",)
    assert len(features(o))==len(a["feature_names"])

def test_native_donor_required():
    with pytest.raises(ValueError,match="transition archive"):
        prepare(fixture(),Spec(),updates=1,batch_size=8)
