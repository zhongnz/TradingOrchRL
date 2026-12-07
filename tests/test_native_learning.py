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
    assert "Remaining task slots:" in r["final"]["reason"]
    assert any("mean net P&L" in x["comment"] for x in r["final"]["task_findings"])
    assert any("does not establish financial correctness" in x["comment"] for x in r["final"]["task_findings"])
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


def test_service_and_artifact_replay(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    from tradingorchrl.demo.service import execute
    from tradingorchrl.demo.replay import load_single
    e=fixture()
    r=execute(e,Mandate("Risk",max_executions=4),tmp_path/"service",profile="position_risk",
              policy="rsrl",training_updates=2,training_batch_size=8)
    assert r["status"]=="finished_review_required"
    p,s=load_single(tmp_path/"service")
    assert p["learned_artifact_sha256"]==s["learned_artifact_sha256"]
    path=tmp_path/"service"/"learned_model.json"
    a=json.loads(path.read_text());a["weights"][0][0]+=1;path.write_text(json.dumps(a))
    with pytest.raises(ValueError,match="artifact fingerprint"):load_single(tmp_path/"service")


def test_matched_native_backend_passes_raw_history():
    from tradingorchrl.demo.learned_runtime import MatchedNativeBackend
    class Budget:
        input_rate="0.4";output_rate="1.6"
    class Native:
        budget=Budget()
        def run(self,role,event,prior,*,variant):
            assert role=="news" and variant=="C"
            assert prior==[{"role":"fundamentals","report":"unmodified report"}]
            return {"ok":True}
    native=Native()
    backend=MatchedNativeBackend(native)
    assert backend.execute("news",fixture(),"Ignored custom task text",
                           [{"role":"fundamentals","report":json.dumps({"report":"unmodified report","observable":{}})}],"T001")=={"ok":True}
    assert native.run_key=="T001"
