import pytest
pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")
from langgraph.checkpoint.sqlite import SqliteSaver
from tradingorchrl.orchestrator import Mandate,DemoSupervisor,OfflineBackend,run,launch
from tradingorchrl.orchestration_runtime import Runtime
from tradingorchrl.graph_runtime import build
from tradingorchrl.workbench import fixture

def comparable(r):
    # Actual wall times and view hashes include volatile elapsed seconds.
    return dict(status=r["status"],tasks=[{k:v for k,v in t.items() if k!="elapsed_seconds"} for t in r["tasks"]],
        trace=[{k:v for k,v in x.items() if k!="state_sha256"} for x in r["trace"]],
        registry=r["registry"],records=r["analyst_records"],final=r["final"],
        counts=r["capability_counts"],executions=r["executions"])

def test_reference_graph_equivalence_and_durable_checkpoint(tmp_path):
    e=fixture();m=Mandate("Assess earnings")
    a=run(e,m,DemoSupervisor(),OfflineBackend())
    path=tmp_path/"graph.sqlite"
    b=run(e,m,DemoSupervisor(),OfflineBackend(),runtime="langgraph",checkpoint_path=path)
    assert comparable(a)==comparable(b)
    assert path.exists()
    with SqliteSaver.from_conn_string(str(path)) as saver:
        config={"configurable":{"thread_id":"investigation"}}
        cp=saver.get_tuple(config)
        assert cp.checkpoint["channel_values"]["investigation"]["status"]=="finished_review_required"
    with pytest.raises(ValueError,match="existing graph checkpoint"):
        run(e,m,DemoSupervisor(),OfflineBackend(),runtime="langgraph",checkpoint_path=path)

def test_approval_deny_before_any_execution(tmp_path):
    seen=[]
    r=run(fixture(),Mandate("Research"),DemoSupervisor(),OfflineBackend(),
          runtime="langgraph",checkpoint_path=tmp_path/"deny.sqlite",
          approve=lambda req:seen.append(req) or False)
    assert r["status"]=="approval_denied_review_required"
    assert len(seen)==1 and r["executions"]==0 and not r["analyst_records"]
    assert r["trace"][-1]["human_approval"]["approved"] is False

def test_approval_and_checkpoint_resume_in_process(tmp_path):
    seen=[]
    r=run(fixture(),Mandate("Research"),DemoSupervisor(),OfflineBackend(),
          runtime="langgraph",checkpoint_path=tmp_path/"yes.sqlite",
          approve=lambda req:seen.append(req) or True)
    assert r["status"]=="finished_review_required"
    assert len(seen)==r["executions"]==4
    assert len({x["task_id"] for x in seen})==4
    assert sum(x.get("human_approval",{}).get("approved") is True for x in r["trace"])==4

def test_gate_rejection_and_decision_limit(tmp_path):
    class Bad:
        kind="bad"
        def propose(self,v): return {"action":"trade"}
    r=run(fixture(),Mandate("Research"),Bad(),OfflineBackend(),runtime="langgraph",checkpoint_path=tmp_path/"bad.sqlite")
    assert r["status"]=="invalid_proposals_review_required"
    assert len(r["trace"])==3 and not r["executions"]
    r=run(fixture(),Mandate("Research",max_decisions=1),DemoSupervisor(),OfflineBackend(),
          runtime="langgraph",checkpoint_path=tmp_path/"limit.sqlite")
    assert r["status"]=="decision_limit_review_required" and not r["executions"]

def test_launch_includes_runtime_and_no_restart(tmp_path):
    root=tmp_path/"run"
    r=launch(fixture(),Mandate("Research"),root,runtime="langgraph")
    assert r["runtime"]=="langgraph"
    assert (root/"graph-checkpoints.sqlite").exists()
    assert (root/"orchestration.json").exists()
    with pytest.raises(ValueError,match="not empty"):
        launch(fixture(),Mandate("Research"),root,runtime="langgraph")


def test_shared_budget_graph_mock(tmp_path):
    import json
    from types import SimpleNamespace
    from tradingorchrl.orchestrator import LLMSupervisor
    from tradingorchrl.assurance_workbench import PaidTerms
    from tradingorchrl.workbench import FixtureWorker
    terms=PaidTerms("mock",1000,100,".4","1.6",3,"1")
    class FakeLLM:
        def invoke(self,messages):
            view=json.loads(messages[-1][1])
            return SimpleNamespace(content=json.dumps(DemoSupervisor().propose(view)),
                usage_metadata=dict(input_tokens=20,output_tokens=20))
    class FakeBackend(OfflineBackend):
        def __init__(self,b): self.b=b
        def execute(self,role,event,objective,context,task_id):
            i=self.b.reserve({"role":role,"task":task_id})
            self.b.finish(i,{"input_tokens":20,"output_tokens":20})
            return FixtureWorker().run(role,event,context,variant="C")
    r=launch(fixture(),Mandate("Research"),tmp_path/"paid-mock",paid=True,confirmed=True,
        terms=terms,runtime="langgraph",supervisor_factory=lambda b:LLMSupervisor(FakeLLM(),b,"mock"),
        backend_factory=FakeBackend,approve=lambda req:True)
    assert r["status"]=="budget_review_required"
    assert r["budget"]["attempts"]==3
    assert r["executions"]==1 and len(r["analyst_records"])==1
