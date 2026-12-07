import pytest
pytest.importorskip("langgraph.checkpoint.sqlite")
from tradingorchrl.orchestrator import Mandate,OfflineBackend,run
from tradingorchrl.workbench import fixture

def create(cap,dependencies=()):
    return dict(action="create",capability=cap,objective="Inspect revenue",depends_on=list(dependencies),claim_ids=[],rationale="test")
class Script:
    kind="test"
    def __init__(self,actions): self.actions=iter(actions)
    def propose(self,v): return next(self.actions)
def batch(ids):
    return dict(action="execute_batch",task_ids=ids,rationale="independent local tasks")
def finish():
    return dict(action="finish",findings=[],task_findings=[dict(task_id="T000",comment="review local result")],uncertainties=["hypothetical"],rationale="done")

def test_graph_fanout_and_merge(tmp_path):
    actions=[create("retrieve"),create("stress"),batch(["T001","T000"]),finish()]
    r=run(fixture(),Mandate("Research"),Script(actions),OfflineBackend(),runtime="langgraph",checkpoint_path=tmp_path/"a.sqlite")
    assert r["status"]=="finished_review_required"
    assert r["executions"]==2 and r["trace"][2]["batch_task_ids"]==["T000","T001"]
    assert all(t["status"]=="completed" for t in r["tasks"])
    assert r["final"]["task_findings"][0]["task_id"]=="T000"
    ref=run(fixture(),Mandate("Research"),Script(actions),OfflineBackend())
    assert [t["result"] for t in ref["tasks"]]==[t["result"] for t in r["tasks"]]

@pytest.mark.parametrize("caps,deps",[(("retrieve","fundamentals"),()),(("retrieve","stress"),("T000",)),(("stress","stress"),())])
def test_batch_rejects_native_dependencies_and_aggregate_limits(tmp_path,caps,deps):
    actions=[create(caps[0]),create(caps[1],deps),batch(["T000","T001"]),dict(action="escalate",rationale="stop")]
    r=run(fixture(),Mandate("Research"),Script(actions),OfflineBackend(),runtime="langgraph",checkpoint_path=tmp_path/"b.sqlite")
    assert r["trace"][2]["status"]=="rejected" and r["executions"]==0

def test_batch_denied(tmp_path):
    r=run(fixture(),Mandate("Research"),Script([create("retrieve"),create("stress"),batch(["T000","T001"])]),
        OfflineBackend(),runtime="langgraph",checkpoint_path=tmp_path/"c.sqlite",approve=lambda r:False)
    assert r["executions"]==0 and r["status"]=="approval_denied_review_required"

def test_financial_not_available_without_map():
    r=run(fixture(),Mandate("Research"),Script([create("financial"),dict(action="escalate",rationale="stop")]),OfflineBackend())
    assert r["trace"][0]["status"]=="rejected"
