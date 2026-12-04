import json
from types import SimpleNamespace
from pathlib import Path
from tradingorchrl.evidence import Event,Source,digest
from tradingorchrl.governance import capability_registry,required_sources,masked_factory,coverage_metrics
from tradingorchrl.controlled_experiment import schedule,run_trials
from tradingorchrl.tradingagents_adapter import SnapshotTools

TOOLS=("get_news","get_global_news")
def factory(llm):
    def node():
        return TOOLS
    return node

def event():
    s=Source("S","sec:one","https://www.sec.gov/x","Revenue rose.",
        "2025-01-01T00:00:00Z","2025-01-01T00:00:00Z","2025-02-01T00:00:00Z",
        digest("Revenue rose."),"documented",("get_news",))
    return Event("E","AAPL","320193","2025-01-02T00:00:00Z",500,(s,))

def test_masked_native_factory_does_not_mutate_upstream():
    assert masked_factory(factory,("get_news",))(None)()==("get_news",)
    assert factory(None)()==TOOLS

def test_registry_and_blocked_dispatch():
    e=event()
    registry=capability_registry(e,TOOLS)
    assert registry=={"get_global_news":[],"get_news":["S"]}
    assert required_sources(e,registry)==["S"]
    t=SnapshotTools(e)
    assert not json.loads(t.dispatch("get_global_news",{},{"get_news"},mask=True))["sources"]
    assert t.calls[-1]["status"]=="blocked"

def record(served=()):
    return dict(report="report",claims=[],claim_parse_status="parsed",calls=[],
                evidence=dict(eligible_source_ids=["S"],served_source_ids=list(served)))

def test_empty_claims_do_not_imply_accuracy():
    m=coverage_metrics(record(),["S"])
    assert m["investigation_status"]=="incomplete"
    assert m["factual_accuracy"] is None
    assert coverage_metrics(record(["S"]),["S"])["investigation_status"]=="retrieval_complete"
    assert coverage_metrics(record(),[])["investigation_status"]=="incomplete"

def test_randomised_schedule_and_resume(tmp_path):
    e=event()
    trials=schedule([e],"news",5,42)
    assert trials==schedule([e],"news",5,42)
    assert len(trials)==20
    for i in range(0,20,4):
        assert {t["variant"] for t in trials[i:i+4]}==set("ABCD")
    class Worker:
        calls=0
        def run(self,role,event,variant):
            self.calls+=1
            r=record()
            return dict(**r,variant=variant,role=role,metrics=coverage_metrics(r,["S"]),usage=[])
    w=Worker()
    summary=run_trials([e],w,tmp_path,trials)
    assert len(summary)==4 and w.calls==20
    assert len(json.loads((tmp_path/"prose_review_queue.json").read_text()))==20
    assert run_trials([e],w,tmp_path,trials)==summary
    assert w.calls==20
