import pytest
from dataclasses import replace
from tradingorchrl.assurance_workbench import Registry,TargetedVerifier,run,PaidTerms,execute_paid,stress_scenarios
from tradingorchrl.workbench import FixtureWorker,fixture,Config
from tradingorchrl.budget import BudgetExceeded
from tradingorchrl.channels import read

def test_adaptive_targeted_verification():
    event=fixture()
    low=run(event,FixtureWorker(),Config(exposure_bps=100))
    high=run(event,FixtureWorker(),Config(exposure_bps=800))
    assert [t["action"] for t in low["trace"]]==["fundamentals","stop"]
    assert [t["action"] for t in high["trace"]]==["fundamentals","verify","news","stop"]
    assert high["registry"]["metrics"]["targeted_claims"]==1
    assert high["registry"]["metrics"]["unreviewed_semantic_claims"]==2
    assert high["metrics"]["semantic_accuracy"] is None
    v=high["registry"]["verifications"][0]
    for hit in v["literal_claim_locations"]+v["candidate_excerpts"]:
        s=next(s for s in event.sources if s.source_id==hit["source_id"])
        assert s.text[hit["start"]:hit["end"]]==hit["excerpt"]
        assert s.sha256==hit["source_sha256"]

def test_registry_duplicate_and_scope():
    e=fixture();r=Registry(e);record=FixtureWorker().run("fundamentals",e,[])
    r.ingest(e,record,0);r.ingest(e,record,1)
    assert r.snapshot()["metrics"]["distinct_text_claims"]==1
    assert r.snapshot()["metrics"]["claim_occurrences"]==2
    with pytest.raises(ValueError,match="duplicate"):
        r.ingest(e,record,1)
    with pytest.raises(ValueError,match="mismatch"):
        r.ingest(replace(e,event_id="changed"),record,2)
    v=TargetedVerifier(e)
    with pytest.raises(ValueError,match="unknown"):
        v.verify(r,["invented"])
    v.verify(r,r.targets(5))
    assert not r.targets(5)

def test_bad_citation_and_no_truth_inference():
    e=fixture();r=Registry(e);record=FixtureWorker().run("fundamentals",e,[])
    record["report"]=record["report"].replace("SYNTHETIC-1","wrong-id")
    obs=r.ingest(e,record,0)
    assert obs["quotation_fraction"]==0
    v=TargetedVerifier(e).verify(r,r.targets(1))[0]
    assert v["citation_checks"][0]["current_quote_status"]=="unknown_source"
    assert v["citation_checks"][0]["literal_locations"][0]["source_id"]=="SYNTHETIC-1"
    assert v["semantic_status"]=="unreviewed"

def test_explicit_paid_gate_and_durable_state(tmp_path):
    e=fixture();config=Config(exposure_bps=800)
    terms=PaidTerms("test",1000,100,".4","1.6",1,"1")
    output=tmp_path/"new"
    class Fake(FixtureWorker):
        def __init__(self,budget): self.budget=budget
        def run(self,role,event,prior,variant="C"):
            i=self.budget.reserve({"role":role})
            self.budget.finish(i,{"input_tokens":100,"output_tokens":20})
            return super().run(role,event,prior,variant)
    def factory(budget,root): return Fake(budget)
    with pytest.raises(ValueError,match="confirmation"):
        execute_paid(e,config,terms,output,worker_factory=factory)
    assert not output.exists()
    result=execute_paid(e,config,terms,output,confirmed=True,worker_factory=factory)
    assert result["status"]=="budget_stopped_review_required"
    assert result["budget"]["attempts"]==1
    assert read(output/"claim_registry.json")==result["registry"]
    assert read(output/"assurance_trace.json")==result
    with pytest.raises(ValueError,match="not empty"):
        execute_paid(e,config,terms,output,confirmed=True,worker_factory=factory)

def test_scenarios():
    r=stress_scenarios(Config(exposure_bps=500))
    assert r["kind"]=="hypothetical_unconditioned_time_zero_scenarios"
    assert r["results"][0]["outcomes"][0]["pnl"]==-100
    assert r["results"][0]["metrics"]["es_bps"]==pytest.approx(100)
