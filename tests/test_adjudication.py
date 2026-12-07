import json
from types import SimpleNamespace
import pytest
from tradingorchrl.adjudication import run,compare,validate_reply,payload,metrics,select_sample
from tradingorchrl.budget import atomic_json
from tradingorchrl.pilot_run import fingerprint
from tradingorchrl.channels import read

def fixture(tmp_path):
    root=tmp_path/"prepared";root.mkdir()
    f=dict(id="revenue_current",value="100",unit="USD_million",period="Q1",scope="consolidated",source_excerpt="Revenue 100")
    row=dict(review_id="R-one",event_id="E",report="Q1 consolidated revenue was $100 million.",served_source_ids=["S"],
        recovered_claims=[],prior_reports=[{"role":"news","report":"Do not include me"}],reviewer=None,notes="",prose_assertions=[],
        facts=[dict(fact_id=f["id"],status=None,reviewer=None,observation=None,report_excerpt=None)])
    q=[row];inv=dict(events=[dict(event_id="E",facts=[f])]);keys=[dict(review_id="R-one")]
    m=dict(kind="development_branching_v1",reference_sha256=fingerprint(inv),review_queue_sha256=fingerprint(q),key_sha256=fingerprint(keys))
    for n,o in (("manifest.json",m),("review_queue.json",q),("reference_inventories_PRIVATE.json",inv),("review_key_PRIVATE.json",keys)): atomic_json(root/n,o)
    key=tmp_path/"key.json"
    atomic_json(key,dict(kind="report_cluster_audit_sample_v1",population_queue_sha256=fingerprint(q),
        sample_queue_sha256=fingerprint(q),sample_reports=1,sample_facts=1,
        strata=[dict(ticker="E",role="news",step=0,population_reports=1,sample_reports=1,inclusion_probability=1,review_ids=["R-one"])]))
    obs=dict(value="100",unit="USD_million",period="Q1",scope="consolidated",rounding_increment="1")
    label=dict(fact_id=f["id"],status="correct",report_excerpt=row["report"],observation=obs,rationale="Explicit matching amount and scope.")
    reply=dict(labels=[label],reference_issues=[],prose_notes=[])
    return root,key,row,f,reply

def test_validation(tmp_path):
    root,key,row,f,reply=fixture(tmp_path)
    assert "Do not include me" not in payload(row,[f])
    result=validate_reply(json.dumps(reply),row,[f],"AI")
    assert result["reviewed"]["facts"][0]["status"]=="correct"
    reply["labels"][0]["observation"]["value"]="99"
    with pytest.raises(ValueError,match="numerical"):
        validate_reply(json.dumps(reply),row,[f],"AI")
    reply["labels"][0]["observation"]["value"]="100"
    reply["labels"][0]["report_excerpt"]="invented"
    with pytest.raises(ValueError,match="literal"):
        validate_reply(json.dumps(reply),row,[f],"AI")

def test_paid_mock_resume_and_compare(tmp_path):
    root,key,row,f,reply=fixture(tmp_path)
    class Fake:
        calls=0
        def invoke(self,messages):
            self.calls+=1
            return SimpleNamespace(content=json.dumps(reply),usage_metadata=dict(input_tokens=100,output_tokens=200))
    llm=Fake();out=tmp_path/"run"
    args=dict(model="mock",input_cap=1000,output_cap=500,input_rate=".4",output_rate="1.6",max_calls=2,budget_usd="1",sample_key=key,llm=llm)
    assert run(root,out,**args)["reports"]==1 and not out.exists()
    result=run(root,out,dry_run=False,**args)
    assert llm.calls==1 and result["budget"]["attempts"]==1
    run(root,out,dry_run=False,resume=True,**args)
    assert llm.calls==1
    ai=out/"reviewed_PROVISIONAL.json";h=read(ai)
    h[0]["reviewer"]="independent-human";h[0]["facts"][0]["reviewer"]="independent-human"
    human=tmp_path/"human.json";atomic_json(human,h)
    result=compare(root,ai,human,key,tmp_path/"agreement")
    assert result["unweighted"]["exact_agreement"]==1
    assert result["unweighted"]["cohen_kappa"] is None

def test_rejected_not_checkpointed(tmp_path):
    root,key,row,f,reply=fixture(tmp_path)
    class Fake:
        def invoke(self,messages):
            return SimpleNamespace(content='{"labels":[]}',usage_metadata=dict(input_tokens=10,output_tokens=10))
    out=tmp_path/"run"
    with pytest.raises(ValueError,match="Rejected adjudication"):
        run(root,out,model="mock",input_cap=1000,output_cap=500,input_rate=".4",output_rate="1.6",
            max_calls=1,budget_usd="1",sample_key=key,llm=Fake(),dry_run=False)
    assert len(list(out.glob("*.rejected-*.json")))==1
    assert not list(out.glob("*.checkpoint"))
    assert not (out/"reviewed_PROVISIONAL.json").exists()

def test_weighted_agreement():
    r=metrics([("correct","correct",2),("omitted","correct",1)])
    assert r["exact_agreement"]==pytest.approx(2/3)
    assert r["per_class"]["correct"]["agreement_precision"]==pytest.approx(2/3)
