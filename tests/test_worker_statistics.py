import pytest
from tradingorchrl.worker_statistics import summarize

def test_independent_labels_and_marginal_coverage():
    runs={}
    labels=[]
    for step,role in enumerate(("news","fundamentals")):
        name=f"r{step}"
        runs[name]=dict(event_id="E",branch=["news","fundamentals"],step=step,role=role,
                       claim_parse_status="parsed",claims=[dict(claim_id="C1",claim="a")])
        labels.append(dict(run=name,event_id="E",claim_id="C1",claim="a",
                           adjudication="supported",canonical_claim_id="A",adjudicator="reviewer"))
    r=summarize(runs,labels,{"E":["A","B"]})
    groups={g["role"]:g for g in r["groups"]}
    assert groups["news"]["marginal_inventory_coverage"]==.5
    assert groups["fundamentals"]["marginal_inventory_coverage"]==0
    assert groups["fundamentals"]["mean_total_tokens"] is None
    with pytest.raises(ValueError):
        summarize(runs,labels[:1],{"E":["A","B"]})
    labels[0]["adjudication"]=None
    with pytest.raises(ValueError):
        summarize(runs,labels,{"E":["A","B"]})
