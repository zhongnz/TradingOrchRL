import json
from types import SimpleNamespace
from tradingorchrl.branching import select,schedule,run_trials,prepare,score,PROTOCOL
from tradingorchrl.pilot_run import fingerprint
from tradingorchrl.evidence import Event,Source,digest
from tradingorchrl.budget import atomic_json

def event(day,acc):
    text="Revenue 100 90"
    s=Source("S","sec:A","https://www.sec.gov/x",text,"2025-01-01T00:00:00Z","2025-01-02T00:00:00Z",
        "2026-01-01T00:00:00Z",digest(text),"assumed_lag",("get_news","get_fundamentals"))
    return Event("AAPL-0000320193-25-"+acc,"AAPL","320193",f"2025-01-{day:02d}T00:00:00Z",500,(s,))

def test_rank_schedule_checkpoint_and_review(tmp_path):
    es=[event(2,"000001"),event(3,"000002")]
    chosen=select(es,None,2)
    assert chosen==es[1:]
    trials=schedule(chosen,1,42)
    assert trials==schedule(chosen,1,42) and len(trials)==4
    root=tmp_path/"runs";root.mkdir()
    split=tmp_path/"split";(split/"events").mkdir(parents=True)
    entries=[]
    for e in es:
        path="events/"+e.event_id+".json"
        atomic_json(split/path,e.to_dict())
        entries.append(dict(event_id=e.event_id,path=path,sha256=fingerprint(e.to_dict()),as_of=e.as_of,split="development"))
    m=dict(kind="sealed_earnings_split_v1",split="development",label_boundary="2025-10-01T00:00:00Z",events=entries)
    atomic_json(split/"manifest.json",m)
    atomic_json(root/"run_plan.json",dict(protocol=PROTOCOL,split_sha256=fingerprint(m),trials=trials))
    class W:
        calls=0
        def run(self,role,e,prior,variant):
            self.calls+=1
            return dict(role=role,variant=variant,report="Revenue 100",claims=[],metrics={},usage=[],latency_seconds=1,
                evidence=dict(served_source_ids=["S"]))
    w=W()
    assert run_trials(chosen,w,root,trials)["worker_invocations"]==6
    assert run_trials(chosen,w,root,trials)["worker_invocations"]==6 and w.calls==6
    inv=dict(kind="branch_reference_inventory_v1",split="development",events=[dict(event_id=e.event_id,
        event_sha256=fingerprint(e.to_dict()),facts=[dict(id="revenue_current",source_id="S",source_sha256=e.sources[0].sha256,source_excerpt="Revenue 100")]) for e in es])
    inventory=tmp_path/"inventory.json";atomic_json(inventory,inv)
    prepared=tmp_path/"prepared"
    assert prepare(split,root,inventory,prepared)=={"reports":6,"fact_labels":6}
    reviews=json.loads((prepared/"review_queue.json").read_text())
    for r in reviews:
        r["reviewer"]="test"
        r["facts"][0].update(status="correct",reviewer="test",report_excerpt="Revenue 100")
    reviewed=tmp_path/"reviewed.json";atomic_json(reviewed,reviews)
    summary=score(prepared,reviewed,tmp_path/"scored")
    assert len(summary)==6
    assert all(r["mean_new_correct_facts"]==(1 if r["step"]==0 else 0) for r in summary)

    scored=json.loads((tmp_path/"scored"/"reviewed_metrics.json").read_text())
    assert all("Fact-level reviewed coverage" in r["note"] and "ever-correct coverage" in r["cumulative_note"] for r in scored)

def test_six_design_all_events():
    es=[event(3,"000002"),event(2,"000001")]
    assert select(es,None,None)==es[::-1]
    ts=schedule(select(es,None,None),3,42,"six")
    assert len(ts)==36 and sum(len(t["branch"]) for t in ts)==60
    assert all(len({tuple(t["branch"]) for t in ts[i:i+6]})==6 for i in range(0,len(ts),6))

def test_review_triage_and_transitions():
    from tradingorchrl.branch_review import candidates,transition_counts
    f=dict(id="revenue_current",metric_id="revenue",period="2025-03-31_quarter",scope="as_reported",unit="USD_million",value="44100",source_id="S")
    cs=candidates(f,"Revenue was $44.1 billion in Q1.",{"S"})
    assert len(cs)==1 and cs[0]["numeric_only_status"]=="within_rounding"
    assert cs[0]["period"] is None and cs[0]["scope"] is None
    assert candidates(f,"Revenue grew 69%.",{"S"})==[]
    result=transition_counts({"a":"incorrect","b":"correct","c":"omitted"},{"a":"correct","b":"incorrect","c":"correct"})
    assert result["corrected"]==result["correct_to_incorrect"]==result["omitted_to_correct"]==1
