import json
import pytest
from tradingorchrl.workbench import Config, fixture, FixtureWorker, ArchivedWorker, run, scenario_values
from tradingorchrl.pilot_run import fingerprint,write_record
from tradingorchrl.budget import atomic_json

def test_fixture_adaptation():
    e=fixture()
    low=run(e,FixtureWorker(),Config(exposure_bps=100),"heuristic")
    high=run(e,FixtureWorker(),Config(exposure_bps=800),"heuristic")
    assert low["metrics"]["workers"]==1 and high["metrics"]["workers"]==2
    assert low["reports"][0]["observable"]["quotation_fraction"]==1
    assert low["metrics"]["semantic_accuracy"] is None
    assert run(e,FixtureWorker(),Config(),"fixed")["metrics"]["workers"]==2

def test_voi_and_missing():
    e=fixture();c=Config(lam=0,eta_bps=0,cost_bps=0)
    vals,_,p=scenario_values(c,[],("fundamentals","news"))
    assert p==c.prior and set(vals)=={"stop","fundamentals","news"}
    with pytest.raises(ValueError,match="assessor"):
        run(e,FixtureWorker(),c,"scenario_voi")
    result=run(e,FixtureWorker(),c,"scenario_voi",assessor=lambda role,report:"unavailable")
    assert result["metrics"]["workers"]<=1
    assert result["trace"][-1]["action"]=="stop"

def test_archive_prefix_integrity(tmp_path):
    e=fixture(); trial=dict(trial_id="T0000",event_id=e.event_id,event_hash=fingerprint(e.to_dict()),repetition=0,branch=["fundamentals","news"])
    plan=dict(protocol="development_branching_v1",split_sha256="split",trials=[trial],input_rate="0.4",output_rate="1.6")
    atomic_json(tmp_path/"run_plan.json",plan); names=[]; prior=[]
    for i,r in enumerate(trial["branch"]):
        name=f"T0000_step_{i}.json"; names.append(name)
        record=FixtureWorker().run(r,e,prior);record.update(event_id=e.event_id,usage=[dict(input_tokens=1000,output_tokens=100)],latency_seconds=2.)
        write_record(tmp_path/(name+".checkpoint"),dict(trial=trial,step=i,role=r,prior_hash=fingerprint(prior)),record)
        atomic_json(tmp_path/name,record);prior.append(dict(role=r,report=record["report"]))
    atomic_json(tmp_path/"manifest.json",dict(kind=plan["protocol"],runs=names))
    w=ArchivedWorker(tmp_path,e,"T0000","split")
    assert w.available([])==("fundamentals",)
    with pytest.raises(ValueError,match="counterfactual"):
        w.available([dict(role="fundamentals",report="changed")])
    low=run(e,w,Config(exposure_bps=100),"heuristic")
    full=run(e,w,Config(),"fixed")
    assert low["metrics"]["workers"]==1 and full["metrics"]["workers"]==2
    assert full["metrics"]["reported_token_cost_usd"]==pytest.approx(.00112)
    with pytest.raises(ValueError,match="archive/split"):
        ArchivedWorker(tmp_path,e,"T0000","wrong")
