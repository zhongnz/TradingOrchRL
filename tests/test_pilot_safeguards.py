import json
from decimal import Decimal
from dataclasses import replace
import pytest
from tradingorchrl.budget import Budget,BudgetExceeded
from tradingorchrl.pilot_run import locked_run,read_record,write_record
from tradingorchrl.calibration import run_branches
from tradingorchrl.evidence import Event,Source,digest
from tradingorchrl.tradingagents_adapter import SnapshotTools

def ledger(path,calls=2,limit=".012"):
    return Budget(path,max_calls=calls,limit_usd=limit,input_cap=1000,
                  output_cap=1000,input_rate=2,output_rate=4)

def test_budget_reserves_before_call_and_persists_unknown(tmp_path):
    path=tmp_path/"budget.json"
    b=ledger(path)
    i=b.reserve({"run":"a"})
    assert b.spent()==Decimal(".006")
    b=ledger(path)
    assert b.summary()["uncertain_attempts"]==1
    j=b.reserve({"run":"b"})
    b.finish(j,{"input_tokens":100,"output_tokens":100})
    assert b.spent()==Decimal(".0066")
    with pytest.raises(BudgetExceeded):
        b.reserve({})
    assert len(json.loads(path.read_text())["attempts"])==2

def test_budget_dollar_gate_and_overrun(tmp_path):
    b=ledger(tmp_path/"b.json",calls=10,limit=".006")
    i=b.reserve({})
    with pytest.raises(BudgetExceeded):
        b.reserve({})
    with pytest.raises(BudgetExceeded):
        b.finish(i,{"input_tokens":1001,"output_tokens":0})
    with pytest.raises(BudgetExceeded):
        b.reserve({})

def test_lock_and_plan(tmp_path):
    root=tmp_path/"run"
    with locked_run(root,False,{"model":"x"}):
        with pytest.raises(FileExistsError):
            with locked_run(root,True,{"model":"x"}):
                pass
    with pytest.raises(ValueError):
        with locked_run(root,True,{"model":"y"}):
            pass
    with locked_run(root,True,{"model":"x"}):
        pass

def test_checkpoint_tamper_rejected(tmp_path):
    p=tmp_path/"c"
    write_record(p,{"id":1},{"report":"ok","claims":[]})
    assert read_record(p,{"id":1})["report"]=="ok"
    obj=json.loads(p.read_text())
    obj["record"]["report"]="modified"
    p.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        read_record(p,{"id":1})

def sample_event():
    s=Source("S","sec:one","https://www.sec.gov/x","Revenue rose.",
        "2025-01-01T00:00:00Z","2025-01-01T00:00:00Z","2025-02-01T00:00:00Z",
        digest("Revenue rose."),"documented",("get_news","get_fundamentals"))
    return Event("E","AAPL","320193","2025-01-02T00:00:00Z",500,(s,))

def test_resume_skips_completed_workers(tmp_path):
    class Worker:
        calls=[]
        def run(self,role,event,prior):
            self.calls.append(role)
            if len(self.calls)==2:
                raise RuntimeError("interrupted")
            return dict(role=role,report="report",claims=[],claim_parse_status="parsed")
    w=Worker()
    root=tmp_path/"run"
    branches=(("news","fundamentals"),)
    with locked_run(root,False,{"x":1}):
        with pytest.raises(RuntimeError):
            run_branches([sample_event()],w,root,branches=branches,managed=True)
    with locked_run(root,True,{"x":1}):
        runs=run_branches([sample_event()],w,root,branches=branches,managed=True)
    assert w.calls==["news","fundamentals","fundamentals"]
    assert len(runs)==2
    assert json.loads((root/"manifest.json").read_text())["runs"]==runs

def test_source_family_and_response_hash():
    t=SnapshotTools(sample_event())
    text=t.dispatch("get_news",{},{"get_news"})
    assert t.calls[0]["response_sha256"]==digest(text)
    assert t.calls[0]["source_families"]==["sec:one"]


def test_resume_requires_original_ledger(tmp_path):
    with pytest.raises(ValueError,match="existing budget ledger"):
        Budget(tmp_path/"missing.json",max_calls=2,limit_usd=".012",input_cap=1000,
               output_cap=1000,input_rate=2,output_rate=4,require_existing=True)
    assert not (tmp_path/"missing.json").exists()
