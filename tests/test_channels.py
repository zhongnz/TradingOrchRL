import csv
import json
import pytest
from tradingorchrl.xbrl import select_fact,requests_from_inventory,filing_metadata
from tradingorchrl.market import snapshot

def metadata(accn,accepted,filed="2025-01-30"):
    return dict(accn=accn,filed=filed,accepted_at=accepted,form="10-Q")

def item(accn,val,start="2024-09-29",filed="2025-01-30"):
    return dict(accn=accn,val=val,start=start,end="2024-12-28",filed=filed,form="10-Q")

def data(rows):
    return {"facts":{"us-gaap":{"Revenue":{"units":{"USD":rows}}}}}

REQUEST=dict(fact_id="revenue",concepts=["Revenue"],unit="USD",start="2024-09-29",end="2024-12-28")
CUTOFF="2025-01-31T21:30:23Z"

def test_xbrl_exact_period_and_acceptance():
    meta={"old":metadata("old","2025-01-30T20:00:00Z"),
          "future":metadata("future","2025-01-31T12:00:00Z","2025-01-31")}
    rows=[item("old",124300),item("future",999,filed="2025-01-31"),item("old",888,start="2024-01-01"),item("unknown",777)]
    r=select_fact(data(rows),meta,REQUEST,CUTOFF,allow_assumed=True)
    assert r["selected"]["value"]=="124300"
    assert r["selected"]["accn"]=="old"
    assert select_fact(data(rows[1:]),meta,REQUEST,CUTOFF,allow_assumed=True)["status"]=="unavailable"
    with pytest.raises(ValueError):
        select_fact(data(rows),meta,REQUEST,CUTOFF)

def test_xbrl_duplicate_conflicts_and_no_fallback():
    meta={"old":metadata("old","2025-01-30T10:00:00Z"),"new":metadata("new","2025-01-30T20:00:00Z")}
    r=select_fact(data([item("old",1),item("new",2),item("new",3)]),meta,REQUEST,CUTOFF,allow_assumed=True)
    assert r["status"]=="ambiguous" and r["selected"] is None
    assert len(r["candidates"])==2

def test_market_excludes_future_and_checks_duplicate(tmp_path):
    p=tmp_path/"prices.csv"
    p.write_text("ticker,session,close_at,available_at,close,volume\n"
       "AAPL,2025-01-29,2025-01-29T21:00:00Z,2025-01-29T21:01:00Z,100,1000\n"
       "AAPL,2025-01-30,2025-01-30T21:00:00Z,2025-01-30T21:01:00Z,105,2000\n"
       "AAPL,2025-01-31,2025-01-31T21:00:00Z,2025-01-31T22:00:00Z,900,3000\n")
    kwargs=dict(provider="fixture",archive_id="fixture-1",allow_assumed=True)
    r=snapshot(p,"AAPL",CUTOFF,**kwargs)
    assert len(r["bars"])==2
    assert r["metrics"]["last_close"]==105
    assert r["metrics"]["last_close_to_close_return"]==pytest.approx(.05)
    assert r["metrics"]["annualised_log_return_volatility"] is None
    p.write_text(p.read_text()+p.read_text().splitlines()[1]+"\n")
    with pytest.raises(ValueError,match="duplicate"):
        snapshot(p,"AAPL",CUTOFF,**kwargs)

def test_inventory_mapping_excludes_segments():
    from pathlib import Path
    root=Path(__file__).parents[1]/"benchmarks/corporate_earnings"
    inv=json.loads((root/"apple_2025q1_inventory.json").read_text())
    starts=json.loads((root/"apple_2025q1_quarter_starts.json").read_text())
    rows=requests_from_inventory(inv,starts)
    assert len(rows)==36
    assert not any(r["fact_id"]=="china_revenue" for r in rows)
    assert next(r for r in rows if r["fact_id"]=="assets")["start"] is None
    assert next(r for r in rows if r["fact_id"]=="revenue")["start"]=="2024-09-29"
