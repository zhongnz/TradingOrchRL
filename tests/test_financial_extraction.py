import pytest
from tradingorchrl.evidence import Event,Source,digest
from tradingorchrl.pilot_run import fingerprint
from tradingorchrl.financial_extraction import extract,requests,reconcile_rows

def fixture(text="Income Statement In millions Q1 2025 Q1 2024 Revenue $ 100.0 $ 90.0 Costs"):
    s=Source("S","sec:A","https://www.sec.gov/x",text,"2025-02-01T00:00:00Z","2025-02-02T00:00:00Z",
        "2026-01-01T00:00:00Z",digest(text),"assumed_lag",("get_news",))
    e=Event("ABC-0000000001-25-000001","ABC","1","2025-02-02T00:00:00Z",500,(s,))
    entry=dict(fiscal_period_end="2024-12-31")
    spec=dict(metric_id="revenue",source_id="S",scope="consolidated",unit="USD_million",column_order="current_prior",
        section_start="Income Statement",section_end="Costs",period_unit_header="In millions Q1 2025 Q1 2024",
        row_label="Revenue",periods={"current":{"start":"2024-10-01","end":"2024-12-31"},
        "prior":{"start":"2023-10-01","end":"2023-12-31"}},xbrl_concepts=["Revenue"])
    mapping=dict(event_id=e.event_id,event_sha256=fingerprint(e.to_dict()),reviewer="reviewer",metrics=[spec])
    return e,entry,mapping

def test_extraction_no_reference_values():
    e,entry,m=fixture()
    r=extract(e,entry,m)
    assert r[0]["current"]=="100.0"
    assert r[0]["prior"]=="90.0"
    assert r[0]["source_excerpt"] in e.sources[0].text
    req=requests(r)
    assert len(req)==2 and req[0]["start"]=="2024-10-01"
    check=reconcile_rows(r,[dict(fact_id="revenue_current",status="available",selected={"value":"100040000"})])
    assert check[0]["status"]=="within_rounding"
    check=reconcile_rows(r,[dict(fact_id="revenue_current",status="available",selected={"value":"100060000"})])
    assert check[0]["status"]=="discrepancy"

def test_reject_ambiguous_rows_and_wrong_period():
    e,entry,m=fixture("Income Statement In millions Q1 2025 Q1 2024 Revenue 100 90 Revenue 100 90 Costs")
    assert extract(e,entry,m)[0]["status"]=="unavailable"
    m["metrics"][0]["periods"]["current"]["end"]="2025-12-31"
    with pytest.raises(ValueError,match="invalid period"):
        extract(e,entry,m)


def test_xbrl_requests_independent_of_extraction_success():
    from tradingorchrl.financial_extraction import requests_from_mapping
    e,entry,m=fixture("Income Statement In millions Q1 2025 Q1 2024 Revenue not available Costs")
    rows=extract(e,entry,m)
    assert rows[0]["status"]=="unavailable"
    assert len(requests_from_mapping(m))==2
    assert reconcile_rows(rows,[dict(fact_id="revenue_current",status="available",selected={"value":"100"})])[0]["status"]=="primary_unavailable"


def test_explicit_prior_year_column_and_corrupt_numbers():
    e,entry,m=fixture("Income Statement In millions Q1 2025 Q1 2024 Revenue 100 80 90 Costs")
    m["metrics"][0]["value_columns"]=[0,2]
    row=extract(e,entry,m)[0]
    assert row["current"]=="100" and row["prior"]=="90"
    e,entry,m=fixture("Income Statement In millions Q1 2025 Q1 2024 Revenue 22,520 22,,XXX 21,395 Costs")
    assert extract(e,entry,m)[0]["status"]=="unavailable"
    m["metrics"][0]["value_columns"]=[0,0]
    with pytest.raises(ValueError,match="column indices"):
        extract(e,entry,m)
