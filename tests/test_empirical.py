import json
from datetime import datetime, timezone
import pytest
from tradingorchrl.evidence import Event,Source,digest,validate_claims,stress_loss_bps
from tradingorchrl.edgar import Edgar
from tradingorchrl.tradingagents_adapter import SnapshotTools,parse_claim_block
from tradingorchrl.calibration import run_branches,BRANCHES

def event():
    s=Source("S1","sec:A","https://www.sec.gov/x","Revenue rose 10%.",
        "2025-01-01T12:00:00Z","2025-01-01T13:00:00Z","2025-03-01T00:00:00Z",
        digest("Revenue rose 10%."),"documented",("get_news",))
    return Event("E1","AAPL","320193","2025-01-02T00:00:00Z",500,(s,))

def test_future_and_hash_rejected():
    from dataclasses import replace
    e=event()
    assert e.validate()==e
    with pytest.raises(ValueError):
        replace(e,as_of="2025-01-01T12:30:00Z").validate()
    with pytest.raises(ValueError):
        replace(e,sources=(replace(e.sources[0],text="changed"),)).validate()
    with pytest.raises(ValueError):
        replace(e,sources=(replace(e.sources[0],availability_basis="assumed_lag"),)).validate()

def test_frozen_tools_and_citations():
    t=SnapshotTools(event())
    result=json.loads(t.dispatch("get_news",{"end_date":"2099-01-01"},{"get_news"}))
    assert result["as_of"]==event().as_of
    assert len(result["sources"])==1
    assert not json.loads(t.dispatch("get_news",{},set()))["sources"]
    claims=validate_claims([{"claim":"Revenue rose 10%.","citations":[{"source_id":"S1","quote":"Revenue rose 10%."}]}],event().sources)
    assert claims[0]["citation_status"]=="matched"
    assert claims[0]["status"]=="unverified" and claims[0]["materiality_bps"] is None
    assert validate_claims([{"claim":"x","citations":[{"source_id":"S1","quote":"fabricated"}]}],event().sources)[0]["citation_status"]=="unmatched"

def test_parse_and_stress():
    assert parse_claim_block('report\n```json\n{"claims":[]}\n```')==[]
    assert parse_claim_block("bad")==None
    assert stress_loss_bps(500,.2)==100

def test_edgar_fixture():
    table=dict(accessionNumber=["0000320193-25-000001"],filingDate=["2025-01-01"],
        acceptanceDateTime=["2025-01-01T12:00:00Z"],form=["8-K"],items=["2.02"],primaryDocument=["a.htm"])
    def fetch(url):
        if "submissions/" in url:
            return json.dumps({"filings":{"recent":table,"files":[]}}).encode()
        return b"<DOCUMENT><TYPE>8-K\n<TEXT><html><p>Revenue rose 10%.</p></html></TEXT></DOCUMENT>"
    c=Edgar("Research test test@example.org",fetch=fetch)
    row=c.filings("320193","2025-01-01","2025-06-30")[0]
    e=c.collect("AAPL","320193",row)
    assert e.sources[0].text=="Revenue rose 10%."
    assert e.sources[0].availability_basis=="assumed_lag"
    assert e.validate(True)

def test_branch_isolation(tmp_path):
    class Worker:
        def run(self,role,e,prior):
            return dict(role=role,report=str(len(prior)),claims=[],claim_parse_status="parsed")
    runs=run_branches([event()],Worker(),tmp_path/"runs")
    assert len(runs)==6
    rows=[json.loads((tmp_path/"runs"/name).read_text()) for name in runs]
    assert [r["report"] for r in rows]==["0","0","0","1","0","1"]


def test_oversize_submission_uses_only_indexed_documents():
    from tradingorchrl.edgar import ResponseTooLarge
    seen=[]
    def fetch(url):
        seen.append(url)
        if url.endswith(".txt"):
            raise ResponseTooLarge("SEC response exceeds size limit")
        if url.endswith("-index.htm"):
            return b"""<table summary="Document Format Files"><tr><th>Seq</th></tr>
              <tr><td>1</td><td>8-K</td><td><a href="/ix?doc=foo">a.htm</a>&nbsp;&nbsp;<span>iXBRL</span></td><td>8-K</td><td>100</td></tr>
              <tr><td>2</td><td>Press release</td><td><a href="release.htm">release.htm</a></td><td>EX-99.1</td><td>200</td></tr>
              <tr><td>3</td><td>Image</td><td>graphic.jpg</td><td>GRAPHIC</td><td>300</td></tr></table>"""
        if url.endswith("/a.htm"):
            return b"<html><p>Quarterly earnings.</p></html>"
        if url.endswith("/release.htm"):
            return b"<html><p>Revenue rose.</p></html>"
        raise AssertionError(url)
    row=dict(accessionNumber="0000320193-25-000001",acceptanceDateTime="2025-01-01T12:00:00Z",primaryDocument="a.htm")
    e=Edgar("Test test@example.org",fetch=fetch).collect("AAPL","320193",row)
    assert [s.text for s in e.sources]==["Quarterly earnings.","Revenue rose."]
    assert len(seen)==4 and all("graphic.jpg" not in url for url in seen)
    assert e.sources[1].url.endswith("release.htm")
    assert e.sources[1].source_id.endswith(":doc:2")
    assert e.as_of=="2025-01-02T12:00:00+00:00"
    with pytest.raises(ValueError,match="primary/earnings exhibit"):
        Edgar("Test test@example.org",fetch=fetch).collect("AAPL","320193",{**row,"primaryDocument":"wrong.htm"})
