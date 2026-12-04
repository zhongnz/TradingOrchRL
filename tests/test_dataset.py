import json
from pathlib import Path
import pytest
from tradingorchrl.dataset import plan,collect,seal,partition
from tradingorchrl.evidence import Event,Source,digest

def universe():
    p=Path(__file__).parents[1]/"benchmarks/empirical_earnings/universe.json"
    u=json.loads(p.read_text());u["issuers"]=u["issuers"][:1]
    return u
class Fake:
    def filings(self,cik,start,end):
        return [dict(accessionNumber="0000320193-25-000007",acceptanceDateTime="2025-01-30T21:30:23Z")]
    def collect(self,ticker,cik,row):
        text="Quarter ended December 28, 2024"
        s=Source("S","sec:A","https://www.sec.gov/x",text,"2025-01-30T21:30:23Z",
            "2025-01-31T21:30:23Z","2026-01-01T00:00:00Z",digest(text),"assumed_lag",("get_news",))
        return Event(ticker+"-"+row["accessionNumber"],ticker,cik,"2025-01-31T21:30:23Z",500,(s,))

def test_collect_and_review_seal(tmp_path):
    p=plan(universe(),Fake())
    root=tmp_path/"candidate"
    m=collect(p,root,Fake())
    assert not m["failures"] and len(m["events"])==1
    q=json.loads((root/"review_queue.json").read_text())
    review=tmp_path/"review.json";review.write_text(json.dumps(q))
    with pytest.raises(ValueError,match="review decision"):
        seal(root,review,tmp_path/"sealed")
    q[0].update(include=True,fiscal_period_end="2024-12-28",reviewer="reviewer",reason="quarterly earnings",source_excerpt="Quarter ended December 28, 2024")
    review.write_text(json.dumps(q))
    s=seal(root,review,tmp_path/"sealed")
    assert s["split_counts"]=={"development":1}
    assert (tmp_path/"sealed/development/events"/(q[0]["event_id"]+".json")).exists()
    assert not list((tmp_path/"sealed/test/events").iterdir())

def test_split_boundary():
    u=universe()
    assert partition("2025-09-30T23:59:59Z",u)=="development"
    assert partition(u["validation_start"],u)=="validation"
    assert partition(u["test_start"],u)=="test"


def test_retry_reuses_success_without_refetch(tmp_path):
    class Two(Fake):
        def filings(self,cik,start,end):
            first=super().filings(cik,start,end)[0]
            return [first,{**first,"accessionNumber":"0000320193-25-000008"}]
        def collect(self,ticker,cik,row):
            if row["accessionNumber"].endswith("000008"):
                raise ValueError("simulated failure")
            return super().collect(ticker,cik,row)
    p=plan(universe(),Two())
    old=tmp_path/"old"
    m=collect(p,old,Two())
    assert len(m["events"])==len(m["failures"])==1
    before=(old/m["events"][0]["path"]).read_bytes()
    class Retry(Fake):
        def collect(self,ticker,cik,row):
            assert row["accessionNumber"].endswith("000008")
            return super().collect(ticker,cik,row)
    new=tmp_path/"new"
    n=collect(p,new,Retry(),retry_from=old)
    assert not n["failures"] and n["reused_events"]==1 and len(n["events"])==2
    assert n["events"][0]==m["events"][0]
    assert (old/m["events"][0]["path"]).read_bytes()==before
    assert (new/n["events"][0]["path"]).read_bytes()==before
    assert len(json.loads((new/"review_queue.json").read_text()))==2
    (old/m["events"][0]["path"]).write_text("{}")
    with pytest.raises((ValueError,TypeError,KeyError)):
        collect(p,tmp_path/"bad",Retry(),retry_from=old)
