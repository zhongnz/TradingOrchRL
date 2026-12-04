import json
from pathlib import Path
import pytest
from tradingorchrl.evaluation import normalise_report,quote_status,numerical_check,inventory_checks,review_scores

def test_alias_and_citation_strings():
    raw={"claims":[{"claim":"Revenue 124.3","citations":[{"source_id":"S:1","exact_quote":"Revenue 124.3"}]},
          {"claim":"EPS","citations":['S:1: "EPS 2.40"']}]}
    r=normalise_report(json.dumps(raw),{"S:1":"Revenue 124.3 EPS 2.40"},{"S:1"})
    assert len(r["claims"])==2
    assert [c["citations"][0]["status"] for c in r["claims"]]==["exact","exact"]
    assert r["claims"][0]["status"]=="unverified"
    assert normalise_report(json.dumps(raw),{"S:1":"Revenue 124.3 EPS 2.40"},set())["claims"][0]["citations"][0]["status"]=="not_served"

def test_ambiguous_and_malformed():
    r=normalise_report('{"claims":[{"claim":"x","citations":["S:1: \\"a\\", \\"b\\""]}]}',{"S:1":"a b"},{"S:1"})
    assert r["claims"][0]["citations"][0]["status"]=="missing_quote"
    assert normalise_report('{"claims":[',{},set())["parse_status"]=="unparseable"

def test_quote_levels():
    assert quote_status("a b","a  b")=="whitespace_normalised"
    assert quote_status("Revenue rose...profit grew","Revenue rose yesterday; profit grew")=="ordered_fragments"
    assert quote_status("profit grew...Revenue rose","Revenue rose yesterday; profit grew")=="unmatched"

def test_numeric_rounding_units_and_scope():
    fact=dict(value="124300",unit="USD_million",period="Q1",scope="consolidated")
    o=dict(value="124.3",unit="USD_billion",period="Q1",scope="consolidated",rounding_increment="0.1")
    assert numerical_check(fact,o)["status"]=="within_rounding"
    assert numerical_check(fact,{**o,"value":"125"})["status"]=="numeric_mismatch"
    assert numerical_check(fact,{**o,"period":"Q2"})["status"]=="indeterminate"
    assert numerical_check(fact,{**o,"scope":"segment"})["status"]=="indeterminate"

def test_apple_inventory_reconciles():
    p=Path(__file__).parents[1]/"benchmarks/corporate_earnings/apple_2025q1_inventory.json"
    inv=json.loads(p.read_text())
    assert len(inv["facts"])==56
    assert len(inventory_checks(inv))==10
    assert all(c["status"]=="pass" for c in inventory_checks(inv))

def test_review_bounds():
    facts=[dict(id=x) for x in ["a","b","c"]]
    rows=[dict(fact_id=x,status=s,reviewer="reviewer") for x,s in zip("abc",["correct","indeterminate","omitted"])]
    m=review_scores(facts,rows)
    assert m["coverage_lower"]==1/3 and m["coverage_upper"]==2/3
    with pytest.raises(ValueError):
        review_scores(facts,rows[:1])


def test_prepare_score_preserves_original_and_checks_key(tmp_path):
    from tradingorchrl.evidence import Source,Event,digest
    from tradingorchrl.pilot_run import fingerprint,write_record
    from tradingorchrl.evaluate_reports import prepare,score
    def write(path,obj):
        path.write_text(json.dumps(obj),encoding="utf-8")
    e=Event("E","AAPL","320193","2025-01-02T00:00:00Z",500,(
        Source("S:1","sec:A","https://www.sec.gov/x","Revenue 124.3",
          "2025-01-01T00:00:00Z","2025-01-01T00:00:00Z","2025-02-01T00:00:00Z",
          digest("Revenue 124.3"),"documented",("get_news",)),))
    event_path=tmp_path/"event.json"
    write(event_path,e.to_dict())
    inv_path=tmp_path/"inventory.json"
    write(inv_path,dict(event_id="E",facts=[dict(id="rev",value="124.3",unit="USD_billion",period="Q1",scope="consolidated")]))
    run=tmp_path/"run";run.mkdir()
    trial=dict(event_id="E",event_hash=fingerprint(e.to_dict()),variant="B")
    name="trial_0000.json"
    report=json.dumps({"claims":[{"claim":"Revenue 124.3","citations":[{"source_id":"S:1","exact_quote":"Revenue 124.3"}]}]})
    record=dict(event_id="E",variant="B",repetition=0,report=report,claims=[],
                claim_parse_status="parse_failed",evidence=dict(served_source_ids=["S:1"]))
    write_record(run/(name+".checkpoint"),trial,record)
    write(run/name,record)
    write(run/"manifest.json",{"runs":[name]})
    write(run/"run_plan.json",{"trials":[trial]})
    original=(run/name).read_bytes()
    root=tmp_path/"prepared"
    s=prepare(run,event_path,inv_path,root)
    assert s[0]["recovered_claims"]==1 and s[0]["strict_claims"]==0
    assert (run/name).read_bytes()==original
    reviews=json.loads((root/"blinded_review_queue.json").read_text())
    assert "variant" not in reviews[0]
    reviews[0]["facts"][0].update(status="correct",reviewer="reviewer",report_excerpt="Revenue 124.3")
    reviewed=tmp_path/"reviewed.json"
    write(reviewed,reviews)
    assert score(root,reviewed,tmp_path/"scored")[0]["mean_coverage_lower"]==1
    key=root/"review_key_PRIVATE.json"
    changed=json.loads(key.read_text())
    changed[0]["variant"]="A"
    write(key,changed)
    with pytest.raises(ValueError,match="review key changed"):
        score(root,reviewed,tmp_path/"bad")
