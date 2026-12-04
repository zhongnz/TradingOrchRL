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
