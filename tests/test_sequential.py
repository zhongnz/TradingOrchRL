import json
from pathlib import Path
import pytest
from tradingorchrl.evidence import Event,Source,digest
from tradingorchrl.pilot_run import fingerprint
from tradingorchrl.sequential import Investigation,Terms,pnl_bps,compare,scenario_summary

def fixture():
    s=Source("S","sec:one","https://www.sec.gov/x","Primary report",
             "2025-01-01T00:00:00Z","2025-01-01T00:00:00Z","2025-02-01T00:00:00Z",
             digest("Primary report"),"documented",("get_news",))
    e=Event("E","AAPL","320193","2025-01-02T00:00:00Z",500,(s,))
    base=Path(__file__).parents[1]/"benchmarks/corporate_earnings"
    t=Terms.from_dict(json.loads((base/"replay_terms_example.json").read_text()))
    o=json.loads((base/"replay_outcomes_example_PRIVATE.json").read_text())
    return e,t,o

def test_observation_boundary_and_action_mask():
    e,t,_=fixture()
    env=Investigation(e,t)
    state=env.observe()
    assert state["observations"]=={}
    assert "market" not in state["available_actions"]
    assert "xbrl" not in state["available_actions"]
    with pytest.raises(ValueError):
        env.step("market")
    assert env.observe()==state
    state=env.step("primary")
    assert state["observations"]["primary"]["sources"][0]["text"]=="Primary report"
    state["observations"]["primary"]["sources"][0]["text"]="changed"
    assert env.observe()["observations"]["primary"]["sources"][0]["text"]=="Primary report"
    assert "primary" not in env.actions()
    env.step("hold")
    assert env.actions()==()
    assert env.evaluate(-.2)["pnl"]==-100

def test_symmetric_hedge_and_delay():
    _,t,_=fixture()
    assert pnl_bps(500,-.2,"hedge",0,t)==pytest.approx(-50.3)
    assert pnl_bps(500,.2,"hedge",0,t)==pytest.approx(49.7)
    assert pnl_bps(500,-.2,"hedge",4,t)==pytest.approx(-75.3)

def test_weighted_tail_and_comparison():
    e,t,o=fixture()
    result=compare(e,t,o)
    assert len(result)==4
    hold=result[0]["metrics"]
    assert hold["es_bps"]==pytest.approx(100)
    assert hold["mean_cost_bps"]==0
    assert result[1]["metrics"]["es_bps"]==pytest.approx(50.3)
    assert all(r["metrics"]["mean_regret_bps"]>=0 for r in result)
    assert result[3]["metrics"]["mean_cost_bps"]==pytest.approx(.012)
    assert len(result[0]["outcomes"])==3

def test_reject_future_market_snapshot():
    e,t,_=fixture()
    market=dict(event_id=e.event_id,event_sha256=fingerprint(e.to_dict()),as_of=e.as_of,
        ticker="AAPL",price_basis="unadjusted_close",availability_basis="user_supplied_assumed",
        provider="fixture",archive_id="fixture",bars=[dict(ticker="AAPL",session="2025-01-02",
            close_at="2025-01-02T21:00:00Z",available_at="2025-01-02T21:01:00Z",close=100,volume=1000)])
    with pytest.raises(ValueError,match="future"):
        Investigation(e,t,market=market)
