import json
from pathlib import Path
import pytest
from tradingorchrl.decision import JointModel,State,Planner,compare,fit_planner,evaluate
from tradingorchrl.sequential import Terms

def model(name):
    root=Path(__file__).parents[1]/"benchmarks/corporate_earnings"
    terms=Terms.from_dict(json.loads((root/"replay_terms_example.json").read_text()))
    spec=next(x for x in json.loads((root/"voi_models_example.json").read_text())["models"] if x["name"]==name)
    return JointModel(spec,terms,500)

def test_null_information_stops():
    m=model("uninformative")
    for lam in (0,.5):
        p,r=fit_planner(m,.95,lam)
        assert p(State()) in ("hold","hedge")
        assert r["expected_acquisitions"]==0
        assert r["objective_bps"]==pytest.approx(r["ru_objective_bps"])

def test_redundancy_is_not_independence():
    m=model("noisy_redundant")
    s=m.advance(State(),"primary","adverse")
    assert m.outcomes(s,"xbrl")[0][0]==pytest.approx(1.)
    n=m.advance(s,"xbrl","adverse")
    assert m.distribution(n)==m.distribution(s)
    with pytest.raises(ValueError,match="outside model support"):
        m.posterior(m.advance(s,"xbrl","benign"))

def test_nonmyopic_complementarity():
    m=model("complementary")
    for c in m.channels:
        for _,s in m.outcomes(State(),c):
            assert m.distribution(s)==m.distribution(State())
    p,r=fit_planner(m,.95,0)
    assert r["expected_acquisitions"]==pytest.approx(2)
    assert p(State()) in m.channels
    _,myopic=fit_planner(m,.95,0,"myopic")
    assert myopic["expected_acquisitions"]==0
    assert r["objective_bps"]<myopic["objective_bps"]

def test_exact_global_eta_and_policy_bound():
    for name in ("uninformative","noisy_redundant","complementary","missing_verification"):
        m=model(name)
        rows=compare(m,.95,.5)
        exact=rows[-1]
        assert exact["objective_bps"]==pytest.approx(exact["ru_objective_bps"])
        assert exact["objective_bps"]<=min(r["objective_bps"] for r in rows[:-1])+1e-8
        assert sum(x["probability"] for x in exact["loss_distribution"])==pytest.approx(1.)

def test_missing_observation_not_unqueried():
    m=model("missing_verification")
    s=m.advance(State(),"xbrl","unavailable")
    assert "xbrl" not in m.actions(s)
    assert m.distribution(s)!=m.distribution(State())
    with pytest.raises(ValueError):
        m.advance(s,"xbrl","consistent")

def test_masked_cost_and_deadline():
    m=model("complementary")
    from dataclasses import replace
    m.terms=replace(m.terms,horizon_steps=1)
    s=m.advance(State(),"primary","adverse")
    assert m.actions(s)==("hold","hedge")
    with pytest.raises(ValueError):
        m.advance(s,"xbrl","consistent")
