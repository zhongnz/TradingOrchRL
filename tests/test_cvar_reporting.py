import pytest
from tradingorchrl.decision import State,fit_planner,compare
from test_decision import model

def test_evaluation_eta_reproduces_es_for_every_policy():
    for name in ("uninformative","noisy_redundant","complementary","missing_verification"):
        for row in compare(model(name),.95,.5):
            assert row["ru_objective_at_evaluation_eta_bps"]==pytest.approx(row["objective_bps"])
            assert row["policy_eta_bps"]==row["eta_bps"]
            assert row["ru_objective_at_policy_eta_bps"]==row["ru_objective_bps"]

def test_fixed_action_values_include_forced_continuation():
    m=model("uninformative")
    p,row=fit_planner(m,.95,.5,"fixed")
    assert p.action_value_kind=="forced_order_continuation"
    assert p.action_values(State())[p(State())]==pytest.approx(p.fixed_value(State())[0])
    assert p.fixed_value(State())[0]+p.lam*p.eta==pytest.approx(row["ru_objective_at_policy_eta_bps"])
