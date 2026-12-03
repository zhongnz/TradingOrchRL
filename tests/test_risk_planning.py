import pytest
from tradingorchrl.core import Model, State, CONTEXTS, available, Action, COST, outcomes, done_after
from tradingorchrl.risk import expected_shortfall, ru_penalty
from tradingorchrl.planning import Planner, oracle, loss_support

def test_fractional_tail_and_atoms():
    assert expected_shortfall([0]*99+[200],.95)==pytest.approx(40)
    assert expected_shortfall([0,10,20],.5)==pytest.approx((20+5)/1.5)
    assert expected_shortfall([7]*4,.99)==pytest.approx(7)

def test_ru_representation():
    x=[0,0,2,10]
    alpha=.6
    values=[eta+sum(max(0,v-eta) for v in x)/len(x)/(1-alpha) for eta in x]
    assert min(values)==pytest.approx(expected_shortfall(x,alpha))

def test_oracle_dominates_fixed_threshold_myopic():
    m=Model()
    dp=Planner(m,m,eta=10,alpha=.95,lam=.5)
    my=Planner(m,m,eta=10,alpha=.95,lam=.5,myopic=True)
    for c in CONTEXTS:
        s=State(c)
        assert dp.value(s)[0]<=my.value(s)[0]+1e-9
        assert dp(s) in available(s)

def test_support_search():
    m=Model()
    value,p=oracle(m,m,alpha=.9,lam=.1)
    assert p.eta in loss_support(m,m)
    assert value==pytest.approx(p.population_cost())
    assert value<=Planner(m,m,eta=0,alpha=.9,lam=.1).population_cost()+1e-9
