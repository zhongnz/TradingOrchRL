import math
import numpy as np
import pytest
from tradingorchrl.core import Model, State, CONTEXTS, Action, terminal, features
from tradingorchrl.exact import exact_evaluate, weighted_tail
from tradingorchrl.planning import oracle
from tradingorchrl.policies import LinearPolicy
from tradingorchrl.sweep import aggregate

def test_weighted_tail_with_atoms():
    var,es=weighted_tail({0:.99,200:.01},.95)
    assert var==0
    assert es==pytest.approx(40)
    assert weighted_tail({7:1.},.99)==pytest.approx((7,7))

def test_stop_exact_manual():
    m=Model()
    r=exact_evaluate(lambda s:Action.STOP,m,m,.95,.5)
    values=[(terminal(State(c),z,m),w/len(CONTEXTS))
            for c in CONTEXTS for z,w in ((0,.75),(1,.25))]
    assert r["mean_cost_bps"]==0
    assert r["mean_regret_bps"]==pytest.approx(sum(v["regret"]*w for v,w in values))
    assert r["expected_actions"]==pytest.approx({"STOP":1.})
    assert r["probability_mass"]==pytest.approx(1.)

@pytest.mark.parametrize("lam",[0.,.5])
def test_dp_matches_independent_exact_evaluator(lam):
    m=Model()
    v,p=oracle(m,m,.95,lam)
    r=exact_evaluate(p,m,m,.95,lam)
    assert r["objective_bps"]==pytest.approx(v,abs=1e-9)

def test_stochastic_exact_does_not_consume_rng_and_dominated_by_dp():
    import copy
    m=Model()
    p=LinearPolicy(len(features(State(CONTEXTS[0]))),seed=44)
    state=copy.deepcopy(p.rng.bit_generator.state)
    r=exact_evaluate(p,m,m,.9,.5)
    assert r==exact_evaluate(p,m,m,.9,.5)
    assert p.rng.bit_generator.state==state
    assert r["probability_mass"]==pytest.approx(1.)
    assert sum(x["probability"] for x in r["loss_distribution"])==pytest.approx(1.)
    v,_=oracle(m,m,.9,.5)
    assert r["objective_bps"]>=v-1e-9

def test_checkpoint_does_not_change_training():
    m=Model()
    dim=len(features(State(CONTEXTS[0])))
    a,b=LinearPolicy(dim),LinearPolicy(dim)
    checkpoints=[]
    a.train(m,m,batches=2,batch_size=16,lam=.5,seed=4)
    b.train(m,m,batches=2,batch_size=16,lam=.5,seed=4,
            checkpoint=lambda i,p:checkpoints.append((i,exact_evaluate(p,m,m))))
    assert [i for i,_ in checkpoints]==[0,1,2]
    assert np.array_equal(a.weights,b.weights)

def test_frontier_aggregation():
    rows=[{"policy":"p","lambda":l,"seed":s,"economic_cost_bps":c,"es_bps":e,
           "objective_bps":c+l*e,"optimality_gap_bps":0.,"delta_es_bps":1.}
          for s in (42,44) for l,c,e in ((0.,1.,4.),(.5,2.,2.),(1.,3.,3.))]
    result=aggregate(rows)
    assert [r["nondominated_within_policy"] for r in result]==[True,True,False]
    assert all(r["seeds"]==2 for r in result)


@pytest.mark.parametrize("alpha,expected",[
    (math.nextafter(.95,0.),0.),
    (.95,0.),
    (math.nextafter(.95,1.),1.20),
    (.95+5e-15,1.20),
])
def test_var_boundary_no_tolerance(alpha,expected):
    var,es=weighted_tail({0.:.95,1.20:.05},alpha)
    assert var==expected
    assert es==pytest.approx(1.20)


def test_var_ignores_zero_mass_atoms():
    assert weighted_tail({-10.:0.,0.:.5,1.20:.5,99.:0.},.5)==pytest.approx((0.,1.20))
