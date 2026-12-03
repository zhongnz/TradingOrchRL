import numpy as np
import pytest
from tradingorchrl.core import Model,State,CONTEXTS,features
from tradingorchrl.policies import LinearPolicy
from tradingorchrl.exact import exact_evaluate
from tradingorchrl.diagnostics import exact_gradient,oracle_examples,imitate_oracle
from tradingorchrl.planning import oracle

def test_exact_gradient_matches_central_difference():
    m=Model()
    p=LinearPolicy(len(features(State(CONTEXTS[0]))))
    eta,alpha,lam=20.,.95,.5
    def objective():
        r=exact_evaluate(p,m,m,alpha,lam)
        return (r["mean_cost_bps"]+r["mean_regret_bps"]+lam*eta+
                lam/(1-alpha)*sum(a["probability"]*max(0.,a["loss_bps"]-eta)
                                 for a in r["loss_distribution"]))
    g=exact_gradient(p,m,m,eta,alpha,lam)
    for a,i in ((0,0),(4,1),(5,p.weights.shape[1]-1)):
        eps=1e-5
        p.weights[a,i]+=eps
        upper=objective()
        p.weights[a,i]-=2*eps
        lower=objective()
        p.weights[a,i]+=eps
        assert g[a,i]==pytest.approx((upper-lower)/(2*eps),abs=2e-6)

def test_imitation_probe():
    m=Model()
    p=LinearPolicy(len(features(State(CONTEXTS[0]))))
    opt,planner=oracle(m,m,.95,.5)
    examples=oracle_examples(planner,m)
    greedy,accuracy=imitate_oracle(p,examples,steps=10)
    assert 0<=accuracy<=1
    assert exact_evaluate(greedy,m,m,.95,.5)["objective_bps"]>=opt-1e-9
