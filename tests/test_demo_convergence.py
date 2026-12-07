import numpy as np
import pytest
from tradingorchrl.demo.native_learning import Spec,Environment,Policy,fixture_kernel
from tradingorchrl.demo.convergence import Tree,optimise
from tradingorchrl.demo.tail_benchmark import distribution

def test_exact_gradient_matches_finite_difference():
    e=Environment(fixture_kernel(10000,2),Spec(loss_model="severity_mixture"),10000,2)
    t=Tree(e);w=Policy().weights;v,g,eta,_=t.objective(w)
    assert v==pytest.approx(distribution(e,Policy(w))["objective_bps"])
    for i,j in ((0,0),(1,3),(2,5)):
        h=np.zeros_like(w);h[i,j]=1e-5
        fd=(t.objective(w+h,eta)[0]-t.objective(w-h,eta)[0])/(2e-5)
        assert fd==pytest.approx(g[i,j],abs=1e-6)

@pytest.mark.parametrize("method",["exact","imitation","imitation_finetune"])
def test_model_informed_training(method):
    e=Environment(fixture_kernel(10000,2),Spec(loss_model="severity_mixture"),10000,2)
    p,a=optimise(e,method,updates=5)
    assert np.isfinite(p.weights).all()
    assert a["trained_metrics"]["objective_bps"]>=a["benchmarks"]["oracle"]["objective_bps"]-1e-7
    if method=="exact":assert a["trained_metrics"]["objective_bps"]<=a["initial_metrics"]["objective_bps"]+1e-7
    for phase in a["training"].values():
        assert all(b["objective"]<=a["objective"]+1e-9 for a,b in zip(phase,phase[1:]))
