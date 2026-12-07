import math
from dataclasses import replace
import pytest
from tradingorchrl.demo.native_learning import Spec,Environment,Policy,fixture_kernel,train
from tradingorchrl.demo.tail_benchmark import atoms,distribution,oracle,benchmarks,SEVERITIES,sweep

def env(model="severity_mixture",lam=.5):
    return Environment(fixture_kernel(10000,2),Spec(loss_model=model,lam=lam),10000,2)

def test_severity_preserves_conditional_mean_and_bound():
    e=env()
    o=e.outcomes(e.initial,"news")[0][1]
    c,ls=atoms(e,o)
    assert sum(p for p,_ in ls)==pytest.approx(1)
    assert sum(p*l for p,l in ls)==pytest.approx(e.terminal(o)[1])
    assert max(l for _,l in ls)<=e.spec.exposure_bps
    assert sum(p*m for p,m in SEVERITIES)==pytest.approx(1)

def test_exact_global_oracle_and_stop_baselines():
    e=env()
    p,m=oracle(e);b=benchmarks(e)
    assert m["objective_bps"]==pytest.approx(distribution(e,p)["objective_bps"])
    assert m["objective_bps"]<=min(v["objective_bps"] for v in b["rows"].values())+1e-8
    assert b["rows"]["one_news"]["mean_workers"]==pytest.approx(1.)
    assert b["rows"]["one_news"]["voluntary_stop_probability"]==pytest.approx(1.)
    assert b["oracle_objective_gain_bps"]>=-1e-8

def test_mixture_training_records_tail_signal_and_reproducibility():
    e=env()
    p,a=train(e,updates=2,batch_size=8,seed=42)
    q,b=train(e,updates=2,batch_size=8,seed=42)
    assert a==b
    assert any(x["mass_above_var"]>0 for x in a["training"])
    assert any(x["mean_positive_excess_bps"]>0 for x in a["training"])
    assert a["trained_metrics"]["proxy_es_bps"]>=a["trained_metrics"]["mean_proxy_loss_bps"]
    assert a["benchmarks"]["oracle"]["objective_bps"]<=a["trained_metrics"]["objective_bps"]+1e-8

def test_invalid_shock_bound():
    with pytest.raises(ValueError):Spec(loss_model="severity_mixture",shock_fraction=.5).validate()


def test_known_risk_sensitive_optimum_differs():
    from tradingorchrl.hybrid import Ops,Delta,Donor,Kernel
    o=Ops(10000,2);ds=[]
    for i in range(12):
        event=str(i)
        # Fundamentals usually yields sufficient evidence, occasionally none.
        # News always yields two matched claims: worse mean, better tail.
        d=Delta(0,0,2,1,.01,10.) if i<2 else Delta(3,3,2,0,.01,10.)
        ds.append(Donor(event,event,event+"-f",o,"fundamentals",d))
        ds.append(Donor(event,event,event+"-n",o,"news",Delta(2,2,2,0,.01,10.)))
    e=Environment(Kernel(ds,k=12),Spec(max_workers=1,loss_model="severity_mixture",lam=.5),10000,2)
    b=benchmarks(e)
    assert b["rows"]["oracle_rn"]["initial_action_probabilities"]=={"fundamentals":1.}
    assert b["rows"]["oracle_rs"]["initial_action_probabilities"]=={"news":1.}
    assert b["oracle_objective_gain_bps"]>0
    assert b["rows"]["oracle_rs"]["proxy_es_bps"]<b["rows"]["oracle_rn"]["proxy_es_bps"]

def test_legacy_saturated_tail_can_remain_degenerate():
    from tradingorchrl.hybrid import Ops,Delta,Donor,Kernel
    o=Ops(10000,2);ds=[]
    for i in range(12):
        event=str(i)
        for role in ("fundamentals","news"):
            d=Delta(0,0,2,1,.01,10.) if i<2 else Delta(3,3,2,0,.01,10.)
            ds.append(Donor(event,event,event+role,o,role,d))
    e=Environment(Kernel(ds,k=12),Spec(max_workers=1,loss_model="legacy",lam=.5),10000,2)
    b=benchmarks(e)
    assert b["rows"]["untrained"]["mass_above_var"]==0
    assert b["rows"]["untrained"]["proxy_var_bps"]==pytest.approx(100.)
    assert b["oracle_objective_gain_bps"]==pytest.approx(0.)
