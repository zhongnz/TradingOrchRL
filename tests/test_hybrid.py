from dataclasses import replace
import math
import pytest
from tradingorchrl.hybrid import Ops,Delta,Donor,Kernel,Model,Scenario,Planner,State,evaluate,summarise,validate_kernel,compare

def donors():
    rows=[]
    for i in range(5):
        e=f"E{i}";o=Ops(10000+i*100,2)
        for role in ("fundamentals","news"):
            d=Delta(2,1,2,0,.01,20.)
            rows.append(Donor(e,e,f"{e}-{role}",o,role,d))
            first=d.apply(o,role)
            for next_role in ("fundamentals","news"):
                rows.append(Donor(e,e,f"{e}-{role}-{next_role}",first,next_role,Delta(1,0,0,0,.01,20.)))
    return tuple(rows)

def test_joint_increment_and_support():
    k=Kernel(donors(),k=3)
    model=Model(k,Scenario())
    initial=model.initial(10000,2)
    outcomes=model.outcomes(initial,"fundamentals")
    assert sum(w for w,_ in outcomes)==pytest.approx(1)
    assert all(s.ops.claims==2 and s.ops.quoted==1 and s.ops.usd==.01 and s.ops.seconds==20 for _,s in outcomes)
    assert sum(w*s.belief for w,s in outcomes)==pytest.approx(initial.belief)
    assert Kernel(donors(),k=3).neighbours(Ops(10000,3),"news")==()
    with pytest.raises(ValueError):
        Delta(0,3,0,0,.01,20).apply(Ops(10000,2),"news")

def test_budget_and_deadline():
    k=Kernel(donors(),k=3)
    for c in (Scenario(budget_usd=.009),Scenario(deadline_seconds=19)):
        model=Model(k,c);s=model.initial(10000,2)
        assert model.actions(s)==("hold","hedge")
        with pytest.raises(ValueError):model.outcomes(s,"fundamentals")

def test_fixed_eta_dp_dominates_myopic_and_fixed():
    c=Scenario(lam=.2,eta_bps=20)
    model=Model(Kernel(donors(),k=3),c);s=model.initial(10000,2)
    results={}
    for policy in ("immediate","fixed_fund_news","myopic_rs","dp_rs"):
        leaves,_=evaluate(model,s,Planner(model,policy));results[policy]=summarise(leaves,c)
    assert results["fixed_fund_news"]["mean_workers"]==pytest.approx(2)
    assert results["fixed_fund_news"]["mean_api_usd"]==pytest.approx(.02)
    for name in ("immediate","fixed_fund_news","myopic_rs"):
        assert results["dp_rs"]["fixed_eta_ru_objective_bps"]<=results[name]["fixed_eta_ru_objective_bps"]+1e-9

def test_uninformative_no_free_lunch():
    c=Scenario(fund_accuracy=.5,news_accuracy=.5,repeat_accuracy=.5)
    model=Model(Kernel(donors(),k=3),c);s=model.initial(10000,2)
    assert Planner(model,"dp_rs")(s) in ("hold","hedge")
    assert all(n.belief==pytest.approx(c.prior) for _,n in model.outcomes(s,"news"))

def test_grouped_validation_and_pooled():
    ds=donors()
    rows,summary=validate_kernel(ds,"event",k=3)
    assert len(rows)==len(ds) and all(r["supported"] for r in rows)
    assert all(x["kernel"]==pytest.approx(0) for x in summary)
    contexts={f"E{i}":(f"E{i}",10000+i*100,2) for i in range(5)}
    rows,aggregate=compare(ds,contexts,Scenario(),"issuer",k=3)
    assert len(rows)==50 and len(aggregate)==10
    assert all(math.isfinite(x["objective_bps"]) for x in aggregate)
