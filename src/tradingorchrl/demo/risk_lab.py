"""Recompute policies on a finite hypothetical model, never live returns."""
from dataclasses import asdict
from ..hybrid import Ops,Delta,Donor,Kernel,Model,Scenario,Planner,evaluate,summarise,load,fit_excluding

POLICIES=("immediate","fixed_fund_news","heuristic","myopic_rn","myopic_rs","dp_rn","dp_rs")

def fixture_donors():
    """Explicitly invented operational increments, not empirical evidence."""
    rows=[]
    for i in range(5):
        event="FIXTURE-"+str(i);o=Ops(12000+i*100,2)
        for role in ("fundamentals","news"):
            d=Delta(3 if role=="fundamentals" else 2,2 if role=="fundamentals" else 1,2,0,.01+i*.001,15.+i*3)
            rows.append(Donor(event,event,event+"-"+role,o,role,d))
            first=d.apply(o,role)
            for next_role in ("fundamentals","news"):
                delta=Delta(1,1,0,0,.01,15.+i*3)
                rows.append(Donor(event,event,event+"-"+role+"-"+next_role,first,next_role,delta))
    return tuple(rows)

def scenarios(path=None):
    if path:
        _,donors,contexts=load(path)
        return donors,contexts
    return fixture_donors(),{"FIXTURE-CONTEXT":("FIXTURE-ISSUER",12200,2)}

def recompute(donors,contexts,event_id,scenario):
    issuer,size,sources=contexts[event_id]
    kernel=fit_excluding(donors,"event",event_id,12)
    model=Model(kernel,scenario);initial=model.initial(size,sources)
    out=[]
    for name in POLICIES:
        planner=Planner(model,name)
        leaves,actions=evaluate(model,initial,planner)
        out.append(dict(policy=name,initial_action=planner(initial),**summarise(leaves,scenario),
                        expected_action_counts=actions))
    return dict(event_id=event_id,scenario=asdict(scenario),rows=out,
                note="Hypothetical financial signals/returns; exact finite model evaluation. DP optimises fixed eta, not globally optimised CVaR. No native RL transfer or market forecast.")
