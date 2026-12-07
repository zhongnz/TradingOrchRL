"""Finite-support risk diagnostics for the native operational proxy.

No market outcomes, calibrated shocks, semantic labels or paid calls.
Global eta minimisation, not a dynamic/conditional CVaR recursion.
"""
from dataclasses import asdict,replace
from collections import defaultdict
from functools import lru_cache
import math
import numpy as np
from ..exact import weighted_tail
from .native_learning import ACTIONS,Environment,Policy,FEATURES,fixture_kernel
from ..hybrid import load,fit_excluding
from ..pilot_run import fingerprint

# Independent stipulated severity variation, mean multiplier exactly one.
# Not a market return distribution or estimated stress probability.
SEVERITIES=((.40,.5),(.40,1.),(.19,1.9),(.01,3.9))
MODELS=("legacy","severity_mixture")

def atoms(env,o):
    cost,loss=env.terminal(o)
    if env.spec.loss_model=="legacy":
        return cost,((1.,loss),)
    return cost,tuple((p,loss*m) for p,m in SEVERITIES)

class Deterministic:
    def __init__(self,choose):self.choose=choose
    def distribution(self,o,allowed):
        a=self.choose(o,allowed)
        if a not in allowed:raise ValueError("benchmark action outside mask")
        return None,np.array([ACTIONS.index(a)]),np.array([1.])

def distribution(env,policy):
    mass=defaultdict(float);actions=defaultdict(float);mc=ml=workers=early=0.
    def visit(o,w):
        nonlocal mc,ml,workers,early
        allowed=env.actions(o);_,ids,probs=policy.distribution(o,allowed)
        for i,p in zip(ids,probs):
            a=ACTIONS[i];z=w*float(p)
            if z==0:continue
            actions[a]+=z
            if a=="stop":
                cost,ls=atoms(env,o)
                mc+=z*cost;workers+=z*o.steps
                if any(x!="stop" for x in allowed):early+=z
                for q,l in ls:mass[l]+=z*q;ml+=z*q*l
            else:
                for q,n in env.outcomes(o,a):visit(n,z*q)
    visit(env.initial,1.)
    var,es=weighted_tail(mass,env.spec.alpha)
    return dict(mean_cost_bps=mc,mean_proxy_loss_bps=ml,proxy_var_bps=var,proxy_es_bps=es,
                objective_bps=mc+ml+env.spec.lam*es,mean_workers=workers,expected_actions=dict(actions),
                voluntary_stop_probability=early,initial_action_probabilities={
                    ACTIONS[i]:float(p) for i,p in zip(*policy.distribution(env.initial,env.actions(env.initial))[1:])},
                mass_at_var=mass[var],mass_above_var=math.fsum(p for l,p in mass.items() if l>var),
                loss_support_size=len(mass),loss_distribution=[dict(loss_bps=l,probability=p) for l,p in sorted(mass.items())])

def oracle(env):
    """Min over global eta and deterministic finite-horizon Markov policies.

    For fixed eta the terminal RU loss is additive in the expectation.
    Minima occur at a member of the union of reachable terminal loss supports.
    No oracle uses realised severity or a private label as an observation.
    """
    c=env.spec
    seen=set();support=set()
    def collect(o):
        if o in seen:return
        seen.add(o)
        for a in env.actions(o):
            if a=="stop":support.update(l for _,l in atoms(env,o)[1])
            else:
                for _,n in env.outcomes(o,a):collect(n)
    collect(env.initial)
    best=None
    for eta in sorted(support) if c.lam else [0.]:
        @lru_cache(None)
        def solve(o):
            vals={}
            for a in env.actions(o):
                if a=="stop":
                    cost,ls=atoms(env,o)
                    vals[a]=cost+math.fsum(p*(l+c.lam*max(0.,l-eta)/(1-c.alpha)) for p,l in ls)
                else:vals[a]=math.fsum(p*solve(n)[0] for p,n in env.outcomes(o,a))
            a=min(vals,key=vals.get)
            return vals[a],a
        value=solve(env.initial)[0]+c.lam*eta
        if best is None or value<best[0]-1e-10:
            # Freeze choices now; loop variable eta must not leak into policy.
            choices={o:solve(o)[1] for o in seen}
            best=(value,eta,Deterministic(lambda o,allowed,choices=choices:choices[o]))
    value,eta,policy=best
    metrics=distribution(env,policy)
    if not math.isclose(value,metrics["objective_bps"],abs_tol=1e-7,rel_tol=1e-10):
        raise ArithmeticError("global RU optimum/evaluated ES mismatch")
    return policy,dict(metrics,eta_bps=eta,reachable_states=len(seen),candidate_thresholds=len(support))

def baseline(role,second=None):
    def choose(o,allowed):
        desired=role if o.steps==0 else second if o.steps==1 else "stop"
        if desired in allowed:return desired
        return "stop" if "stop" in allowed else allowed[0]
    return Deterministic(choose)

def benchmarks(env):
    neutral=Environment(env.kernel,replace(env.spec,lam=0.),env.initial.size,env.initial.sources)
    rn,_=oracle(neutral);rs,optimal=oracle(env)
    policies={"one_fundamentals":baseline("fundamentals"),"one_news":baseline("news"),
              "fixed_fund_news":baseline("fundamentals","news"),"fixed_news_fund":baseline("news","fundamentals"),
              "untrained":Policy(),"oracle_rn":rn,"oracle_rs":rs}
    rows={k:distribution(env,p) for k,p in policies.items()}
    if any(v["objective_bps"]<optimal["objective_bps"]-1e-7 for v in rows.values()):
        raise ArithmeticError("baseline beats exact oracle")
    # Compare policies on identical states with common action masks, not only root.
    seen=set();different=0
    def visit(o):
        nonlocal different
        if o in seen:return
        seen.add(o);allowed=env.actions(o)
        if rn.choose(o,allowed)!=rs.choose(o,allowed):different+=1
        for a in allowed:
            if a!="stop":
                for _,n in env.outcomes(o,a):visit(n)
    visit(env.initial)
    return dict(rows=rows,oracle=optimal,oracle_action_disagreements=different,
                reachable_states=len(seen),oracle_objective_gain_bps=rows["oracle_rn"]["objective_bps"]-optimal["objective_bps"])

def sampled_path(env,policy,scenario_rng,action_rng):
    o=env.initial;g=np.zeros_like(policy.weights)
    while True:
        allowed=env.actions(o);x,ids,p=policy.distribution(o,allowed)
        j=int(action_rng.choice(len(ids),p=p));a=ACTIONS[ids[j]]
        g[ids]-=p[:,None]*x;g[ids[j]]+=x
        if a=="stop":return o,g
        ns=env.outcomes(o,a);o=ns[int(scenario_rng.integers(len(ns)))][1]

def train_mixture(env,*,updates=60,batch_size=128,seed=42):
    """Sample operational trajectories, integrate severity exactly.

    Global eta is exact under the fitted finite model each update (model-informed
    calibration); the policy-gradient estimator is still sampled REINFORCE.
    This avoids scarce severe-shock draws in small calibration batches.
    """
    if type(updates) is not int or not 1<=updates<=150 or type(batch_size) is not int or not 8<=batch_size<=512 or type(seed) is not int or seed<0:
        raise ValueError("invalid training settings")
    p=Policy();c=env.spec;before=distribution(env,p);hist=[]
    # Identical gradient RNG substreams to legacy training.
    _,_,gr,ga=[np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(4)]
    for step in range(updates):
        m=distribution(env,p);eta=m["proxy_var_bps"] if c.lam else 0.
        records=[sampled_path(env,p,gr,ga) for _ in range(batch_size)]
        vals=[];hinges=[]
        for o,g in records:
            cost,ls=atoms(env,o)
            mean=math.fsum(w*l for w,l in ls)
            hinge=math.fsum(w*max(0.,l-eta) for w,l in ls)
            vals.append(cost+mean+c.lam*hinge/(1-c.alpha));hinges.append(hinge)
        values=np.array(vals);baseline=(values.sum()-values)/(batch_size-1)
        g=sum(r[1]*(v-b)/160. for r,v,b in zip(records,values,baseline))/batch_size
        p.weights-=.15*g
        hist.append(dict(update=step+1,eta_bps=eta,mean_transformed_cost_bps=float(values.mean()),
                         mass_above_var=m["mass_above_var"],mean_positive_excess_bps=float(np.mean(hinges)),
                         zero_tail_excess=not any(hinges)))
    return p,dict(kind="native_operational_reinforce_v2",feature_names=list(FEATURES),actions=list(ACTIONS),
                  spec=asdict(c),weights=p.weights.tolist(),updates=updates,batch_size=batch_size,seed=seed,
                  initial_metrics=before,trained_metrics=distribution(env,p),training=hist,
                  severity_atoms=[dict(probability=w,multiplier=m) for w,m in SEVERITIES],
                  benchmarks=benchmarks(env),
                  note="Model-informed exact global quantile, sampled operational REINFORCE, severity integrated analytically. Hypothetical proxy loss only; no financial efficacy.")

def sweep(kernel,size,sources,spec,*,updates=60,batch_size=128,seed=42,train_policies=False,train_reference=False):
    """Prespecified grid; report all cells, including no separation."""
    from .native_learning import train
    rows=[]
    for latency in (.02,.1,.2,.5,1.):
      for model in MODELS:
        for alpha in (.80,.90,.95,.99):
            for lam in (.1,.5,1.):
                c=replace(spec,loss_model=model,alpha=alpha,lam=lam,latency_bps_per_second=latency)
                env=Environment(kernel,c,size,sources)
                b=benchmarks(env);r=b["rows"]
                entry=dict(model=model,alpha=alpha,lam=lam,latency_bps_per_second=latency,oracle_action_disagreements=b["oracle_action_disagreements"],
                           oracle_objective_gain_bps=b["oracle_objective_gain_bps"],
                           oracle_rn=r["oracle_rn"],oracle_rs=r["oracle_rs"],baselines=b)
                if train_policies or (train_reference and model=="severity_mixture" and alpha==.95 and lam==.5 and latency in (.02,1.)):
                    neutral=Environment(kernel,replace(c,lam=0.),size,sources)
                    rn,_=train(neutral,updates=updates,batch_size=batch_size,seed=seed)
                    rs,a=train(env,updates=updates,batch_size=batch_size,seed=seed)
                    entry.update(learned_rn=distribution(env,rn),learned_rs=distribution(env,rs),
                                 max_weight_difference=float(np.max(np.abs(rn.weights-rs.weights))),
                                 eta_history=[x["eta_bps"] for x in a["training"]])
                rows.append(entry)
    return rows

def cli():
    import argparse,json
    from pathlib import Path
    from .native_learning import Spec
    from ..budget import atomic_json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transitions",required=True);p.add_argument("--event-id",required=True)
    p.add_argument("--output",required=True);p.add_argument("--train-grid",action="store_true")
    p.add_argument("--train-reference",action="store_true",help="Train the two disclosed severity scenarios (.02 and 1 bps/s), not the whole grid")
    p.add_argument("--updates",type=int,default=60);p.add_argument("--batch-size",type=int,default=128)
    a=p.parse_args();m,ds,contexts=load(a.transitions)
    _,size,sources=contexts[a.event_id];k=fit_excluding(ds,"event",a.event_id,12)
    c=Spec()
    rows=sweep(k,size,sources,c,updates=a.updates,batch_size=a.batch_size,train_policies=a.train_grid,train_reference=a.train_reference)
    result=dict(kind="native_proxy_tail_sensitivity_v1",event_id=a.event_id,transitions_sha256=m["transitions_sha256"],
                spec=asdict(c),severity_atoms=SEVERITIES,training_grid=a.train_grid,training_reference=a.train_reference,rows=rows,
                note="Prespecified hypothetical stress distribution and exact finite model, target event excluded. Not financial validation.")
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise ValueError("refusing to overwrite prior sensitivity result")
    atomic_json(path,result)
    print(json.dumps(dict(cells=len(rows),positive_oracle_gain=sum(r["oracle_objective_gain_bps"]>1e-8 for r in rows),output=a.output)))
if __name__=="__main__":cli()
