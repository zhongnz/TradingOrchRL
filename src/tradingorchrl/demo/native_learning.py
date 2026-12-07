"""Learned native research allocation on a shared observable operational state.

The loss is a stipulated exposure-weighted evidence-shortfall proxy, NOT
realised financial loss, correctness, materiality or alpha. No future outcomes,
private evaluator labels or self-reported confidence are used.
"""
from dataclasses import asdict,dataclass
from collections import defaultdict
import math
import numpy as np

from ..hybrid import Ops,Delta,Donor,Kernel,fit_excluding,load
from ..exact import weighted_tail
from ..pilot_run import fingerprint

ACTIONS=("fundamentals","news","stop")
FEATURES=("intercept","stage","last_fund","last_news","claims_capped","quotes_capped",
          "quote_fraction","source_fraction","failure_fraction","worker_cost","worker_time","log_source_size")
VERSION="native_operational_reinforce_v1"

@dataclass(frozen=True)
class Spec:
    exposure_bps:float=500.
    lam:float=.5
    alpha:float=.95
    quote_target:int=3
    shock_fraction:float=.20
    latency_bps_per_second:float=.02
    nav_usd:float=100_000_000.
    worker_budget_usd:float=2.
    worker_deadline_seconds:float=180.
    max_workers:int=2
    allowed:tuple=("fundamentals","news")
    loss_model:str="legacy"

    def validate(self):
        for k in ("exposure_bps","lam","alpha","shock_fraction","latency_bps_per_second","nav_usd","worker_budget_usd","worker_deadline_seconds"):
            v=getattr(self,k)
            if not math.isfinite(v) or v<0:raise ValueError("invalid learning scenario "+k)
        if not 0<self.alpha<1 or self.shock_fraction>1 or self.nav_usd<=0 or not 1<=self.quote_target<=10:
            raise ValueError("invalid proxy or risk parameters")
        if self.max_workers not in (1,2) or not self.allowed or len(set(self.allowed))!=len(self.allowed) or not set(self.allowed)<=set(ACTIONS[:2]):
            raise ValueError("one or two authorised research roles and at most two workers required")
        if self.loss_model not in ("legacy","severity_mixture") or (self.loss_model=="severity_mixture" and self.shock_fraction*3.9>1):
            raise ValueError("unsupported severity model or shock exceeds 100 percent")
        return self

def features(o):
    o.validate()
    return np.array([1.,o.steps/2.,float(o.last=="fundamentals"),float(o.last=="news"),
                     min(o.claims,10)/10.,min(o.quoted,10)/10.,
                     o.quoted/o.claims if o.claims else 0.,o.served/o.sources,
                     o.failures/max(1,o.steps),min(o.usd,1.),min(o.seconds,300.)/300.,
                     min(1.,math.log1p(o.size)/16.)],dtype=float)

class Environment:
    def __init__(self,kernel,spec,size,sources):
        self.kernel=kernel;self.spec=spec.validate();self.initial=Ops(size,sources).validate()

    def actions(self,o):
        a=[]
        if o.steps<self.spec.max_workers:
            for role in self.spec.allowed:
                ns=self.kernel.neighbours(o,role)
                if ns and all(o.usd+d.delta.usd<=self.spec.worker_budget_usd+1e-12 and
                              o.seconds+d.delta.seconds<=self.spec.worker_deadline_seconds+1e-9 for _,d in ns):
                    a.append(role)
        # No initial voluntary stop if an acquisition is supported. Native
        # governance may additionally remove actions; never force unsafe work.
        if o.steps or not a:a.append("stop")
        return tuple(a)

    def outcomes(self,o,role):
        if role not in self.actions(o) or role=="stop":raise ValueError("unsupported worker transition")
        ns=self.kernel.neighbours(o,role)
        return tuple((1/len(ns),d.delta.apply(o,role)) for _,d in ns)

    def terminal(self,o):
        c=self.spec
        # Cap quotation benefit; require both source service and at least one
        # matched claim for any nonzero mechanical sufficiency. No semantic
        # assertion; a longer report is not necessarily better research.
        sufficiency=min(1.,o.quoted/c.quote_target)*o.served/o.sources
        loss=c.exposure_bps*c.shock_fraction*(1-sufficiency)
        cost=o.usd/c.nav_usd*10000+c.latency_bps_per_second*o.seconds
        return float(cost),float(loss)

class Policy:
    def __init__(self,weights=None):
        self.weights=np.zeros((len(ACTIONS),len(FEATURES))) if weights is None else np.asarray(weights,dtype=float).copy()
        if self.weights.shape!=(len(ACTIONS),len(FEATURES)) or not np.isfinite(self.weights).all():raise ValueError("invalid policy weights")

    def distribution(self,o,allowed):
        if not allowed or len(set(allowed))!=len(allowed) or not set(allowed)<=set(ACTIONS):raise ValueError("invalid action mask")
        x=features(o);ids=np.array([ACTIONS.index(a) for a in allowed],dtype=int)
        logits=self.weights[ids]@x;v=np.exp(logits-logits.max());p=v/v.sum()
        return x,ids,p

def episode(env,policy,scenario_rng,action_rng,gradient=False):
    o=env.initial;g=np.zeros_like(policy.weights)
    while True:
        allowed=env.actions(o);x,ids,p=policy.distribution(o,allowed)
        j=int(action_rng.choice(len(ids),p=p));a=ACTIONS[ids[j]]
        if gradient:
            g[ids]-=p[:,None]*x;g[ids[j]]+=x
        if a=="stop":break
        ns=env.outcomes(o,a);o=ns[int(scenario_rng.integers(len(ns)))][1]
    cost,loss=env.terminal(o)
    return cost,loss,g

def evaluate(env,policy):
    """Exact finite donor-model population evaluation, not native efficacy."""
    if env.spec.loss_model!="legacy":
        from .tail_benchmark import distribution
        return distribution(env,policy)
    mass=defaultdict(float);actions=defaultdict(float);mc=ml=workers=0.
    def visit(o,w):
        nonlocal mc,ml,workers
        allowed=env.actions(o);_,ids,probs=policy.distribution(o,allowed)
        for i,p in zip(ids,probs):
            a=ACTIONS[i];z=w*float(p);actions[a]+=z
            if a=="stop":
                c,l=env.terminal(o);mass[l]+=z;mc+=z*c;ml+=z*l;workers+=z*o.steps
            else:
                for q,n in env.outcomes(o,a):visit(n,z*q)
    visit(env.initial,1.)
    var,es=weighted_tail(mass,env.spec.alpha)
    return dict(mean_cost_bps=mc,mean_proxy_loss_bps=ml,proxy_var_bps=var,proxy_es_bps=es,
                objective_bps=mc+ml+env.spec.lam*es,mean_workers=workers,expected_actions=dict(actions))

def train(env,*,updates=60,batch_size=128,seed=42):
    if type(updates) is not int or not 1<=updates<=150 or type(batch_size) is not int or not 8<=batch_size<=512 or type(seed) is not int or seed<0:
        raise ValueError("invalid training settings")
    if env.spec.loss_model=="severity_mixture":
        from .tail_benchmark import train_mixture
        return train_mixture(env,updates=updates,batch_size=batch_size,seed=seed)
    p=Policy();before=evaluate(env,p);hist=[]
    qr,qa,gr,ga=[np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(4)]
    c=env.spec;eta=0.
    for step in range(updates):
        if c.lam:
            losses=[episode(env,p,qr,qa)[1] for _ in range(batch_size)]
            eta=float(np.quantile(losses,c.alpha,method="inverted_cdf"))
        records=[episode(env,p,gr,ga,True) for _ in range(batch_size)]
        values=np.array([cost+loss+c.lam*max(0.,loss-eta)/(1-c.alpha) for cost,loss,_ in records])
        baseline=(values.sum()-values)/(batch_size-1)
        # Fixed monetary scale; global eta from independent calibration batch.
        g=sum(r[2]*(v-b)/160. for r,v,b in zip(records,values,baseline))/batch_size
        p.weights-=.15*g
        excess=[max(0.,loss-eta) for _,loss,_ in records]
        hist.append(dict(update=step+1,eta_bps=eta,mean_transformed_cost_bps=float(values.mean()),
                         mean_positive_excess_bps=float(np.mean(excess)),zero_tail_excess=not any(excess)))
    return p,dict(kind=VERSION,feature_names=list(FEATURES),actions=list(ACTIONS),spec=asdict(c),weights=p.weights.tolist(),
                  updates=updates,batch_size=batch_size,seed=seed,initial_metrics=before,trained_metrics=evaluate(env,p),
                  training=hist,note="Sampled REINFORCE on donor operational increments; proxy ES, not financial ES. Training and exact evaluation share one hypothetical finite model.")

def fixture_kernel(size,sources):
    ds=[]
    for i in range(15):
        e=f"fixture-{i}";o=Ops(size,sources)
        for role in ACTIONS[:2]:
            d=Delta(2,1,sources,0,.01,10.+i)
            ds.append(Donor(e,e,e+role,o,role,d))
            first=d.apply(o,role)
            for next_role in ACTIONS[:2]:
                ds.append(Donor(e,e,e+role+next_role,first,next_role,Delta(1,1,0,0,.01,10.+i)))
    return Kernel(ds,k=12)

def environment_for(event,spec,*,transitions=None,fixture=False):
    size=sum(len(s.text) for s in event.sources);sources=len(event.sources)
    if fixture:
        if transitions is not None:raise ValueError("fixture cannot use empirical transitions")
        k=fixture_kernel(size,sources);provenance=dict(source="invented fixture increments")
    else:
        if not transitions:raise ValueError("native learned policy requires observable transition archive")
        m,ds,contexts=load(transitions)
        # Target event excluded from donor fitting; observable context size
        # and source inventory may be used to condition the training model.
        k=fit_excluding(ds,"event",event.event_id,12)
        provenance=dict(source="empirical operational donor increments",transitions_sha256=m["transitions_sha256"],
                        excluded_event=event.event_id,donor_count=sum(d.event!=event.event_id for d in ds))
    env=Environment(k,spec,size,sources)
    if env.actions(env.initial)==("stop",):raise ValueError("no supported initial analyst action in donor model")
    return env,provenance

def prepare(event,spec,*,transitions=None,fixture=False,updates=60,batch_size=128,seed=42,method="sampled"):
    env,provenance=environment_for(event,spec,transitions=transitions,fixture=fixture)
    from .convergence import optimise
    policy,artifact=optimise(env,method,updates=updates,batch_size=batch_size,seed=seed)
    artifact.update(provenance=provenance,event_sha256=fingerprint(event.to_dict()))
    return env,policy,artifact
