"""Two-stage empirical operational kernel + explicitly hypothetical financial scenarios.

No financial labels, market returns, fitted financial signal reliability, or
real counterfactual report replay. Donor rows preserve joint operational
increments. Planning is exact for the finite conditional resampling model
at a fixed risk threshold, not globally optimised expected shortfall.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import random

from .budget import atomic_json
from .channels import read
from .exact import weighted_tail
from .pilot_run import fingerprint
from .sequential import finite
from .sweep import prepare_output_dir, write_csv

VERSION="hybrid_operational_scenario_v1"
ROLES=("fundamentals","news")
TERMINAL=("hold","hedge")
POLICIES=("immediate","fixed_fund_news","fixed_news_fund","fixed_fund_fund",
          "fixed_news_news","heuristic","myopic_rn","myopic_rs","dp_rn","dp_rs")

def integer(x,name,lo=0):
    if type(x) is not int or x<lo:
        raise ValueError("invalid "+name)
    return x

@dataclass(frozen=True)
class Ops:
    size:int
    sources:int
    steps:int=0
    last:str|None=None
    claims:int=0
    quoted:int=0
    served:int=0
    failures:int=0
    usd:float=0.
    seconds:float=0.

    @classmethod
    def from_record(cls,row):
        o=cls(row["snapshot_characters"],row["source_count"],row["analyst_count"],row["last_role"],
            row["distinct_text_claims"],row["distinct_text_claims_with_matched_quote"],
            row["served_source_count"],row["reports_without_recovered_claims"],
            row["accounted_reported_usd"],row["analyst_seconds"])
        o.validate()
        for k in ("news_count","fundamentals_count"):
            integer(row[k],k)
        if row["news_count"]+row["fundamentals_count"]!=o.steps:
            raise ValueError("role count mismatch")
        if o.last and row[o.last+"_count"]<1:
            raise ValueError("last role count mismatch")
        q=row["matched_quote_fraction"]
        if (q is None)!=(o.claims==0) or (q is not None and not math.isclose(finite(q,"quote fraction",0,1),o.quoted/o.claims)):
            raise ValueError("quote fraction mismatch")
        return o

    def validate(self):
        integer(self.size,"snapshot size",1);integer(self.sources,"source count",1)
        for k in ("steps","claims","quoted","served","failures"):
            integer(getattr(self,k),k)
        if self.steps>2 or self.quoted>self.claims or self.served>self.sources or self.failures>self.steps:
            raise ValueError("inconsistent operational state")
        finite(self.usd,"reported USD",0);finite(self.seconds,"seconds",0)
        if self.steps==0 and (self.last is not None or any((self.claims,self.quoted,self.served,self.failures,self.usd,self.seconds))):
            raise ValueError("nonempty initial state")
        if self.steps and self.last not in ROLES:
            raise ValueError("invalid previous role")
        return self

@dataclass(frozen=True)
class Delta:
    claims:int
    quoted:int
    served:int
    failure:int
    usd:float
    seconds:float

    def validate(self):
        for k in ("claims","quoted","served","failure"):
            integer(getattr(self,k),k)
        if self.failure not in (0,1) or (self.failure and (self.claims or self.quoted)):
            raise ValueError("inconsistent reporting failure")
        finite(self.usd,"observed cost",0);finite(self.seconds,"observed latency",0)
        return self

    def apply(self,o,role):
        return Ops(o.size,o.sources,o.steps+1,role,o.claims+self.claims,o.quoted+self.quoted,
            o.served+self.served,o.failures+self.failure,o.usd+self.usd,o.seconds+self.seconds).validate()

@dataclass(frozen=True)
class Donor:
    event:str
    issuer:str
    run:str
    before:Ops
    role:str
    delta:Delta

def load(root):
    root=Path(root);m=read(root/"manifest.json");rows=read(root/"transitions.json")
    if m["kind"]!="observable_branch_transitions_v1" or fingerprint(rows)!=m["transitions_sha256"]:
        raise ValueError("transition manifest mismatch")
    if not isinstance(rows,list) or len(rows)!=m["transitions"]:
        raise ValueError("transition count mismatch")
    paths=defaultdict(list);contexts={};seen=set();donors=[]
    for r in rows:
        g=r["group"];o=Ops.from_record(r["state"]);n=Ops.from_record(r["next_state"])
        step=integer(g["step"],"step")
        role=r["action"];branch=g["branch"]
        if (not isinstance(branch,list) or not 1<=len(branch)<=2 or any(a not in ROLES for a in branch)
                or step>=len(branch) or role!=branch[step] or o.steps!=step or n.last!=role
                or r["recorded_path_end"]!=(step==len(branch)-1)):
            raise ValueError("invalid recorded branch")
        d=Delta(n.claims-o.claims,n.quoted-o.quoted,n.served-o.served,n.failures-o.failures,
            finite(r["observed_resource_cost_usd"],"worker cost",0),finite(r["observed_latency_seconds"],"worker time",0)).validate()
        check=d.apply(o,role)
        if replace(check,usd=n.usd,seconds=n.seconds)!=n or not math.isclose(check.usd,n.usd,abs_tol=1e-12) or not math.isclose(check.seconds,n.seconds,abs_tol=1e-9):
            raise ValueError("inconsistent transition")
        if g["run"] in seen:
            raise ValueError("duplicate recorded invocation")
        seen.add(g["run"])
        for k in ("news_count","fundamentals_count"):
            if r["next_state"][k]-r["state"][k]!=(k==role+"_count"):
                raise ValueError("role increment mismatch")
        event=g["event_id"];issuer=g["ticker"]
        context=(issuer,o.size,o.sources)
        if event in contexts and contexts[event]!=context:
            raise ValueError("event context changed")
        contexts[event]=context
        paths[g["trial_id"]].append(r)
        donors.append(Donor(event,issuer,g["run"],o,role,d))
    for path in paths.values():
        path.sort(key=lambda r:r["group"]["step"])
        g=path[0]["group"]
        if len(path)!=len(g["branch"]):
            raise ValueError("incomplete trajectory")
        for i,r in enumerate(path):
            if any(r["group"][k]!=g[k] for k in ("event_id","ticker","trial_id","repetition","branch")) or r["group"]["step"]!=i:
                raise ValueError("trajectory identity mismatch")
            if i and r["state"]!=path[i-1]["next_state"]:
                raise ValueError("trajectory discontinuity")
    if len(paths)!=m["trajectories"] or len(contexts)!=m["events"]:
        raise ValueError("manifest trajectory/event counts mismatch")
    return m,tuple(donors),contexts

class Kernel:
    """Nearest-neighbour joint empirical increments, no synthetic claim arithmetic repairs.

    Exact match on stage, last/next role, source inventory size and already
    served count. Failure indicator is a distance feature, not a causal label.
    Fixed distance scaling and deterministic tie-break. No identifier features;
    event identity is used solely to cap donor concentration and group holdouts.
    """
    def __init__(self,donors,k=12,per_event=3,min_events=3,seed=42):
        self.k=integer(k,"neighbours",1);self.per_event=integer(per_event,"per event cap",1)
        self.min_events=integer(min_events,"minimum donor events",1)
        if self.min_events>self.k:
            raise ValueError("minimum events exceeds neighbour count")
        self.groups=defaultdict(list)
        for d in donors:
            self.groups[(d.before.steps,d.before.last,d.role,d.before.sources,d.before.served)].append(d)
        self.tie={d.run:fingerprint([seed,d.run]) for d in donors}
        self.neighbours=lru_cache(None)(self._neighbours)

    @staticmethod
    def distance(a,b):
        size=abs(math.log(a.size/b.size))/.5
        if a.steps==0:
            return size
        return (size+abs(math.log1p(a.claims)-math.log1p(b.claims))+
            abs(math.log1p(a.quoted)-math.log1p(b.quoted))+
            2*abs(a.failures-b.failures)+abs(a.usd-b.usd)/.005+
            abs(a.seconds-b.seconds)/15)

    def _neighbours(self,o,role):
        if o.steps>=2 or role not in ROLES:
            return ()
        ranked=[]
        for d in self.groups.get((o.steps,o.last,role,o.sources,o.served),()):
            try:
                d.delta.apply(o,role)
            except ValueError:
                continue  # Do not clip or construct impossible quote/claim counts.
            ranked.append((self.distance(o,d.before),self.tie[d.run],d))
        ranked.sort(key=lambda x:(x[0],x[1]))
        selected=[];counts=Counter()
        for dist,_,d in ranked:
            if counts[d.event]>=self.per_event:
                continue
            selected.append((dist,d));counts[d.event]+=1
            if len(selected)==self.k:
                break
        if len(counts)<self.min_events or len(selected)<self.k:
            return ()
        return tuple(selected)

    def baseline(self,o,role):
        valid=[]
        for d in self.groups.get((o.steps,o.last,role,o.sources,o.served),()):
            try:
                d.delta.apply(o,role)
            except ValueError:
                continue
            valid.append(d.delta)
        return tuple(valid)

@dataclass(frozen=True)
class Scenario:
    nav_usd:float=100_000_000.
    exposure_bps:float=500.
    prior:float=.25
    adverse_return:float=-.20
    benign_return:float=.03
    fund_accuracy:float=.80
    news_accuracy:float=.65
    repeat_accuracy:float=.50
    hedge_fraction:float=.50
    fee_bps:float=12.
    half_life_seconds:float=120.
    budget_usd:float=.10
    deadline_seconds:float=180.
    alpha:float=.95
    lam:float=.5
    eta_bps:float=50.

    def validate(self):
        for k in ("nav_usd","half_life_seconds"):
            finite(getattr(self,k),k,1e-9)
        finite(self.exposure_bps,"exposure",0,10000)
        finite(self.prior,"prior",1e-6,1-1e-6)
        finite(self.adverse_return,"adverse return",-1,0)
        finite(self.benign_return,"benign return",0)
        for k in ("fund_accuracy","news_accuracy","repeat_accuracy"):
            finite(getattr(self,k),k,.5,1-1e-6)
        finite(self.hedge_fraction,"hedge fraction",0,1)
        for k in ("fee_bps","budget_usd","deadline_seconds","lam","eta_bps"):
            finite(getattr(self,k),k,0)
        finite(self.alpha,"alpha",1e-6,1-1e-6)
        return self

    def pnl(self,decision,adverse,seconds):
        if decision not in TERMINAL:
            raise ValueError("invalid terminal decision")
        r=self.adverse_return if adverse else self.benign_return
        h=self.hedge_fraction if decision=="hedge" else 0.
        return self.exposure_bps*r*(1-h*.5**(seconds/self.half_life_seconds))-self.exposure_bps*h*self.fee_bps/10000

@dataclass(frozen=True)
class State:
    ops:Ops
    belief:float

class Model:
    """Finite two-step POMDP reduced to a hypothetical Bayesian belief.

    Mechanical outcomes are sampled jointly and independently of the latent
    financial scenario conditional on observable state/action. A recovered
    report supplies an invented binary signal; a failed report supplies none.
    This is a modelling assumption, NOT an inference from claim counts.
    """
    def __init__(self,kernel,scenario):
        self.kernel=kernel;self.scenario=scenario.validate()
        self.actions=lru_cache(None)(self._actions)
        self.outcomes=lru_cache(None)(self._outcomes)

    def initial(self,size,sources):
        return State(Ops(size,sources).validate(),self.scenario.prior)

    def _actions(self,s):
        o=s.ops;c=self.scenario;allowed=list(TERMINAL)
        for role in ROLES:
            ns=self.kernel.neighbours(o,role)
            # Conservative finite-support guard; not a live API reservation.
            if ns and all(o.usd+d.delta.usd<=c.budget_usd+1e-12 and
                          o.seconds+d.delta.seconds<=c.deadline_seconds+1e-9 for _,d in ns):
                allowed.append(role)
        return tuple(allowed)

    def accuracy(self,o,role):
        if o.last==role:
            return self.scenario.repeat_accuracy
        return self.scenario.fund_accuracy if role=="fundamentals" else self.scenario.news_accuracy

    def _outcomes(self,s,role):
        if role not in self.actions(s) or role in TERMINAL:
            raise ValueError("unauthorised acquisition")
        ns=self.kernel.neighbours(s.ops,role);p=s.belief;a=self.accuracy(s.ops,role)
        mass=defaultdict(float)
        for _,d in ns:
            o=d.delta.apply(s.ops,role)
            if d.delta.failure:
                mass[State(o,p)]+=1/len(ns)
            else:
                q=p*a+(1-p)*(1-a)
                mass[State(o,p*a/q)]+=q/len(ns)
                mass[State(o,p*(1-a)/(1-q))]+=(1-q)/len(ns)
        if not math.isclose(math.fsum(mass.values()),1.,abs_tol=1e-12):
            raise ArithmeticError("transition mass mismatch")
        return tuple((w,x) for x,w in mass.items())

    def terminal(self,s,decision,adverse):
        c=self.scenario;pnl=c.pnl(decision,adverse,s.ops.seconds)
        ref=max(c.pnl(d,adverse,0.) for d in TERMINAL)
        return pnl,max(0.,ref-pnl),max(0.,-pnl)

    def incremental_cost(self,before,after):
        return (after.ops.usd-before.ops.usd)/self.scenario.nav_usd*10000

class Planner:
    def __init__(self,model,policy):
        if policy not in POLICIES:
            raise ValueError("unknown policy")
        self.model=model;self.policy=policy
        self.lam=0. if policy.endswith("_rn") else model.scenario.lam
        self.stop=lru_cache(None)(self._stop)
        self.optimal=lru_cache(None)(self._optimal)

    def _stop(self,s):
        c=self.model.scenario
        vals={}
        for decision in TERMINAL:
            vals[decision]=math.fsum(w*(regret+self.lam/(1-c.alpha)*max(0.,loss-c.eta_bps))
                for adverse,w in ((True,s.belief),(False,1-s.belief))
                for _,regret,loss in (self.model.terminal(s,decision,adverse),))
        d=min(vals,key=vals.get)
        return vals[d],d

    def action_values(self,s,recursive):
        vals={self.stop(s)[1]:self.stop(s)[0]}
        for role in self.model.actions(s):
            if role in TERMINAL:
                continue
            vals[role]=math.fsum(w*(self.model.incremental_cost(s,n)+
                (self.optimal(n)[0] if recursive else self.stop(n)[0]))
                for w,n in self.model.outcomes(s,role))
        return vals

    def _optimal(self,s):
        vals=self.action_values(s,True)
        d=min(vals,key=vals.get)
        return vals[d],d

    def __call__(self,s):
        stop=self.stop(s)[1];available=self.model.actions(s)
        if self.policy=="immediate":
            return stop
        if self.policy.startswith("fixed_"):
            seq=self.policy.removeprefix("fixed_").replace("fund","fundamentals").split("_")
            return seq[s.ops.steps] if s.ops.steps<len(seq) and seq[s.ops.steps] in available else stop
        if self.policy=="heuristic":
            if not s.ops.steps:
                return next((r for r in ROLES if r in available),stop)
            weak=(not s.ops.claims or s.ops.quoted/s.ops.claims<.5 or s.ops.failures>0)
            stress=self.model.scenario.exposure_bps*abs(self.model.scenario.adverse_return)
            role="news" if s.ops.last=="fundamentals" else "fundamentals"
            return role if role in available and (weak or stress>=100) else stop
        vals=self.action_values(s,self.policy.startswith("dp_"))
        return min(vals,key=vals.get)

def evaluate(model,initial,policy):
    """Exact enumeration of the finite model; no hidden scenario passed to policy."""
    c=model.scenario;leaves=[];actions=defaultdict(float)
    def visit(s,weight):
        d=policy(s)
        if d not in model.actions(s):
            raise ValueError("policy proposed forbidden action")
        actions[d]+=weight
        if d in TERMINAL:
            for z,p in ((True,s.belief),(False,1-s.belief)):
                pnl,regret,loss=model.terminal(s,d,z)
                leaves.append(dict(weight=weight*p,pnl=pnl,regret=regret,loss=loss,
                    cost=s.ops.usd/c.nav_usd*10000,usd=s.ops.usd,seconds=s.ops.seconds,
                    workers=s.ops.steps,claims=s.ops.claims,quoted=s.ops.quoted))
        else:
            for p,n in model.outcomes(s,d):
                visit(n,weight*p)
    visit(initial,1.)
    if not math.isclose(math.fsum(r["weight"] for r in leaves),1.,abs_tol=1e-10):
        raise ArithmeticError("evaluation probability mismatch")
    return leaves,dict(actions)

def summarise(leaves,c):
    mean=lambda k:math.fsum(x["weight"]*x[k] for x in leaves)
    losses=defaultdict(float)
    for x in leaves:
        losses[x["loss"]]+=x["weight"]
    var,es=weighted_tail(losses,c.alpha)
    cost=mean("cost");regret=mean("regret")
    ru=c.lam*c.eta_bps+cost+regret+c.lam/(1-c.alpha)*math.fsum(x["weight"]*max(0.,x["loss"]-c.eta_bps) for x in leaves)
    return dict(mean_cost_bps=cost,mean_regret_bps=regret,mean_pnl_bps=mean("pnl"),
        var_bps=var,es_bps=es,objective_bps=cost+regret+c.lam*es,
        fixed_eta_ru_objective_bps=ru,mean_api_usd=mean("usd"),mean_seconds=mean("seconds"),
        mean_workers=mean("workers"),mean_text_claims=mean("claims"),mean_quoted_text_claims=mean("quoted"))

def fit_excluding(donors,group,value,k):
    return Kernel(tuple(d for d in donors if getattr(d,group)!=value),k=k)

def validate_kernel(donors,group="event",k=12):
    """Grouped held-out one-step prediction, not policy or financial validation."""
    if group not in ("event","issuer"):
        raise ValueError("invalid holdout group")
    rows=[]
    for value in sorted({getattr(d,group) for d in donors}):
        kernel=fit_excluding(donors,group,value,k)
        for d in donors:
            if getattr(d,group)!=value:
                continue
            nn=kernel.neighbours(d.before,d.role);base=kernel.baseline(d.before,d.role)
            row=dict(run=d.run,event=d.event,issuer=d.issuer,step=d.before.steps,role=d.role,
                supported=bool(nn),donor_events=len({x.event for _,x in nn}),
                farthest_distance=max((v for v,_ in nn),default=None))
            for field in ("claims","quoted","failure","usd","seconds"):
                row["actual_"+field]=getattr(d.delta,field)
                row["kernel_"+field]=math.fsum(getattr(x.delta,field) for _,x in nn)/len(nn) if nn else None
                row["baseline_"+field]=math.fsum(getattr(x,field) for x in base)/len(base) if base else None
            rows.append(row)
    summary=[]
    for stage in (0,1):
        all_stage=[r for r in rows if r["step"]==stage]
        subset=[r for r in all_stage if r["supported"]]
        for field in ("claims","quoted","failure","usd","seconds"):
            if not subset:
                continue
            entry=dict(stage=stage,outcome=field,n=len(subset),total=len(all_stage),
                metric="brier" if field=="failure" else "mae")
            for name in ("kernel","baseline"):
                errors=[r[name+"_"+field]-r["actual_"+field] for r in subset]
                entry[name]=math.fsum(e*e if field=="failure" else abs(e) for e in errors)/len(errors)
            summary.append(entry)
    return rows,summary

def compare(donors,contexts,scenario,group="event",k=12):
    """Simulated policy comparisons on held-out context sizes, not observed paths."""
    if group not in ("event","issuer"):
        raise ValueError("invalid holdout group")
    scenario.validate();per_context=[];pooled=defaultdict(list)
    for event,(issuer,size,sources) in sorted(contexts.items()):
        kernel=fit_excluding(donors,group,event if group=="event" else issuer,k)
        model=Model(kernel,scenario);initial=model.initial(size,sources)
        for name in POLICIES:
            planner=Planner(model,name);leaves,actions=evaluate(model,initial,planner)
            metrics=summarise(leaves,scenario)
            per_context.append(dict(event_id=event,ticker=issuer,policy=name,initial_action=planner(initial),
                root_available_actions=list(model.actions(initial)),**metrics,expected_action_counts=actions))
            pooled[name].extend(dict(x,weight=x["weight"]/len(contexts)) for x in leaves)
    # Pool the loss distribution first: average conditional ES is not pooled ES.
    aggregate=[dict(policy=name,**summarise(pooled[name],scenario)) for name in POLICIES]
    return per_context,aggregate

def cli():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    for name in ("validate","compare"):
        a=sub.add_parser(name)
        a.add_argument("--transitions",required=True);a.add_argument("--output-dir",required=True)
        a.add_argument("--group",choices=("event","issuer"),default="event")
        a.add_argument("--neighbours",type=int,default=12)
        if name=="compare":
            a.add_argument("--scenario",required=True)
    x=p.parse_args();m,donors,contexts=load(x.transitions)
    if x.cmd=="validate":
        rows,summary=validate_kernel(donors,x.group,x.neighbours)
        dest=prepare_output_dir(x.output_dir);write_csv(dest/"predictions.csv",rows)
        result=dict(kind=VERSION,group=x.group,neighbours=x.neighbours,transitions_sha256=m["transitions_sha256"],
            observations=len(rows),supported=sum(r["supported"] for r in rows),summary=summary,
            note="Grouped one-step operational predictions; no financial outcomes or policy validation.")
    else:
        spec=read(x.scenario)
        if spec.pop("kind",None)!="hypothetical_hybrid_scenario_v1":
            raise ValueError("explicit hypothetical scenario required")
        # No implicit missing economic parameters in CLI runs.
        if set(spec)!=set(Scenario.__dataclass_fields__):
            raise ValueError("all scenario assumptions required")
        c=Scenario(**spec).validate()
        rows,summary=compare(donors,contexts,c,x.group,x.neighbours)
        dest=prepare_output_dir(x.output_dir);atomic_json(dest/"context_metrics.json",rows)
        result=dict(kind=VERSION,group=x.group,neighbours=x.neighbours,transitions_sha256=m["transitions_sha256"],
            scenario=asdict(c),contexts=len(contexts),summary=summary,
            note="Finite hypothetical scenario evaluation with empirical donor increments; not observed financial outcomes, fitted signal reliability, held-out economic validation or trained RL. Fixed eta planning, separately evaluated pooled ES. No live API calls.")
    atomic_json(dest/"summary.json",result);print(json.dumps(result,indent=2))
