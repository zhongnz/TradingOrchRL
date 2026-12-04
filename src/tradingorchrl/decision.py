"""Finite joint observation/outcome model for Phase 2F.

Hypothetical development benchmark, not estimated financial probabilities.
Joint atoms preserve correlated evidence and conditional complementarity.
One global CVaR threshold per policy, fixed throughout each episode.
"""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math
from .sequential import CHANNELS, TERMINAL, Terms, finite, pnl_bps
from .exact import weighted_tail

MISSING="__not_acquired__"
UNAVAILABLE="unavailable"

@dataclass(frozen=True)
class Atom:
    weight:float
    asset_return:float
    signals:tuple

@dataclass(frozen=True)
class State:
    signals:tuple=(MISSING,)*len(CHANNELS)

class JointModel:
    def __init__(self, specification, terms, exposure_bps):
        if specification.get("kind")!="hypothetical_joint_observation_model":
            raise ValueError("explicit hypothetical observation model required")
        self.terms=terms
        self.exposure=finite(exposure_bps,"exposure",0,10000)
        channels=specification["channels"]
        if not isinstance(channels,list) or len(set(channels))!=len(channels) or not set(channels)<=set(CHANNELS):
            raise ValueError("invalid channel list")
        self.channels=tuple(c for c in CHANNELS if c in channels)
        atoms=[]
        for row in specification["atoms"]:
            w=finite(row["weight"],"weight",0,1)
            r=finite(row["asset_return"],"asset return",-1)
            if set(row["signals"])!=set(channels):
                raise ValueError("every atom must specify every enabled channel")
            if any(not isinstance(s,str) or not s.strip() or s==MISSING for s in row["signals"].values()):
                raise ValueError("invalid categorical observation")
            if w:
                atoms.append(Atom(w,r,tuple(row["signals"].get(c,UNAVAILABLE) for c in CHANNELS)))
        if not atoms or not math.isclose(math.fsum(a.weight for a in atoms),1.,rel_tol=0,abs_tol=1e-12):
            raise ValueError("positive atom weights must sum to one")
        self.atoms=tuple(atoms)
        self.posterior=lru_cache(None)(self._posterior)
        self.outcomes=lru_cache(None)(self._outcomes)
        self.elapsed=lru_cache(None)(self._elapsed)
        self.cost=lru_cache(None)(self._cost)
    def _posterior(self,state):
        matched=[a for a in self.atoms if all(x==MISSING or x==y for x,y in zip(state.signals,a.signals))]
        total=math.fsum(a.weight for a in matched)
        if total<=0:
            raise ValueError("observation outside model support")
        return tuple((a,a.weight/total) for a in matched)
    def _elapsed(self,s):
        return sum(self.terms.channel_terms[c]["duration"] for c,v in zip(CHANNELS,s.signals) if v!=MISSING)
    def _cost(self,s):
        return math.fsum(self.terms.channel_terms[c]["cost_bps"] for c,v in zip(CHANNELS,s.signals) if v!=MISSING)
    def actions(self,s):
        return TERMINAL+tuple(c for c,v in zip(CHANNELS,s.signals)
            if c in self.channels and v==MISSING
            and self.elapsed(s)+self.terms.channel_terms[c]["duration"]<=self.terms.horizon_steps
            and self.cost(s)+self.terms.channel_terms[c]["cost_bps"]<=self.terms.budget_bps+1e-12)
    def advance(self,s,c,signal):
        if c not in self.actions(s) or c in TERMINAL:
            raise ValueError("unauthorised acquisition")
        if not isinstance(signal,str) or not signal or signal==MISSING:
            raise ValueError("invalid observed category")
        values=list(s.signals);values[CHANNELS.index(c)]=signal
        return State(tuple(values))
    def _outcomes(self,s,c):
        idx=CHANNELS.index(c)
        probs=defaultdict(float)
        for a,p in self.posterior(s):
            probs[a.signals[idx]]+=p
        return tuple((p,self.advance(s,c,v)) for v,p in sorted(probs.items()))
    def distribution(self,s):
        weights=defaultdict(float)
        for a,p in self.posterior(s):
            weights[a.asset_return]+=p
        return tuple(sorted(weights.items()))
    def terminal(self,s,d,r):
        pnl=pnl_bps(self.exposure,r,d,self.elapsed(s),self.terms)
        ref=max(pnl_bps(self.exposure,r,k,0,self.terms) for k in TERMINAL)
        return dict(pnl=pnl,regret=max(0.,ref-pnl),downside=max(0.,-pnl))
    def loss_support(self):
        seen=set();losses=set()
        def visit(s):
            if s in seen:
                return
            seen.add(s)
            for a,p in self.posterior(s):
                for d in TERMINAL:
                    losses.add(self.terminal(s,d,a.asset_return)["downside"])
            for c in self.actions(s):
                if c not in TERMINAL:
                    for _,n in self.outcomes(s,c):
                        visit(n)
        visit(State())
        return sorted(losses)

class Planner:
    """Terminal rule shared by all adaptive/fixed acquisition policies."""
    def __init__(self,model,eta,alpha,lam,mode="exact"):
        self.model=model
        self.eta=finite(eta,"eta",0)
        self.alpha=finite(alpha,"alpha",1e-12,1-1e-12)
        self.lam=finite(lam,"lambda",0)
        if mode not in ("exact","myopic","stop","fixed"):
            raise ValueError("unknown planning mode")
        self.mode=mode
        self.stop=lru_cache(None)(self._stop)
        self.value=lru_cache(None)(self._value)
        self.fixed_value=lru_cache(None)(self._fixed_value)
    def terminal_cost(self,s,d):
        return math.fsum(p*(t["regret"]+self.lam/(1-self.alpha)*max(0.,t["downside"]-self.eta))
            for r,p in self.model.distribution(s) for t in (self.model.terminal(s,d,r),))
    def _stop(self,s):
        # Explicit tie-break: hold before hedge; stop before acquisition.
        return min((self.terminal_cost(s,d),i,d) for i,d in enumerate(TERMINAL))[::2]
    def _fixed_value(self,s):
        a=next((c for c in self.model.actions(s) if c not in TERMINAL),None)
        if a is None:
            return self.stop(s)
        cost=self.model.terms.channel_terms[a]['cost_bps']+math.fsum(p*self.fixed_value(n)[0] for p,n in self.model.outcomes(s,a))
        return cost,a
    @property
    def action_value_kind(self):
        return {'exact':'optimal_continuation','myopic':'one_step_then_stop','fixed':'forced_order_continuation','stop':'terminal_only'}[self.mode]
    def action_values(self,s):
        values={d:self.terminal_cost(s,d) for d in TERMINAL}
        if self.mode=="stop":
            return values
        for c in self.model.actions(s):
            if c in TERMINAL:
                continue
            after=self.value if self.mode=="exact" else self.fixed_value if self.mode=="fixed" else self.stop
            values[c]=self.model.terms.channel_terms[c]["cost_bps"]+math.fsum(
                p*after(n)[0] for p,n in self.model.outcomes(s,c))
        return values
    def _value(self,s):
        values=self.action_values(s)
        d=min(values,key=lambda a:(values[a],self.model.actions(s).index(a)))
        return values[d],d
    def __call__(self,s):
        if self.mode=="fixed":
            return next((c for c in self.model.actions(s) if c not in TERMINAL),self.stop(s)[1])
        return self.value(s)[1]

def evaluate(model,policy,alpha=.95,lam=.5,eta=0.):
    """Enumerate joint atoms; one action per observable state, not latent atom."""
    finite(alpha,"alpha",1e-12,1-1e-12)
    finite(lam,"lambda",0)
    finite(eta,"eta",0)
    cache={};atoms=defaultdict(float);counts=defaultdict(float)
    rows=[]
    for a in model.atoms:
        s=State();trace=[]
        while True:
            if s not in cache:
                cache[s]=policy(s)
            d=cache[s]
            if d not in model.actions(s):
                raise ValueError("policy proposed unauthorised action")
            counts[d]+=a.weight;trace.append(d)
            if d in TERMINAL:
                break
            s=model.advance(s,d,a.signals[CHANNELS.index(d)])
        t=model.terminal(s,d,a.asset_return)
        rows.append(dict(**t,weight=a.weight,cost=model.cost(s),elapsed=model.elapsed(s),
                         decision=d,trace=trace))
        atoms[t["downside"]]+=a.weight
    var,es=weighted_tail(atoms,alpha)
    mean=lambda k:math.fsum(r[k]*r["weight"] for r in rows)
    ru=lam*eta+math.fsum(r["weight"]*(r["regret"]+r["cost"]+
        lam/(1-alpha)*max(0.,r["downside"]-eta)) for r in rows)
    evaluation_ru=lam*var+math.fsum(r["weight"]*(r["regret"]+r["cost"]+
        lam/(1-alpha)*max(0.,r["downside"]-var)) for r in rows)
    return dict(mean_cost_bps=mean("cost"),mean_regret_bps=mean("regret"),mean_pnl_bps=mean("pnl"),
                mean_net_pnl_bps=mean("pnl")-mean("cost"),mean_elapsed=mean("elapsed"),
                mean_downside_bps=mean("downside"),hedge_rate=counts["hedge"],
                expected_acquisitions=math.fsum(counts[c] for c in CHANNELS),
                expected_actions=dict(sorted(counts.items())),var_bps=var,es_bps=es,
                objective_bps=mean("cost")+mean("regret")+lam*es,ru_objective_bps=ru,
                eta_bps=eta,policy_eta_bps=eta,evaluation_eta_bps=var,
                ru_objective_at_policy_eta_bps=ru,ru_objective_at_evaluation_eta_bps=evaluation_ru,
                root_action=cache[State()],
                loss_distribution=[dict(loss_bps=k,probability=v) for k,v in sorted(atoms.items())])

def fit_planner(model,alpha=.95,lam=.5,mode="exact"):
    """Exact global eta search for DP; loss-atom candidate sweep for heuristics.

    For myopic policies the policy can change between candidate thresholds.
    Do not claim the candidate sweep globally optimises the heuristic family.
    """
    support=[0.] if lam==0 else sorted(set([0.,*model.loss_support()]))
    best=None
    for eta in support:
        p=Planner(model,eta,alpha,lam,mode)
        # Exact DP optimises the precommitment RU objective, not conditional ES.
        if mode=="exact":
            score=lam*eta+p.value(State())[0]
            metrics=None
        else:
            metrics=evaluate(model,p,alpha,lam,eta)
            score=metrics["objective_bps"]
        if best is None or score<best[0]:
            best=(score,p,metrics)
    _,p,m=best
    m=m if m is not None else evaluate(model,p,alpha,lam,p.eta)
    if mode=="exact" and not math.isclose(m["objective_bps"],m["ru_objective_bps"],rel_tol=1e-9,abs_tol=1e-8):
        raise ArithmeticError("global CVaR threshold does not match exact evaluation")
    m.update(eta_candidates=len(support),threshold_search="exact_global" if mode=="exact" else "loss_atom_candidates")
    return p,m

def compare(model,alpha=.95,lam=.5):
    rows=[]
    for d in TERMINAL:
        m=evaluate(model,lambda s:d,alpha,lam)
        # For fixed policies VaR is an optimal RU threshold.
        m=evaluate(model,lambda s:d,alpha,lam,m["var_bps"])
        rows.append(dict(policy="immediate_"+d,**m))
    for mode in ("stop","fixed","myopic","exact"):
        p,m=fit_planner(model,alpha,lam,mode)
        rows.append(dict(policy=mode,**m,root_action_values=p.action_values(State()),action_value_kind=p.action_value_kind))
    return rows
