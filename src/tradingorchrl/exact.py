"""Exact population evaluation for the finite simulator, not real markets.

Enumerate exogenous latent events and observation branches, marginalising
both worker randomness and state-conditional policy randomness. No RNG
is consumed and no latent information is passed to a policy.
"""
from collections import defaultdict
import math
from .core import Action, State, CONTEXTS, COST, available, next_state, done_after, terminal
from .policies import LinearPolicy

def weighted_tail(atoms, alpha=.95):
    """Return (lower VaR quantile, ES), splitting probability mass at ties."""
    if not 0 < alpha < 1 or not atoms:
        raise ValueError("invalid tail distribution or alpha")
    for loss,p in atoms.items():
        if not math.isfinite(loss) or not math.isfinite(p) or p < 0:
            raise ValueError("invalid loss atom")
    total = math.fsum(atoms.values())
    if not math.isclose(total,1.,abs_tol=1e-10):
        raise ValueError(f"probability mass is {total}, not one")
    mass=(1-alpha)*total
    left=mass
    terms=[]
    for loss,p in sorted(atoms.items(),reverse=True):
        take=min(left,p)
        terms.append(loss*take)
        left-=take
        if left<=0:
            break
    # The lower quantile is discontinuous at CDF boundaries. Do not
    # apply a tolerance to this inequality: it can select a lower atom.
    # Sum prefixes accurately and compare against the represented total mass.
    prefix=[]
    quantile=None
    for loss,p in sorted(atoms.items()):
        if p==0:
            continue
        prefix.append(p)
        if math.fsum(prefix) >= alpha*total:
            quantile=loss
            break
    if quantile is None:
        raise ArithmeticError("could not locate loss quantile")
    return float(quantile),float(math.fsum(terms)/mass)

def probabilities(policy,s):
    if isinstance(policy,LinearPolicy):
        _,actions,probs=policy.distribution(s)
        out=tuple((Action(a),float(p)) for a,p in zip(actions,probs))
    else:
        out=((Action(policy(s)),1.),)
    if any(a not in available(s) or not math.isfinite(p) or p<0 for a,p in out):
        raise ValueError("exact evaluator supports authorised memoryless policies only")
    if not math.isclose(math.fsum(p for _,p in out),1.,abs_tol=1e-12):
        raise ValueError("policy probabilities do not sum to one")
    return out

def exact_evaluate(policy,model,synthesis,alpha=.95,lam=0.):
    if not 0<alpha<1 or not math.isfinite(lam) or lam<0:
        raise ValueError("invalid risk parameters")
    atoms=defaultdict(float)
    counts=defaultdict(float)
    terminal_mass=0.
    mean_regret=mean_cost=mean_downside=mean_pnl=mean_elapsed=hedge_rate=0.
    # Cache policy distributions by public state, never by hidden event.
    action_cache={}
    def finish(s,z,w,c):
        nonlocal terminal_mass,mean_cost,mean_regret,mean_downside,mean_pnl,mean_elapsed,hedge_rate
        r=terminal(s,z,synthesis)
        terminal_mass+=w
        mean_cost+=w*c
        mean_regret+=w*r["regret"]
        mean_downside+=w*r["downside"]
        mean_pnl+=w*r["pnl"]
        mean_elapsed+=w*s.elapsed
        hedge_rate+=w*r["hedge"]
        atoms[r["downside"]]+=w
    def visit(s,z,w,c):
        if w==0:
            return
        if s not in action_cache:
            action_cache[s]=probabilities(policy,s)
        for a,p in action_cache[s]:
            wa=w*p
            if wa==0:
                continue
            counts[a.name]+=wa
            if a==Action.STOP:
                finish(s,z,wa,c)
                continue
            q=model.positive(s.context,a,z)
            for signal,ps in ((0,1-q),(1,q)):
                if ps==0:
                    continue
                n=next_state(s,a,signal)
                wn=wa*ps
                if done_after(a,n):
                    finish(n,z,wn,c+COST[a])
                else:
                    visit(n,z,wn,c+COST[a])
    for context in CONTEXTS:
        for z,p in ((0,1-model.prior),(1,model.prior)):
            visit(State(context),z,p/len(CONTEXTS),0.)
    if not math.isclose(terminal_mass,1.,abs_tol=1e-10):
        raise ArithmeticError(f"terminal probability mass {terminal_mass}")
    var,es=weighted_tail(atoms,alpha)
    return dict(probability_mass=terminal_mass,mean_cost_bps=mean_cost,
                mean_regret_bps=mean_regret,mean_downside_bps=mean_downside,
                mean_pnl_bps=mean_pnl,mean_elapsed=mean_elapsed,hedge_rate=hedge_rate,
                expected_actions=dict(sorted(counts.items())),
                var_bps=var,es_bps=es,objective_bps=mean_cost+mean_regret+lam*es,
                loss_distribution=[{"loss_bps":l,"probability":p} for l,p in sorted(atoms.items())])
