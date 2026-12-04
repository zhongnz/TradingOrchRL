"""Frozen channel acquisition + separate hypothetical portfolio evaluation.

A development harness, NOT a fitted MDP, trading system, or historical
strategy backtest. Real snapshots are replayed; economic scenarios are
explicitly supplied assumptions. No LLM or market order calls.
"""
from copy import deepcopy
from dataclasses import dataclass
from collections import Counter
import math
from .evidence import timestamp
from .pilot_run import fingerprint

CHANNELS=("primary","xbrl","market","stress")
TERMINAL=("hold","hedge")

def finite(x,name,lo=None,hi=None):
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x):
        raise ValueError(f"invalid {name}")
    if (lo is not None and x<lo) or (hi is not None and x>hi):
        raise ValueError(f"out of range {name}")
    return float(x)

def validate_snapshot(event,snapshot,channel):
    if snapshot is None:
        return None
    if snapshot.get("event_id")!=event.event_id or snapshot.get("event_sha256")!=fingerprint(event.to_dict()):
        raise ValueError("channel event/hash mismatch")
    if timestamp(snapshot["as_of"])!=timestamp(event.as_of):
        raise ValueError("channel cutoff mismatch")
    cutoff=timestamp(event.as_of)
    if channel=="xbrl":
        if snapshot.get("channel")!="xbrl" or snapshot.get("availability_basis")!="assumed_lag_24h":
            raise ValueError("unsupported XBRL snapshot")
        for row in snapshot["facts"]:
            if row["status"] not in ("available","unavailable","ambiguous"):
                raise ValueError("invalid XBRL fact status")
            if (row["status"]=="available")!=(row["selected"] is not None):
                raise ValueError("inconsistent selected fact")
            candidates=row["candidates"]
            if row["selected"] is not None and row["selected"] not in candidates:
                raise ValueError("selected fact not in candidates")
            for s in candidates:
                accepted,available=timestamp(s["accepted_at"]),timestamp(s["available_at"])
                if available>cutoff or (available-accepted).total_seconds()<86400:
                    raise ValueError("future or insufficiently lagged XBRL observation")
                if any(s[k]!=row["request"][k] for k in ("start","end","unit")):
                    raise ValueError("XBRL period/unit mismatch")
        # Explicit allowlist of public fields; never forward private raw files
        # or evaluator reference values.
        fields=("fact_id","status","selected","candidates","request")
        fact_fields=("concept","unit","start","end","value","accn","filed","accepted_at","available_at","form")
        req_fields=("fact_id","concepts","unit","start","end")
        def project(row):
            return {k:row[k] for k in fact_fields}
        return dict(channel="xbrl",source_url=snapshot["source_url"],
                    facts=[dict(fact_id=r["fact_id"],status=r["status"],
                        request={k:r["request"][k] for k in req_fields},
                        selected=project(r["selected"]) if r["selected"] is not None else None,
                        candidates=[project(s) for s in r["candidates"]]) for r in snapshot["facts"]])
    if channel=="market":
        if snapshot.get("ticker")!=event.ticker or snapshot.get("price_basis")!="unadjusted_close" or snapshot.get("availability_basis")!="user_supplied_assumed":
            raise ValueError("market provenance mismatch")
        bars=[]
        for bar in snapshot["bars"]:
            if bar["ticker"]!=event.ticker or not timestamp(bar["close_at"])<=timestamp(bar["available_at"])<=cutoff:
                raise ValueError("future or wrong-instrument market observation")
            finite(bar["close"],"close",1e-12)
            finite(bar["volume"],"volume",0)
            bars.append({k:bar[k] for k in ("ticker","session","close_at","available_at","close","volume")})
        if not bars:
            return None
        # Recompute from permitted observations instead of trusting summary fields.
        if any(a["session"]>=b["session"] or timestamp(a["close_at"])>=timestamp(b["close_at"]) for a,b in zip(bars,bars[1:])):
            raise ValueError("market observations not strictly ordered")
        from statistics import stdev
        returns=[math.log(b["close"]/a["close"]) for a,b in zip(bars,bars[1:])]
        return dict(channel="market",provider=snapshot["provider"],archive_id=snapshot["archive_id"],
                    bars=bars,metrics=dict(last_close=bars[-1]["close"],
                        last_close_to_close_return=bars[-1]["close"]/bars[-2]["close"]-1 if len(bars)>=2 else None,
                        annualised_log_return_volatility=stdev(returns)*math.sqrt(252) if len(returns)>=2 else None))
    raise ValueError("unknown channel")

@dataclass(frozen=True)
class Terms:
    # User-provided scenario assumptions; never infer economic significance
    # or hedge prices from fact counts or API charges.
    horizon_steps:int
    budget_bps:float
    hedge_fraction:float
    hedge_cost_bps_of_position:float
    delay_half_life_steps:float
    stress_returns:tuple
    channel_terms:dict

    @classmethod
    def from_dict(cls,obj):
        if obj.get("kind")!="hypothetical_scenario_terms":
            raise ValueError("explicit hypothetical scenario kind required")
        t=cls(**{k:obj[k] for k in cls.__dataclass_fields__})
        if type(t.horizon_steps) is not int or t.horizon_steps<1:
            raise ValueError("positive integer horizon required")
        finite(t.budget_bps,"budget",0)
        finite(t.hedge_fraction,"hedge fraction",0,1)
        finite(t.hedge_cost_bps_of_position,"hedge cost",0)
        finite(t.delay_half_life_steps,"half life",1e-12)
        if not t.stress_returns:
            raise ValueError("explicit stress returns required")
        for r in t.stress_returns:
            finite(r,"stress return",-1)
        if set(t.channel_terms)!=set(CHANNELS):
            raise ValueError("all four channel terms required")
        for name,term in t.channel_terms.items():
            if type(term["duration"]) is not int or term["duration"]<1:
                raise ValueError("positive integer duration required")
            finite(term["cost_bps"],name+" cost",0)
        return t

def pnl_bps(exposure_bps,asset_return,decision,elapsed,terms):
    """Symmetric linear hedge: sacrifices upside as well as reduces downside."""
    r=finite(asset_return,"scenario return",-1)
    if decision not in TERMINAL:
        raise ValueError("unknown terminal decision")
    h=terms.hedge_fraction if decision=="hedge" else 0.
    recoverable=.5**(elapsed/terms.delay_half_life_steps)
    pnl=exposure_bps*r*(1-h*recoverable)-exposure_bps*h*terms.hedge_cost_bps_of_position/10000
    return pnl

class Investigation:
    def __init__(self,event,terms,*,xbrl=None,market=None,allow_assumed=False):
        event.validate(allow_assumed)
        self.event,self.terms=event,terms
        self._channels={"primary":dict(channel="primary",sources=[dict(source_id=s.source_id,family=s.family,text=s.text,sha256=s.sha256) for s in event.sources]) if event.sources else None,
                        "xbrl":validate_snapshot(event,xbrl,"xbrl"),
                        "market":validate_snapshot(event,market,"market"),
                        "stress":dict(channel="stress",scenario_kind="hypothetical",
                            scenarios=[dict(asset_return=r,hold_pnl_bps=event.exposure_bps*r) for r in terms.stress_returns])}
        self.elapsed=0
        self.cost=0.
        self.observations={}
        self.trace=[]
        self.decision=None
    def actions(self):
        if self.decision is not None:
            return ()
        return (*[c for c in CHANNELS if self._channels[c] is not None and c not in self.observations
                   and self.elapsed+self.terms.channel_terms[c]["duration"]<=self.terms.horizon_steps
                   and self.cost+self.terms.channel_terms[c]["cost_bps"]<=self.terms.budget_bps+1e-12],*TERMINAL)
    def observe(self):
        # The decision callback gets a copy of this state only. No future
        # returns, reference inventory, raw aggregate or hidden channel values.
        return dict(event_id=self.event.event_id,as_of=self.event.as_of,exposure_bps=self.event.exposure_bps,
                    elapsed=self.elapsed,remaining_steps=self.terms.horizon_steps-self.elapsed,
                    remaining_budget_bps=max(0.,self.terms.budget_bps-self.cost),
                    available_actions=list(self.actions()),observations=deepcopy(self.observations))
    def step(self,action):
        if action not in self.actions():
            raise ValueError("action not authorised; no state mutation")
        if action in TERMINAL:
            self.decision=action
        else:
            term=self.terms.channel_terms[action]
            self.elapsed+=term["duration"]
            self.cost+=term["cost_bps"]
            self.observations[action]=deepcopy(self._channels[action])
        self.trace.append(dict(action=action,elapsed=self.elapsed,cost_bps=self.cost))
        return self.observe()
    def evaluate(self,asset_return):
        if self.decision is None:
            raise ValueError("terminal decision required before evaluation")
        pnl=pnl_bps(self.event.exposure_bps,asset_return,self.decision,self.elapsed,self.terms)
        reference=max(pnl_bps(self.event.exposure_bps,asset_return,d,0,self.terms) for d in TERMINAL)
        return dict(asset_return=asset_return,decision=self.decision,elapsed=self.elapsed,
                    total_cost=self.cost,pnl=pnl,regret=max(0.,reference-pnl),
                    downside=max(0.,-pnl),net_pnl=pnl-self.cost,
                    full_information_time_zero_reference=reference)

def scenario_summary(rows,alpha=.95,lam=.5):
    """Exact weighted discrete scenario ES; no empirical frequency claim."""
    finite(alpha,"alpha",1e-12,1-1e-12)
    finite(lam,"lambda",0)
    if not rows:
        raise ValueError("nonempty scenarios required")
    weights=[finite(r["weight"],"weight",0) for r in rows]
    if not math.isclose(sum(weights),1.,rel_tol=0,abs_tol=1e-10):
        raise ValueError("scenario weights must sum to one")
    mass=1-alpha
    left=mass
    tail=0.
    for r in sorted(rows,key=lambda x:x["downside"],reverse=True):
        take=min(left,r["weight"])
        tail+=take*r["downside"]
        left-=take
        if left<=0:
            break
    es=tail/mass
    mean=lambda k:sum(r[k]*r["weight"] for r in rows)
    return dict(mean_cost_bps=mean("total_cost"),mean_regret_bps=mean("regret"),
                mean_pnl_bps=mean("pnl"),mean_net_pnl_bps=mean("net_pnl"),
                es_bps=es,objective_bps=mean("total_cost")+mean("regret")+lam*es,
                alpha=alpha,lambda_value=lam)

def policy_action(name,state,threshold=-.02):
    """Transparent diagnostic policies; market threshold is not estimated."""
    if name=="immediate_hold":
        return "hold"
    if name=="immediate_hedge":
        return "hedge"
    if name not in ("market_rule","all_then_market_rule"):
        raise ValueError("unknown diagnostic policy")
    order=("market",) if name=="market_rule" else CHANNELS
    for c in order:
        if c in state["available_actions"]:
            return c
    ret=state["observations"].get("market",{}).get("metrics",{}).get("last_close_to_close_return")
    return "hedge" if ret is not None and ret<=threshold else "hold"

def compare(event,terms,scenarios,*,xbrl=None,market=None,allow_assumed=False,alpha=.95,lam=.5,threshold=-.02):
    if scenarios.get("kind")!="hypothetical_outcomes":
        raise ValueError("only explicit hypothetical outcomes supported")
    finite(threshold,"threshold",-1)
    outcomes=scenarios["outcomes"]
    results=[]
    for name in ("immediate_hold","immediate_hedge","market_rule","all_then_market_rule"):
        env=Investigation(event,terms,xbrl=xbrl,market=market,allow_assumed=allow_assumed)
        while env.decision is None:
            env.step(policy_action(name,env.observe(),threshold))
        # Only after the terminal action: evaluator sees outcome distribution.
        rows=[dict(**env.evaluate(o["asset_return"]),weight=o["weight"]) for o in outcomes]
        results.append(dict(policy=name,trace=env.trace,metrics=scenario_summary(rows,alpha,lam),outcomes=rows))
    return results
