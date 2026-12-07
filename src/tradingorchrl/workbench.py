"""Research-only adaptive orchestration workbench; no trading or fitted RL claims."""
import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

from .branching import load_development
from .budget import Budget, BudgetExceeded, atomic_json
from .channels import read
from .evaluation import normalise_report
from .evidence import Event, Source, digest
from .pilot_run import fingerprint, locked_run, read_record, write_record
from .sequential import Terms, pnl_bps, finite
from .tradingagents_adapter import NativeAnalyst, UPSTREAM_COMMIT

ROLES=("fundamentals","news")
POLICIES=("fixed","heuristic","scenario_voi")
VERSION="workbench_v1"

@dataclass(frozen=True)
class Config:
    exposure_bps: float=500.
    lam: float=.5
    alpha: float=.95
    eta_bps: float=50.
    prior: float=.25
    adverse_return: float=-.20
    benign_return: float=.03
    fundamentals_accuracy: float=.80
    news_accuracy: float=.65
    cost_bps: float=.002
    half_life: float=4.
    hedge_fraction: float=.5
    hedge_fee_bps: float=12.
    max_workers: int=2

    def validate(self):
        finite(self.exposure_bps,"exposure",0,10000)
        finite(self.lam,"lambda",0)
        finite(self.alpha,"alpha",1e-6,1-1e-6)
        finite(self.eta_bps,"eta",0)
        finite(self.prior,"prior",1e-6,1-1e-6)
        finite(self.adverse_return,"adverse return",-1,0)
        finite(self.benign_return,"benign return",0)
        for x in (self.fundamentals_accuracy,self.news_accuracy):
            finite(x,"assumed signal accuracy",.5,1-1e-6)
        finite(self.cost_bps,"assumed operational cost",0)
        finite(self.half_life,"assumed half life",1e-6)
        finite(self.hedge_fraction,"hedge fraction",0,1)
        finite(self.hedge_fee_bps,"fee",0)
        if type(self.max_workers) is not int or not 1<=self.max_workers<=2:
            raise ValueError("max_workers must be 1 or 2")
        return self

    def terms(self):
        # Only pnl_bps uses these illustrative economic terms.
        return Terms(2,2*self.cost_bps,self.hedge_fraction,self.hedge_fee_bps,self.half_life,
                     (self.adverse_return,self.benign_return),
                     {c:dict(duration=1,cost_bps=self.cost_bps) for c in ("primary","xbrl","market","stress")})

def observable(event,record):
    """Mechanical observable features only; never reference labels or future returns."""
    sources={s.source_id:s.text for s in event.sources}
    served=set(record["evidence"]["served_source_ids"])
    if not served<=set(sources):
        raise ValueError("worker reported unknown served source")
    norm=normalise_report(record["report"],sources,served)
    claims=norm["claims"]
    exact=sum(any(c["status"] in ("exact","whitespace_normalised") for c in claim["citations"]) for claim in claims)
    required={s.source_id for s in event.sources if s.family.startswith("sec:")}
    return dict(role=record["role"],report_present=bool(record["report"].strip()),
                served_source_ids=sorted(served),retrieval_complete=bool(required) and required<=served,
                recovered_claims=len(claims),exactly_quoted_claims=exact,
                quotation_fraction=exact/len(claims) if claims else None,
                parse_status=norm["parse_status"],normalised_claims=claims,
                note="Quotation match is not entailment or financial correctness.")

def posterior(config,history):
    """Explicitly hypothetical independent symmetric binary signals."""
    p=config.prior
    for item in history:
        signal=item["assessed_signal"]
        if signal not in ("adverse","benign"):
            raise ValueError("no posterior update from unassessed evidence")
        a=getattr(config,item["role"]+"_accuracy")
        l1,l0=(a,1-a) if signal=="adverse" else (1-a,a)
        p=p*l1/(p*l1+(1-p)*l0)
    return p

def terminal_values(config,p,elapsed):
    t=config.terms(); out={}
    for d in ("hold","hedge"):
        total=0.
        for w,r in ((p,config.adverse_return),(1-p,config.benign_return)):
            pnl=pnl_bps(config.exposure_bps,r,d,elapsed,t)
            ref=max(pnl_bps(config.exposure_bps,r,k,0,t) for k in ("hold","hedge"))
            total+=w*(max(0.,ref-pnl)+config.lam/(1-config.alpha)*max(0.,-pnl-config.eta_bps))
        out[d]=total
    return out

def scenario_values(config,history,allowed):
    """One-step VOI with fixed eta, assumed cost/lag and manual signals.
    The threshold is user-supplied, not globally optimised. No market calibration.
    """
    p=posterior(config,history); elapsed=len(history)
    stop=terminal_values(config,p,elapsed)
    vals={"stop":min(stop.values())}
    for role in allowed:
        a=getattr(config,role+"_accuracy")
        q=p*a+(1-p)*(1-a)
        pos=p*a/q; neg=p*(1-a)/(1-q)
        vals[role]=config.cost_bps+q*min(terminal_values(config,pos,elapsed+1).values())+(1-q)*min(terminal_values(config,neg,elapsed+1).values())
    return vals,stop,p

def decide(policy,config,history,allowed):
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    if policy=="scenario_voi":
        if any(h["assessed_signal"] not in ("adverse","benign") for h in history):
            return "stop",dict(reason="Unassessed or unavailable financial signal; human review required.")
        vals,terminal,p=scenario_values(config,history,allowed)
        action=min(vals,key=vals.get)
        return action,dict(reason="Minimum hypothetical one-step continuation cost, fixed eta.",
            action_values_bps=vals,terminal_values_bps=terminal,assumed_posterior_adverse=p,
            hypothetical_only=True)
    if not allowed:
        return "stop",dict(reason="No further authorised worker within investigation scope.")
    if policy=="fixed":
        return allowed[0],dict(reason="Fixed permitted order; no report-dependent selection.")
    if not history:
        return allowed[0],dict(reason="Initial permitted analyst.")
    obs=history[-1]["observable"]
    weak=(not obs["report_present"] or not obs["retrieval_complete"] or
          obs["recovered_claims"]==0 or (obs["quotation_fraction"] or 0.)<.5)
    if weak or config.exposure_bps*abs(config.adverse_return)>=100:
        return allowed[0],dict(reason="Weak mechanical evidence proxy or illustrative large stress exposure.")
    return "stop",dict(reason="Mechanical threshold met; additional analyst not requested by heuristic. Semantic review remains required.")

class FixtureWorker:
    """Invented educational evidence, never marketed as actual financial history."""
    kind="synthetic_fixture"
    def available(self,prior):
        return tuple(r for r in ROLES if r not in {p["role"] for p in prior})
    def run(self,role,event,prior,variant="C"):
        s=event.sources[0]
        quote="Revenue was $100 million." if role=="fundamentals" else "Operating cash flow was $20 million."
        report=quote+"\n```json\n"+json.dumps(dict(claims=[dict(claim=quote,citations=[dict(source_id=s.source_id,quote=quote)])]))+"\n```"
        return dict(role=role,variant=variant,report=report,claims=[],latency_seconds=None,usage=[],
                    evidence=dict(served_source_ids=[s.source_id]),fixture=True)

def fixture():
    txt="Revenue was $100 million. Operating cash flow was $20 million."
    source=Source("SYNTHETIC-1","sec:fixture","https://example.invalid/fixture",txt,
        "2025-01-01T00:00:00Z","2025-01-01T00:00:00Z","2025-01-01T00:00:00Z",digest(txt),"documented",
        ("get_news","get_fundamentals"))
    return Event("DEMO-fixture","DEMO","0","2025-01-02T00:00:00Z",500,(source,)).validate()

class ArchivedWorker:
    """Read one intact recorded branch; NEVER splice independently generated reports."""
    kind="archived_single_path"
    def __init__(self,root,event,trial_id,split_sha256):
        root=Path(root); plan=read(root/"run_plan.json"); manifest=read(root/"manifest.json")
        if plan["protocol"]!="development_branching_v1" or manifest["kind"]!=plan["protocol"] or plan["split_sha256"]!=split_sha256:
            raise ValueError("archive/split mismatch")
        matches=[t for t in plan["trials"] if t["trial_id"]==trial_id and t["event_id"]==event.event_id]
        if len(matches)!=1:
            raise ValueError("unique recorded trial for event required")
        t=matches[0]
        if t["event_hash"]!=fingerprint(event.to_dict()):
            raise ValueError("archive event hash mismatch")
        self.trial=t; self.records=[]; prior=[]
        for step,role in enumerate(t["branch"]):
            if role not in ROLES:
                raise ValueError("unsupported archived role")
            name=f"{trial_id}_step_{step}.json"
            if name not in manifest["runs"]:
                raise ValueError("incomplete archived trial")
            record=read_record(root/(name+".checkpoint"),dict(trial=t,step=step,role=role,prior_hash=fingerprint(prior)))
            if record!=read(root/name) or record["role"]!=role or record["event_id"]!=event.event_id or record["variant"]!="C":
                raise ValueError("archive report identity mismatch")
            self.records.append(record)
            prior.append(dict(role=role,report=record["report"]))
        self.rates=(plan["input_rate"],plan["output_rate"])
    def available(self,prior):
        i=len(prior)
        expected=[dict(role=r["role"],report=r["report"]) for r in self.records[:i]]
        if prior!=expected:
            raise ValueError("cannot replay counterfactual or changed report history")
        return (self.records[i]["role"],) if i<len(self.records) else ()
    def run(self,role,event,prior,variant="C"):
        if role not in self.available(prior):
            raise ValueError("action outside recorded path")
        return deepcopy(self.records[len(prior)])

class PaidWorker:
    kind="new_paid_frozen_evidence"
    def __init__(self,native,root):
        self.native=native;self.root=root
        self.rates=(str(native.budget.input_rate),str(native.budget.output_rate))
    def available(self,prior):
        return tuple(r for r in ROLES if r not in {p["role"] for p in prior})
    def run(self,role,event,prior,variant="C"):
        name=f"step_{len(prior)}.json"
        self.native.run_key=name
        record=self.native.run(role,event,prior,variant="C")
        write_record(self.root/(name+".checkpoint"),dict(role=role,event_hash=fingerprint(event.to_dict()),prior_hash=fingerprint(prior)),record)
        return record

def resource_cost(record,rates):
    if not rates or not record["usage"]:
        return None
    from decimal import Decimal
    total=Decimal(0)
    for u in record["usage"]:
        if not isinstance(u,dict) or any(type(u.get(k)) is not int or u[k]<0 for k in ("input_tokens","output_tokens")):
            return None
        total+=(Decimal(rates[0])*u["input_tokens"]+Decimal(rates[1])*u["output_tokens"])/Decimal(1000000)
    return float(total)

def run(event,worker,config,policy,*,assessor=None):
    config.validate()
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    if policy=="scenario_voi" and assessor is None:
        raise ValueError("scenario VOI requires explicit human or fixture signal assessor")
    history=[];prior=[];trace=[];reports=[]
    status="investigation_stopped_review_required"
    while True:
        allowed=tuple(worker.available(prior)) if len(prior)<config.max_workers else ()
        if any(r not in ROLES for r in allowed) or len(set(allowed))!=len(allowed):
            raise ValueError("invalid worker availability")
        action,reason=decide(policy,config,history,allowed)
        trace.append(dict(step=len(prior),available_actions=["stop",*allowed],action=action,**reason))
        if action=="stop":
            break
        if action not in allowed:
            raise ValueError("unauthorised policy action")
        try:
            record=worker.run(action,event,prior,variant="C")
        except BudgetExceeded:
            trace.append(dict(step=len(prior),action="stop",reason="Budget reservation or usage limit reached."))
            status="budget_stopped_review_required";break
        if record["role"]!=action or record["variant"]!="C":
            raise ValueError("unexpected worker identity")
        obs=observable(event,record)
        signal=assessor(action,record["report"]) if policy=="scenario_voi" else None
        if policy=="scenario_voi" and signal not in ("adverse","benign","unavailable"):
            raise ValueError("explicit adverse, benign or unavailable signal required")
        history.append(dict(role=action,observable=obs,assessed_signal=signal))
        prior.append(dict(role=action,report=record["report"]))
        reports.append(dict(role=action,report=record["report"],observable=obs,assessed_signal=signal,
                            latency_seconds=record["latency_seconds"],accounted_reported_usd=resource_cost(record,getattr(worker,"rates",None))))
    def sum_known(key):
        v=[r[key] for r in reports]
        return sum(v) if v and all(x is not None for x in v) else None
    return dict(kind=VERSION,event_id=event.event_id,event_sha256=fingerprint(event.to_dict()),ticker=event.ticker,
        as_of=event.as_of,backend=worker.kind,policy=policy,config=vars(config),status=status,trace=trace,reports=reports,
        metrics=dict(workers=len(reports),reported_token_cost_usd=sum_known("accounted_reported_usd"),
                     worker_latency_seconds=sum_known("latency_seconds"),semantic_accuracy=None),
        note="Research demonstration only. No orders, no empirically fitted RL, no economic performance claim. Scenario VOI uses assumed independent signals, fixed eta and hypothetical returns/costs, not realised financial outcomes. All reports require semantic review.")

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("fixture","archive","paid"),default="fixture")
    p.add_argument("--policy",choices=POLICIES,default="heuristic")
    p.add_argument("--split");p.add_argument("--event-id");p.add_argument("--archive");p.add_argument("--trial-id")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--exposure-bps",type=float,default=500.);p.add_argument("--lambda",dest="lam",type=float,default=.5)
    p.add_argument("--eta-bps",type=float,default=50.);p.add_argument("--max-workers",type=int,default=2)
    p.add_argument("--allow-assumed-availability",action="store_true")
    p.add_argument("--execute-paid",action="store_true")
    for name in ("model","budget-usd","input-usd-per-million","output-usd-per-million"):
        p.add_argument("--"+name)
    p.add_argument("--max-calls",type=int);p.add_argument("--input-token-ceiling",type=int)
    p.add_argument("--output-token-cap",type=int,default=2500);p.add_argument("--max-rounds",type=int,default=2)
    a=p.parse_args();config=Config(exposure_bps=a.exposure_bps,lam=a.lam,eta_bps=a.eta_bps,max_workers=a.max_workers).validate()
    if a.execute_paid!=(a.mode=="paid"):
        p.error("new paid execution requires --mode paid --execute-paid; other modes never call API")
    if a.mode=="fixture":
        e=fixture();split_hash=None;worker=FixtureWorker()
    else:
        if not a.split or not a.event_id:
            p.error("split and event-id required")
        m,events=load_development(a.split,a.allow_assumed_availability)
        chosen=[e for e in events if e.event_id==a.event_id]
        if len(chosen)!=1:
            p.error("unknown event")
        e=chosen[0];split_hash=fingerprint(m)
        if a.mode=="archive":
            if not a.archive or not a.trial_id:
                p.error("archive and trial-id required")
            worker=ArchivedWorker(a.archive,e,a.trial_id,split_hash)
    def assessor(role,report):
        if a.mode=="fixture":
            return "benign" # Explicit invented demonstration signal.
        print("\n"+role+" report (untrusted evidence):\n"+report)
        while True:
            signal=input("Human-assessed scenario signal [adverse/benign/unavailable]: ").strip().lower()
            if signal in ("adverse","benign","unavailable"):
                return signal
    plan=dict(kind=VERSION,event_sha256=fingerprint(e.to_dict()),split_sha256=split_hash,
              backend=a.mode,policy=a.policy,config=vars(config),trial_id=a.trial_id,upstream_commit=UPSTREAM_COMMIT)
    if a.mode=="paid":
        if not os.environ.get("OPENAI_API_KEY") or not all((a.model,a.budget_usd,a.input_usd_per_million,a.output_usd_per_million,a.max_calls,a.input_token_ceiling)):
            p.error("set local API key and all model/rate/token/call/dollar limits explicitly")
        if not 1<=a.max_rounds<=5 or a.output_token_cap<1:
            p.error("invalid model turn or token limits")
        plan["paid_terms"]=dict(model=a.model,max_rounds=a.max_rounds,max_calls=a.max_calls,budget_usd=a.budget_usd,
            input_cap=a.input_token_ceiling,output_cap=a.output_token_cap,input_rate=a.input_usd_per_million,output_rate=a.output_usd_per_million)
    with locked_run(a.output_dir,False,plan) as root:
        if a.mode=="paid":
            from langchain_openai import ChatOpenAI
            budget=Budget(root/"budget.json",max_calls=a.max_calls,limit_usd=a.budget_usd,
                input_cap=a.input_token_ceiling,output_cap=a.output_token_cap,
                input_rate=a.input_usd_per_million,output_rate=a.output_usd_per_million)
            llm=ChatOpenAI(model=a.model,base_url="https://api.openai.com/v1",max_retries=0,timeout=90,max_tokens=a.output_token_cap)
            worker=PaidWorker(NativeAnalyst(llm,a.model,max_rounds=a.max_rounds,allow_assumed=a.allow_assumed_availability,budget=budget),root)
        result=run(e,worker,config,a.policy,assessor=assessor if a.policy=="scenario_voi" else None)
        if a.mode=="paid":
            result["budget"]=budget.summary()
        atomic_json(root/"workbench.json",result)
        print(json.dumps({k:result[k] for k in ("backend","policy","status","trace","metrics")},indent=2))
