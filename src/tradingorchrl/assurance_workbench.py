"""Adaptive assurance demonstrator; independent mechanical verification, never truth labels."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import os
import re
import time

from .budget import Budget, BudgetExceeded, atomic_json, money
from .evaluation import quote_status
from .pilot_run import fingerprint, locked_run
from .sequential import pnl_bps, scenario_summary
from .tradingagents_adapter import NativeAnalyst, UPSTREAM_COMMIT
from .workbench import Config, ROLES, PaidWorker, observable, resource_cost

VERSION="assurance_workbench_v2"
STOPWORDS=set("the a an is was were of in to for and on as by at with from that this it be are".split())

def tokens(text):
    return set(re.findall(r"[a-z]+|\d+(?:[.,]\d+)*",text.lower()))-STOPWORDS

class Registry:
    """Exact normalised text grouping; no semantic deduplication or truth inference."""
    def __init__(self,event):
        self.event_id=event.event_id
        self.event_hash=fingerprint(event.to_dict())
        self.claims={}
        self.reports=[]
        self.verifications=[]

    def ingest(self,event,record,step,*,observation=None):
        if fingerprint(event.to_dict())!=self.event_hash:
            raise ValueError("registry event mismatch")
        obs=observable(event,record) if observation is None else observation
        report_id=f"R{step:03d}"
        if any(r["report_id"]==report_id for r in self.reports):
            raise ValueError("duplicate report identity")
        for claim in obs["normalised_claims"]:
            key=fingerprint([self.event_hash," ".join(claim["claim"].split())])
            entry=self.claims.setdefault(key,dict(claim_id=key,claim=claim["claim"],
                occurrences=[],verification_ids=[],semantic_status="unreviewed"))
            entry["occurrences"].append(dict(report_id=report_id,role=record["role"],
                local_claim_id=claim["claim_id"],citations=deepcopy(claim["citations"]),
                served_source_ids=obs["served_source_ids"]))
        self.reports.append(dict(report_id=report_id,role=record["role"],
            report_sha256=fingerprint(record["report"]),parse_status=obs["parse_status"],
            recovered_claims=obs["recovered_claims"],retrieval_complete=obs["retrieval_complete"]))
        return obs

    def targets(self,limit):
        # Prioritise unresolved provenance; numeric statements are not assumed material.
        candidates=[c for c in self.claims.values() if not c["verification_ids"]]
        def rank(c):
            good=all(any(q["status"] in ("exact","whitespace_normalised") for q in o["citations"]) for o in c["occurrences"])
            return (good,not bool(re.search(r"\d",c["claim"])),c["claim_id"])
        return [c["claim_id"] for c in sorted(candidates,key=rank)[:limit]]

    def snapshot(self):
        return deepcopy(dict(event_id=self.event_id,event_sha256=self.event_hash,
            claims=list(self.claims.values()),reports=self.reports,verifications=self.verifications,
            metrics=dict(distinct_text_claims=len(self.claims),
                claim_occurrences=sum(len(c["occurrences"]) for c in self.claims.values()),
                targeted_claims=sum(bool(c["verification_ids"]) for c in self.claims.values()),
                unreviewed_semantic_claims=len(self.claims),
                reports_without_recoverable_claims=sum(not r["recovered_claims"] for r in self.reports)),
            note="Exact text grouping only. No materiality, semantic correctness or complete prose coverage inferred."))

def locate(source,needle):
    """Return a bounded original-text excerpt with verifiable offsets."""
    if not isinstance(needle,str) or not needle.strip() or len(needle)>1000:
        return None
    i=source.text.find(needle)
    if i<0:
        return None
    a=max(0,i-120);b=min(len(source.text),i+len(needle)+120)
    return dict(source_id=source.source_id,source_sha256=source.sha256,start=a,end=b,
                excerpt=source.text[a:b],method="literal_substring")

class TargetedVerifier:
    """Local evidence retrieval and provenance checking; not an entailment judge."""
    def __init__(self,event,allow_assumed=False):
        self.event=event.validate(allow_assumed)
        if sum(len(s.text) for s in event.sources)>160000:
            raise ValueError("verification snapshot exceeds character ceiling")
        self.sources={s.source_id:s for s in event.sources}
        self.windows=[]
        for s in event.sources:
            for a in range(0,len(s.text),450):
                b=min(a+600,len(s.text))
                self.windows.append((s,a,b,tokens(s.text[a:b])))

    def verify(self,registry,ids):
        if registry.event_hash!=fingerprint(self.event.to_dict()):
            raise ValueError("verifier event mismatch")
        if not 1<=len(ids)<=5 or len(set(ids))!=len(ids):
            raise ValueError("one to five unique targets required")
        if any(i not in registry.claims or registry.claims[i]["verification_ids"] for i in ids):
            raise ValueError("unknown or previously targeted claim")
        out=[]
        for i in ids:
            claim=registry.claims[i];checks=[];literal=[]
            for source in self.event.sources:
                hit=locate(source,claim["claim"])
                if hit is not None:
                    literal.append(hit)
            for o in claim["occurrences"]:
                for c in o["citations"]:
                    sid=c["source_id"];q=c["quote"]
                    source=self.sources.get(sid) if isinstance(sid,str) else None
                    locations=[]
                    # Locate elsewhere within the authorised snapshot, never live web.
                    for s in self.event.sources:
                        hit=locate(s,q)
                        if hit is not None:
                            locations.append(hit)
                    checks.append(dict(report_id=o["report_id"],original_source_id=sid,
                        original_status=c["status"],original_quote=q,
                        current_quote_status=quote_status(q,source.text) if source else "unknown_source",
                        originally_served=sid in o["served_source_ids"],literal_locations=locations[:3],
                        total_literal_locations=len(locations)))
            query=tokens(claim["claim"])
            ranked=sorted(((len(query&t),s.source_id,a,b,s) for s,a,b,t in self.windows if query&t),
                          key=lambda r:(-r[0],r[1],r[2]))
            candidates=[]
            for score,sid,a,b,s in ranked:
                # Avoid returning heavily overlapping windows.
                if any(x["source_id"]==sid and abs(x["start"]-a)<600 for x in candidates):
                    continue
                candidates.append(dict(source_id=sid,source_sha256=s.sha256,start=a,end=b,
                    excerpt=s.text[a:b],method="token_overlap",shared_tokens=score))
                if len(candidates)==3:
                    break
            result=dict(verification_id=fingerprint([registry.event_hash,i,"targeted_v1"]),
                claim_id=i,claim=claim["claim"],citation_checks=checks,
                literal_claim_locations=literal[:3],candidate_excerpts=candidates,
                searched_source_ids=sorted(self.sources),
                semantic_status="unreviewed",note="Retrieved candidate passages and literal matches only; assess metric, period, unit, scope and meaning manually.")
            out.append(result)
        for v in out:
            registry.verifications.append(v)
            registry.claims[v["claim_id"]]["verification_ids"].append(v["verification_id"])
        return out

def weak(obs):
    return (not obs["report_present"] or not obs["retrieval_complete"] or
            obs["recovered_claims"]==0 or (obs["quotation_fraction"] or 0.)<.5)

def run(event,worker,config,*,policy="adaptive_assurance",verify_limit=5,
        allow_assumed=False,persist=None):
    """Separate bounded action loop; archived analysts restricted to recorded prefixes."""
    config.validate();event.validate(allow_assumed)
    if policy not in ("adaptive_assurance","fixed"):
        raise ValueError("unknown assurance policy")
    if type(verify_limit) is not int or not 0<=verify_limit<=5:
        raise ValueError("verification limit must be 0 to 5")
    registry=Registry(event);prior=[];reports=[];trace=[];verification_batches=0
    verifier=TargetedVerifier(event,allow_assumed) if verify_limit else None
    status="in_progress"
    def result():
        def known(key):
            vals=[r[key] for r in reports]
            return sum(vals) if vals and all(v is not None for v in vals) else None
        return dict(kind=VERSION,event_id=event.event_id,event_sha256=registry.event_hash,
            ticker=event.ticker,as_of=event.as_of,backend=worker.kind,policy=policy,
            config=asdict(config),verification_target_limit=verify_limit,status=status,
            reports=deepcopy(reports),trace=deepcopy(trace),registry=registry.snapshot(),
            metrics=dict(analysts=len(reports),verification_batches=verification_batches,
                reported_token_cost_usd=known("accounted_reported_usd"),
                recorded_or_new_analyst_seconds=known("latency_seconds"),
                local_verifier_seconds=sum(t.get("local_seconds",0.) for t in trace),
                semantic_accuracy=None),
            note="Research decision support, no trade. Mechanical assurance only; hypothetical thresholds, no calibrated RL. Historical replay is one intact path plus newly computed local verification.")
    def save():
        if persist is not None:
            persist(result())
    save()
    while True:
        allowed=tuple(worker.available(prior)) if len(prior)<config.max_workers else ()
        if len(set(allowed))!=len(allowed) or any(r not in ROLES for r in allowed):
            raise ValueError("invalid worker availability")
        targets=registry.targets(verify_limit) if verify_limit and not verification_batches else []
        stress=config.exposure_bps*abs(config.adverse_return)
        need=bool(reports) and (weak(reports[-1]["observable"]) or stress>=100)
        permitted=["stop",*allowed]+(["verify"] if targets else [])
        if policy=="fixed":
            action=allowed[0] if allowed else "stop"
            reason="Fixed analyst path; no report-dependent verification."
        elif not reports and allowed:
            action=allowed[0];reason="Initial analyst."
        elif targets and need:
            action="verify";reason="Target unresolved claim provenance under weak mechanical diagnostics or high assumed stress exposure."
        elif allowed and need:
            action=allowed[0];reason="Further analyst requested; mechanical verification does not establish financial correctness."
        else:
            action="stop";reason="No further action selected within permitted scope; semantic human review required."
        if action not in permitted:
            raise ValueError("unauthorised action")
        row=dict(step=len(trace),available_actions=permitted,action=action,reason=reason,
            assumed_stress_loss_bps=stress)
        trace.append(row)
        if action=="stop":
            status="stopped_review_required";save();break
        if action=="verify":
            start=time.perf_counter()
            verified=verifier.verify(registry,targets)
            verification_batches+=1
            row.update(target_claim_ids=targets,verification_ids=[v["verification_id"] for v in verified],
                       local_seconds=time.perf_counter()-start,status="completed")
            save();continue
        row["status"]="pending";save()
        try:
            record=worker.run(action,event,prior,variant="C")
        except BudgetExceeded:
            row["status"]="budget_blocked_or_overrun"
            status="budget_stopped_review_required";save();break
        except Exception:
            row["status"]="execution_failed"
            status="failed_review_required";save();raise
        if record["role"]!=action or record["variant"]!="C":
            raise ValueError("unexpected worker identity")
        obs=registry.ingest(event,record,len(reports))
        reports.append(dict(role=action,report=record["report"],observable=obs,
            latency_seconds=record["latency_seconds"],
            accounted_reported_usd=resource_cost(record,getattr(worker,"rates",None))))
        prior.append(dict(role=action,report=record["report"]))
        row["status"]="completed";save()
    return result()

@dataclass(frozen=True)
class PaidTerms:
    model: str
    input_cap: int
    output_cap: int
    input_rate: str
    output_rate: str
    max_calls: int
    budget_usd: str
    max_rounds: int=2

    def validate(self):
        if not isinstance(self.model,str) or not self.model.strip():
            raise ValueError("explicit model required")
        for x in (self.input_cap,self.output_cap,self.max_calls):
            if type(x) is not int or x<1:
                raise ValueError("positive integer limits required")
        if type(self.max_rounds) is not int or not 1<=self.max_rounds<=5:
            raise ValueError("invalid round limit")
        if min(money(self.input_rate),money(self.output_rate),money(self.budget_usd))<=0:
            raise ValueError("positive confirmed rates and budget required")
        if self.reservation()>money(self.budget_usd):
            raise ValueError("first call reservation exceeds budget")
        return self

    def reservation(self):
        return (money(self.input_rate)*self.input_cap+money(self.output_rate)*self.output_cap)/1000000

def execute_paid(event,config,terms,output_dir,*,confirmed=False,allow_assumed=False,
                 verify_limit=5,policy="adaptive_assurance",worker_factory=None):
    """Explicit one-shot opt-in; no paid actions on UI rerender."""
    if confirmed is not True:
        raise ValueError("explicit paid execution confirmation required")
    config.validate();terms.validate();event.validate(allow_assumed)
    if policy not in ("adaptive_assurance","fixed") or type(verify_limit) is not int or not 0<=verify_limit<=5:
        raise ValueError("invalid policy or verification limit")
    if not os.environ.get("OPENAI_API_KEY") and worker_factory is None:
        raise ValueError("set OPENAI_API_KEY locally")
    plan=dict(kind=VERSION,event_sha256=fingerprint(event.to_dict()),event_id=event.event_id,
              config=asdict(config),paid_terms=asdict(terms),policy=policy,
              verification_target_limit=verify_limit,allow_assumed_availability=allow_assumed,
              upstream_commit=UPSTREAM_COMMIT)
    with locked_run(output_dir,False,plan) as root:
        budget=Budget(root/"budget.json",max_calls=terms.max_calls,limit_usd=terms.budget_usd,
            input_cap=terms.input_cap,output_cap=terms.output_cap,input_rate=terms.input_rate,output_rate=terms.output_rate)
        if worker_factory is None:
            from langchain_openai import ChatOpenAI
            llm=ChatOpenAI(model=terms.model,base_url="https://api.openai.com/v1",
                max_retries=0,timeout=90,max_tokens=terms.output_cap)
            native=NativeAnalyst(llm,terms.model,max_rounds=terms.max_rounds,
                allow_assumed=allow_assumed,budget=budget)
            worker=PaidWorker(native,root)
        else:
            worker=worker_factory(budget,root)
        def persist(result):
            result["budget"]=budget.summary()
            atomic_json(root/"claim_registry.json",result["registry"])
            atomic_json(root/"assurance_trace.json",result)
        result=run(event,worker,config,policy=policy,verify_limit=verify_limit,
            allow_assumed=allow_assumed,persist=persist)
        persist(result)
        return result

def stress_scenarios(config):
    """Independent hypothetical at-time-zero decision comparisons, no report conditioning."""
    config.validate()
    results=[]
    for decision in ("hold","hedge"):
        rows=[]
        for weight,ret in ((config.prior,config.adverse_return),(1-config.prior,config.benign_return)):
            pnl=pnl_bps(config.exposure_bps,ret,decision,0,config.terms())
            ref=max(pnl_bps(config.exposure_bps,ret,d,0,config.terms()) for d in ("hold","hedge"))
            rows.append(dict(weight=weight,asset_return=ret,pnl=pnl,regret=max(0.,ref-pnl),
                downside=max(0.,-pnl),total_cost=0.,net_pnl=pnl))
        results.append(dict(decision=decision,outcomes=rows,metrics=scenario_summary(rows,config.alpha,config.lam)))
    return dict(kind="hypothetical_unconditioned_time_zero_scenarios",assumptions=asdict(config),results=results,
        note="Not conditioned on reports. No estimated market probabilities, realised returns or recommendation. No investigation costs or delay in this standalone scenario comparison.")
