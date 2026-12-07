"""Three-mandate, one-event native acceptance suite, not a financial benchmark."""
import argparse
from dataclasses import asdict
from decimal import Decimal
import json
import os
from pathlib import Path
import random

from .assurance_workbench import PaidTerms
from .branching import load_development
from .budget import Budget,BudgetExceeded,atomic_json
from .financial_capability import load_financial
from .orchestrator import Mandate,LLMSupervisor,NativeBackend,SYSTEM,run
from .pilot_run import fingerprint,locked_run
from .tradingagents_adapter import NativeAnalyst,UPSTREAM_COMMIT

VERSION="orchestration_acceptance_v1"
CASES={
    "summary":"Summarise the earnings disclosure concisely. Identify key reported financial changes, cite the frozen evidence and stop once sufficient for an executive summary. Do not invent facts or run unrelated analyses.",
    "accounting":"Investigate whether the reported financial figures have potential period, unit, accounting scope or comparability inconsistencies. Locate the relevant primary passages and check specific claims. State unresolved discrepancies rather than inventing them.",
    "position_risk":"Assess the implications of the earnings disclosure for a hypothetical existing equity position. Investigate material reported changes, verify important claims, use available deterministic stress analysis when appropriate, and explain remaining uncertainties for human review. Do not execute or recommend trades.",
}

class CaseBudget:
    """Sequential case-scoped view of the same authoritative durable ledger."""
    def __init__(self,ledger,case,cap):
        self.ledger=ledger;self.case=case;self.cap=cap
        self.start=ledger.summary()
        self.input_rate=ledger.input_rate;self.output_rate=ledger.output_rate
    def reserve(self,context):
        if self.ledger.summary()["attempts"]-self.start["attempts"]>=self.cap:
            raise BudgetExceeded("case call limit reached")
        return self.ledger.reserve(dict(context,acceptance_case=self.case))
    def finish(self,index,usage):
        return self.ledger.finish(index,usage)
    def summary(self):
        s=self.ledger.summary()
        return dict(s,case=self.case,case_call_cap=self.cap,
            case_attempts=s["attempts"]-self.start["attempts"],
            case_accounted_usd=str(Decimal(s["accounted_usd"])-Decimal(self.start["accounted_usd"])))

def plan(event,terms,*,financial=None,seed=42,case_calls=24,exposure_bps=500.,risk_aversion=.5,
         max_decisions=18,max_executions=5,deadline_seconds=600.,allow_assumed=False,policy="action"):
    event.validate(allow_assumed);terms.validate()
    if policy not in ("action","plan","resource"):
        raise ValueError("unknown orchestration policy")
    from .plan_runtime import PROMPT as PLAN_PROMPT
    from .resource_runtime import PROMPT_RESOURCE,RESPONSE_FORMAT
    if type(case_calls) is not int or not 1<=case_calls<=terms.max_calls:
        raise ValueError("case call cap must be positive and within shared limit")
    if type(seed) is not int:
        raise ValueError("integer order seed required")
    order=list(CASES);random.Random(seed).shuffle(order)
    cases=[]
    for case in order:
        m=Mandate(CASES[case],exposure_bps,risk_aversion,max_executions=max_executions,
            max_decisions=max_decisions,deadline_seconds=deadline_seconds).validate()
        cases.append(dict(case_id=case,mandate=asdict(m)))
    return dict(kind=VERSION,event_id=event.event_id,event_sha256=fingerprint(event.to_dict()),
        model_terms=asdict(terms),case_call_cap=case_calls,order_seed=seed,cases=cases,
        allow_assumed=allow_assumed,financial_sha256=fingerprint(financial) if financial is not None else None,
        prompt_sha256=fingerprint(PROMPT_RESOURCE if policy=="resource" else PLAN_PROMPT if policy=="plan" else SYSTEM),
        response_schema_sha256=fingerprint(RESPONSE_FORMAT) if policy=="resource" else None,upstream_commit=UPSTREAM_COMMIT,runtime="langgraph",policy=policy,
        first_reservation_usd=str(terms.reservation()),
        effective_call_ceiling=min(terms.max_calls,case_calls*len(cases)))

def describe(r):
    counts=r["capability_counts"]
    proposals=r.get("plans",r["trace"])
    return dict(status=r["status"],executions=r["executions"],capability_counts=counts,
        tasks_created=len(r["tasks"]),tasks_completed=sum(t["status"]=="completed" for t in r["tasks"]),
        tasks_failed=sum(t["status"]=="failed" for t in r["tasks"]),
        proposals=len(proposals),rejected=sum(t["status"]=="rejected" for t in proposals),
        scheduler_actions=len(r["trace"]) if "plans" in r else None,
        quality=r.get("quality"),partial_present=r.get("partial_assessment") is not None,
        revisions=sum(t["revision"] for t in r["tasks"]),
        batches=sum(bool(t.get("batch_task_ids")) for t in r["trace"]),
        distinct_claims=r["registry"]["metrics"]["distinct_text_claims"],
        final_present=r["final"] is not None,
        finding_count=len((r["final"] or {}).get("findings",[])),
        task_finding_count=len((r["final"] or {}).get("task_findings",[])),
        elapsed_seconds=r["elapsed_seconds"],budget=r["budget"])

def execute(event,terms,out,*,confirmed=False,financial=None,supervisor_factory=None,backend_factory=None,**kwargs):
    if confirmed is not True:
        raise ValueError("explicit paid consent required")
    if (supervisor_factory is None or backend_factory is None) and not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("set OPENAI_API_KEY locally")
    p=plan(event,terms,financial=financial,**kwargs)
    from langgraph.checkpoint.sqlite import SqliteSaver
    if supervisor_factory is None or backend_factory is None:
        from langchain_openai import ChatOpenAI
        llm=ChatOpenAI(model=terms.model,base_url="https://api.openai.com/v1",max_retries=0,
                        timeout=90,max_tokens=terms.output_cap)
    with locked_run(out,False,p) as root:
        ledger=Budget(root/"budget.json",max_calls=terms.max_calls,limit_usd=terms.budget_usd,
            input_cap=terms.input_cap,output_cap=terms.output_cap,input_rate=terms.input_rate,output_rate=terms.output_rate)
        results=[]
        def summary():
            return dict(kind=VERSION,plan_sha256=fingerprint(p),results=results,budget=ledger.summary(),
                note="Descriptive operational acceptance only. Different mandates are not equivalent tasks. Financial correctness and appropriateness require independent human review. No learned policy.")
        for case in p["cases"]:
            case_id=case["case_id"]
            if ledger.summary()["attempts"]>=terms.max_calls or ledger.spent()+ledger.reserve_cost>ledger.limit:
                results.append(dict(case_id=case_id,status="not_run_shared_budget"))
                atomic_json(root/"summary.json",summary());continue
            dest=root/case_id;dest.mkdir()
            scoped=CaseBudget(ledger,case_id,p["case_call_cap"])
            try:
                from .plan_runtime import PlanSupervisor,run_plan
                from .resource_runtime import ResourceRuntime,ResourceSupervisor,RESPONSE_FORMAT
                supervisor_cls={"resource":ResourceSupervisor,"plan":PlanSupervisor,"action":LLMSupervisor}[p["policy"]]
                supervisor=supervisor_factory(scoped) if supervisor_factory else supervisor_cls(
                    llm.bind(response_format=RESPONSE_FORMAT if p["policy"]=="resource" else {"type":"json_object"}),scoped,terms.model)
                backend=backend_factory(scoped) if backend_factory else NativeBackend(NativeAnalyst(llm,terms.model,
                    max_rounds=terms.max_rounds,allow_assumed=p["allow_assumed"],budget=scoped))
                common=dict(allow_assumed=p["allow_assumed"],budget=scoped,checkpoint_path=dest/"graph-checkpoints.sqlite",
                    financial=financial,persist=lambda state:atomic_json(dest/"orchestration.json",state))
                args=(event,Mandate(**case["mandate"]),supervisor,backend)
                r=(run_plan(*args,profile=case_id,runtime_cls=ResourceRuntime,**common) if p["policy"]=="resource" else
                   run_plan(*args,profile=case_id,**common) if p["policy"]=="plan" else run(*args,runtime="langgraph",**common))
                results.append(dict(case_id=case_id,**describe(r),trace_sha256=fingerprint(r["trace"]),plan_trace_sha256=fingerprint(r["plans"]) if "plans" in r else None))
                atomic_json(root/"summary.json",summary())
            except Exception:
                # Do not start another paid case after an unhandled execution error.
                results.append(dict(case_id=case_id,status="suite_aborted_review_required"))
                atomic_json(root/"summary.json",summary())
                raise
        return summary()

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("split","event-id","model","input-usd-per-million","output-usd-per-million","budget-usd","output-dir"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--policy",choices=("action","plan","resource"),default="action")
    p.add_argument("--financial-mappings");p.add_argument("--allow-assumed-availability",action="store_true")
    p.add_argument("--input-token-ceiling",type=int,required=True);p.add_argument("--output-token-cap",type=int,default=4000)
    p.add_argument("--max-calls",type=int,required=True);p.add_argument("--case-calls",type=int,default=24)
    p.add_argument("--max-rounds",type=int,default=2);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-decisions",type=int,default=18);p.add_argument("--max-executions",type=int,default=5)
    p.add_argument("--deadline-seconds",type=float,default=600);p.add_argument("--exposure-bps",type=float,default=500)
    p.add_argument("--risk-aversion",type=float,default=.5)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run",action="store_true");mode.add_argument("--execute-paid",action="store_true")
    a=p.parse_args();_,events=load_development(a.split,a.allow_assumed_availability)
    selected=[e for e in events if e.event_id==a.event_id]
    if len(selected)!=1:
        p.error("unknown event ID")
    event=selected[0];financial=load_financial(event,a.split,a.financial_mappings) if a.financial_mappings else None
    terms=PaidTerms(a.model,a.input_token_ceiling,a.output_token_cap,a.input_usd_per_million,a.output_usd_per_million,
        a.max_calls,a.budget_usd,a.max_rounds)
    kwargs=dict(financial=financial,seed=a.seed,case_calls=a.case_calls,exposure_bps=a.exposure_bps,
        risk_aversion=a.risk_aversion,max_decisions=a.max_decisions,max_executions=a.max_executions,policy=a.policy,
        deadline_seconds=a.deadline_seconds,allow_assumed=a.allow_assumed_availability)
    result=plan(event,terms,**kwargs) if a.dry_run else execute(event,terms,a.output_dir,confirmed=True,**kwargs)
    print(json.dumps(result,indent=2))
