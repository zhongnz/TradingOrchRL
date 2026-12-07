"""Explicit single-investigation entrypoint; no implicit or repeated paid calls."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

from ..assurance_workbench import PaidTerms
from ..branching import load_development
from ..budget import Budget,atomic_json
from ..financial_capability import load_financial
from ..orchestrator import Mandate,NativeBackend,OfflineBackend,CAPABILITIES
from ..orchestration_acceptance import CASES
from ..pilot_run import fingerprint,locked_run
from ..plan_runtime import run_plan
from ..resource_runtime import ResourceRuntime,ResourceSupervisor,PROMPT_RESOURCE,RESPONSE_FORMAT
from ..tradingagents_adapter import NativeAnalyst,UPSTREAM_COMMIT
from ..workbench import fixture
from .policy_adapter import FixedRuntime,FixedSupervisor,FixtureSupervisor
from .native_learning import Spec,prepare,environment_for
from .matched import PROTOCOL,MatchedSupervisor,Selector,SELECT_PROMPT,SELECT_SCHEMA
from .convergence import METHODS
from .learned_runtime import LearnedRuntime,LearnedSupervisor,MatchedNativeBackend,MeasuredFixtureBackend

VERSION="demo_single_investigation_v1"

class MalformedFixture(OfflineBackend):
    kind="synthetic_injected_malformed_report"
    def execute(self,*a,**kw):
        r=super().execute(*a,**kw)
        r["report"]="CONTROLLED FIXTURE: malformed structured output; no recoverable claim block."
        return r

def execute(event,mandate,out,*,profile="general",policy="adaptive",mode="fixture",terms=None,
            confirmed=False,allow_assumed=False,financial=None,inject_failure=False,
            transitions=None,training_updates=60,training_batch_size=128,training_seed=42,
            loss_model="legacy",risk_alpha=.95,latency_bps_per_second=.02,
            matched=False,training_method="sampled"):
    if policy not in ("adaptive","fixed","rl","rsrl") or mode not in ("fixture","native"):
        raise ValueError("unsupported demo policy/backend")
    if profile not in ("general",*CASES):
        raise ValueError("unsupported completion profile")
    event.validate(allow_assumed);mandate.validate()
    if mode=="native":
        if confirmed is not True or terms is None or not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("explicit consent, model terms and local OPENAI_API_KEY required")
        terms.validate()
        if inject_failure:
            raise ValueError("failure injection is restricted to fixture mode")
    elif event.to_dict()!=fixture().to_dict() or terms is not None or financial is not None:
        raise ValueError("fixture mode accepts only invented fixture evidence, no financial mapping or paid terms")
    learned=policy in ("rl","rsrl")
    artifact=None;protocol=None
    restricted=learned or matched
    if training_method not in METHODS or (not learned and training_method!="sampled"):
        raise ValueError("invalid training method")
    if restricted:
        if profile not in ("summary","position_risk") or financial is not None or inject_failure:
            raise ValueError("learned demo supports summary/position risk only; no financial mapping or injected failure")
        roles=tuple(c for c in ("fundamentals","news") if c in mandate.allowed)
        reserved=2 if profile=="position_risk" else 0
        if reserved and not {"stress","verify"}<=set(mandate.allowed):
            raise ValueError("position-risk learned run requires stress and verify permissions")
        max_workers=min(2,mandate.max_executions-reserved,mandate.max_tasks-reserved)
        if max_workers<1:raise ValueError("insufficient slots for learned acquisitions and mandatory deliverables")
        spec=Spec(exposure_bps=mandate.exposure_bps,lam=0. if policy=="rl" else mandate.risk_aversion if matched or policy=="rsrl" else 0.,
                  max_workers=max_workers,allowed=roles,loss_model=loss_model,alpha=risk_alpha,
                  latency_bps_per_second=latency_bps_per_second,worker_budget_usd=float(terms.budget_usd) if terms else 2.,
                  worker_deadline_seconds=mandate.deadline_seconds).validate()
        if policy=="rsrl" and spec.lam<=0:raise ValueError("RSRL requires positive risk aversion")
        if learned:
            environment,trained,artifact=prepare(event,spec,transitions=transitions,fixture=mode=="fixture",
                                             updates=training_updates,batch_size=training_batch_size,seed=training_seed,method=training_method)
            provenance=artifact["provenance"]
        else:
            environment,provenance=environment_for(event,spec,transitions=transitions,fixture=mode=="fixture")
        if matched:
            common_spec=asdict(spec);common_spec["lam"]=mandate.risk_aversion
            protocol=dict(kind=PROTOCOL,spec=common_spec,provenance=provenance,
                          selection_prompt_sha256=fingerprint(SELECT_PROMPT),selection_schema_sha256=fingerprint(SELECT_SCHEMA))
    elif transitions is not None:
        raise ValueError("transition archive is only used by learned policies")
    p=dict(kind=VERSION,mode=mode,policy=policy,completion_profile=profile,mandate=asdict(mandate),
           event_id=event.event_id,event_sha256=fingerprint(event.to_dict()),allow_assumed=allow_assumed,
           model_terms=asdict(terms) if terms else None,financial_sha256=fingerprint(financial) if financial else None,
           prompt_sha256=fingerprint(PROMPT_RESOURCE),response_schema_sha256=fingerprint(RESPONSE_FORMAT),
           upstream_commit=UPSTREAM_COMMIT,inject_failure=inject_failure,
           learned_artifact_sha256=fingerprint(artifact) if artifact else None)
    if matched:p["matched_protocol"]=protocol
    with locked_run(out,False,p) as root:
        atomic_json(root/"job.json",dict(status="running"))
        try:
            if artifact:atomic_json(root/"learned_model.json",artifact)
            ledger=None
            if mode=="native":
                from langchain_openai import ChatOpenAI
                ledger=Budget(root/"budget.json",max_calls=terms.max_calls,limit_usd=terms.budget_usd,
                              input_cap=terms.input_cap,output_cap=terms.output_cap,input_rate=terms.input_rate,output_rate=terms.output_rate)
                llm=ChatOpenAI(model=terms.model,base_url="https://api.openai.com/v1",max_retries=0,
                               timeout=90,max_tokens=terms.output_cap)
                supervisor=ResourceSupervisor(llm.bind(response_format=RESPONSE_FORMAT),ledger,terms.model)
                backend=(MatchedNativeBackend if restricted else NativeBackend)(NativeAnalyst(llm,terms.model,max_rounds=terms.max_rounds,
                                                     allow_assumed=allow_assumed,budget=ledger))
            else:
                supervisor=FixtureSupervisor()
                backend=MeasuredFixtureBackend() if restricted else MalformedFixture() if inject_failure else OfflineBackend()
            if learned:supervisor=LearnedSupervisor(environment,trained,artifact,supervisor,seed=training_seed)
            elif matched:
                selector=Selector(llm.bind(response_format=SELECT_SCHEMA),ledger) if mode=="native" and policy=="adaptive" else None
                supervisor=MatchedSupervisor(environment,supervisor,policy,selector)
            elif policy=="fixed":
                supervisor=FixedSupervisor(supervisor,profile,financial is not None)
            def persist(s):
                if artifact:s["learned_artifact_sha256"]=fingerprint(artifact)
                atomic_json(root/"orchestration.json",s)
            r=run_plan(event,mandate,supervisor,backend,checkpoint_path=root/"graph-checkpoints.sqlite",
                       profile=profile,runtime_cls=LearnedRuntime if restricted else FixedRuntime if policy=="fixed" else ResourceRuntime,
                       allow_assumed=allow_assumed,budget=ledger,financial=financial,persist=persist)
            if artifact:r["learned_artifact_sha256"]=fingerprint(artifact)
            atomic_json(root/"orchestration.json",r)
            summary=dict(kind=VERSION,plan_sha256=fingerprint(p),result_sha256=fingerprint(r),
                         status=r["status"],trace_sha256=fingerprint(r["trace"]),plan_trace_sha256=fingerprint(r["plans"]))
            atomic_json(root/"summary.json",summary)
            atomic_json(root/"job.json",dict(status="finished",investigation_status=r["status"]))
            return r
        except Exception:
            atomic_json(root/"job.json",dict(status="failed_review_required"))
            raise

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("fixture","native"),default="fixture")
    p.add_argument("--policy",choices=("adaptive","fixed","rl","rsrl"),default="adaptive")
    p.add_argument("--profile",choices=("general",*CASES),default="position_risk")
    p.add_argument("--allowed",nargs="+",choices=tuple(CAPABILITIES),default=list(CAPABILITIES))
    p.add_argument("--objective");p.add_argument("--output-dir",required=True)
    p.add_argument("--matched",action="store_true",help="Use matched variant-C two-worker protocol for all policies")
    p.add_argument("--training-method",choices=METHODS,default="sampled")
    p.add_argument("--loss-model",choices=("legacy","severity_mixture"),default="legacy")
    p.add_argument("--risk-alpha",type=float,default=.95)
    p.add_argument("--latency-bps-per-second",type=float,default=.02)
    p.add_argument("--transitions");p.add_argument("--training-updates",type=int,default=60)
    p.add_argument("--training-batch-size",type=int,default=128);p.add_argument("--training-seed",type=int,default=42)
    p.add_argument("--split");p.add_argument("--event-id");p.add_argument("--financial-mappings")
    p.add_argument("--allow-assumed-availability",action="store_true")
    p.add_argument("--execute-paid",action="store_true");p.add_argument("--inject-failure",action="store_true")
    p.add_argument("--model",default="gpt-4.1-mini-2025-04-14")
    p.add_argument("--input-token-ceiling",type=int,default=1047576)
    p.add_argument("--output-token-cap",type=int,default=4000)
    p.add_argument("--input-rate");p.add_argument("--output-rate")
    p.add_argument("--max-calls",type=int,default=24);p.add_argument("--budget-usd",default="2")
    p.add_argument("--exposure-bps",type=float,default=500);p.add_argument("--risk-aversion",type=float,default=.5)
    p.add_argument("--max-executions",type=int,default=5);p.add_argument("--deadline-seconds",type=float,default=180)
    a=p.parse_args()
    terms=None;financial=None
    if a.mode=="native":
        if not (a.execute_paid and a.split and a.event_id and a.input_rate and a.output_rate):
            p.error("native mode requires explicit paid consent, frozen split/event and confirmed pricing")
        _,events=load_development(a.split,a.allow_assumed_availability)
        event=next((e for e in events if e.event_id==a.event_id),None)
        if event is None:p.error("unknown event")
        if a.financial_mappings:
            financial=load_financial(event,a.split,a.financial_mappings)
        terms=PaidTerms(a.model,a.input_token_ceiling,a.output_token_cap,a.input_rate,a.output_rate,a.max_calls,a.budget_usd)
    else:
        if a.execute_paid:p.error("fixture mode never accepts paid consent")
        event=fixture()
    objective=a.objective or CASES.get(a.profile,"Inspect evidence and identify uncertainties.")
    mandate=Mandate(objective,a.exposure_bps,a.risk_aversion,max_executions=a.max_executions,
                    max_decisions=12,deadline_seconds=a.deadline_seconds,allowed=tuple(a.allowed)).validate()
    r=execute(event,mandate,a.output_dir,profile=a.profile,policy=a.policy,mode=a.mode,terms=terms,
              confirmed=a.execute_paid,allow_assumed=a.allow_assumed_availability,financial=financial,
              inject_failure=a.inject_failure,transitions=a.transitions,training_updates=a.training_updates,
              training_batch_size=a.training_batch_size,training_seed=a.training_seed,
              loss_model=a.loss_model,risk_alpha=a.risk_alpha,latency_bps_per_second=a.latency_bps_per_second,
              matched=a.matched,training_method=a.training_method)
    print(json.dumps(dict(status=r["status"],output_dir=a.output_dir),indent=2))

if __name__=="__main__":
    cli()
