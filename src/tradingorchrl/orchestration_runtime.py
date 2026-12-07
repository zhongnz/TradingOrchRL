"""Shared serialisable state transitions for the reference and graph runtimes.

The runtime owns no mutable investigation state outside the explicit state
dictionary. External backend and budget objects remain process-local.
"""
from copy import deepcopy
from dataclasses import asdict
import json
import time

from .assurance_workbench import Registry, TargetedVerifier, stress_scenarios
from .budget import BudgetExceeded
from .orchestrator import ACTIONS, CAPABILITIES, VERSION, Gate, search_passages
from .pilot_run import fingerprint
from .workbench import Config, resource_cost

class Runtime:
    def __init__(self,event,mandate,supervisor,backend,*,allow_assumed=False,
                 persist=None,budget=None,clock=time.monotonic,financial=None):
        event.validate(allow_assumed);mandate.validate()
        self.event=event;self.m=mandate;self.supervisor=supervisor;self.backend=backend
        self.verifier=TargetedVerifier(event,allow_assumed)
        self.financial=deepcopy(financial)
        self.available=tuple(c for c in mandate.allowed if c!="financial" or financial is not None)
        self.gate=Gate(mandate,self.available);self.persist=persist;self.budget=budget;self.clock=clock
        self.started=clock()

    def initial(self):
        return dict(tasks={},trace=[],counts={},executions=0,records=[],final=None,
            status="in_progress",invalid=0,registry=Registry(self.event).snapshot())

    def registry(self,s):
        r=Registry(self.event);v=s["registry"]
        if v["event_sha256"]!=r.event_hash or v["event_id"]!=r.event_id:
            raise ValueError("registry event mismatch")
        r.claims={c["claim_id"]:deepcopy(c) for c in v["claims"]}
        r.reports=deepcopy(v["reports"]);r.verifications=deepcopy(v["verifications"])
        return r

    def snapshot(self,s):
        return dict(kind=VERSION,event_id=self.event.event_id,event_sha256=fingerprint(self.event.to_dict()),
            ticker=self.event.ticker,as_of=self.event.as_of,mandate=asdict(self.m),
            supervisor=self.supervisor.kind,backend=self.backend.kind,status=s["status"],
            tasks=deepcopy(list(s["tasks"].values())),trace=deepcopy(s["trace"]),
            registry=deepcopy(s["registry"]),analyst_records=deepcopy(s["records"]),
            final=deepcopy(s["final"]),executions=s["executions"],capability_counts=deepcopy(s["counts"]),
            budget=self.budget.summary() if self.budget else None,elapsed_seconds=max(0.,self.clock()-self.started),
            note="Research only. All findings unreviewed; source checks are not semantic validation. Deadline checked between actions; not a hard wall-clock kill.")

    def save(self,s):
        if self.persist is not None:
            self.persist(self.snapshot(s))

    def expired(self):
        return self.clock()-self.started>=self.m.deadline_seconds

    def propose(self,state):
        s=deepcopy(state)
        if s["status"]!="in_progress":
            return s
        if self.expired():
            s["status"]="deadline_review_required";self.save(s);return s
        number=len(s["trace"])
        if number>=self.m.max_decisions:
            s["status"]="decision_limit_review_required";self.save(s);return s
        e=self.event;m=self.m
        view=dict(decision_number=number,mandate=asdict(m),
            scope=dict(event_id=e.event_id,ticker=e.ticker,as_of=e.as_of,
                       sources=[dict(source_id=x.source_id,family=x.family,sha256=x.sha256) for x in e.sources]),
            capabilities={c:CAPABILITIES[c] for c in self.available},
            action_schemas={k:sorted(v) for k,v in ACTIONS.items()},
            optional_finish_fields=["task_findings"],
            tasks=list(s["tasks"].values()),registry=s["registry"],
            remaining_executions=m.max_executions-s["executions"],
            remaining_decisions=m.max_decisions-number,
            remaining_seconds=max(0.,m.deadline_seconds-(self.clock()-self.started)),
            capability_counts=s["counts"],budget=self.budget.summary() if self.budget else None,
            last_rejection=s["trace"][-1].get("error") if s["trace"] and s["trace"][-1]["status"]=="rejected" else None)
        row=dict(decision=number,state_sha256=fingerprint(view),status="proposing")
        s["trace"].append(row);self.save(s)
        try:
            raw=self.supervisor.propose(deepcopy(view))
        except BudgetExceeded:
            row["status"]="budget_blocked";s["status"]="budget_review_required"
        except Exception:
            row["status"]="supervisor_failed";s["status"]="failed_review_required"
        else:
            # Reject non-serialisable/oversized proposals without corrupting checkpoint data.
            try:
                if not isinstance(raw,(str,dict)) or len(json.dumps(raw,allow_nan=False))>48000:
                    raise ValueError("proposal not serialisable or too large")
                row["proposal"]=raw
            except (ValueError,TypeError):
                row["proposal"]=None
            row["status"]="proposed"
            if self.expired():
                row["status"]="deadline_blocked";s["status"]="deadline_review_required"
        self.save(s)
        return s

    def validate(self,state):
        s=deepcopy(state)
        if s["status"]!="in_progress":
            return s
        row=s["trace"][-1]
        if row["status"]!="proposed":
            raise ValueError("gate expected a fresh proposal")
        try:
            a=self.gate.check(row["proposal"],s["tasks"],self.registry(s),s["executions"],s["counts"])
        except (ValueError,TypeError,KeyError) as err:
            row.update(status="rejected",error=str(err)[:500]);s["invalid"]+=1
            if s["invalid"]>=3:
                s["status"]="invalid_proposals_review_required"
        else:
            s["invalid"]=0;row.update(action=a,status="accepted")
        self.save(s)
        return s

    def approval_request(self,s):
        row=s["trace"][-1]
        if s["status"]!="in_progress" or row["status"]!="accepted" or row["action"]["action"] not in ("execute","execute_batch"):
            raise ValueError("approval requires an accepted execution")
        if row["action"]["action"]=="execute_batch":
            return dict(decision=row["decision"],tasks=[deepcopy(s["tasks"][i]) for i in row["action"]["task_ids"]],
                proposal_sha256=fingerprint(row["action"]))
        t=s["tasks"][row["action"]["task_id"]]
        return dict(decision=row["decision"],task_id=t["id"],capability=t["capability"],
            objective=t["objective"],depends_on=deepcopy(t["depends_on"]),claim_ids=deepcopy(t["claim_ids"]),
            proposal_sha256=fingerprint(row["action"]))

    def review(self,state,approved):
        s=deepcopy(state);request=self.approval_request(s)
        row=s["trace"][-1]
        row["human_approval"]=dict(**request,approved=approved is True)
        if approved is not True:
            row["status"]="approval_denied";s["status"]="approval_denied_review_required"
            s["final"]=dict(reason="Human did not approve the proposed execution.",human_review_required=True)
        self.save(s)
        return s

    def apply(self,state):
        s=deepcopy(state)
        if s["status"]!="in_progress":
            return s
        row=s["trace"][-1]
        if row["status"]!="accepted":
            raise ValueError("execution requires gate acceptance")
        if self.expired():
            row["status"]="deadline_blocked";s["status"]="deadline_review_required";self.save(s);return s
        tasks=s["tasks"];reg=self.registry(s)
        # Revalidate immediately before mutation/side effects, including after a human pause.
        a=self.gate.check(row["action"],tasks,reg,s["executions"],s["counts"])
        kind=a["action"]
        if kind=="create":
            tid=f"T{len(tasks):03d}"
            tasks[tid]=dict(id=tid,index=len(tasks),capability=a["capability"],objective=a["objective"],
                depends_on=a["depends_on"],claim_ids=a["claim_ids"],status="pending",result=None,revision=0)
            row["task_id"]=tid
        elif kind=="revise":
            t=tasks[a["task_id"]]
            t.update(objective=a["objective"],depends_on=a["depends_on"],claim_ids=a["claim_ids"],revision=t["revision"]+1)
        elif kind=="cancel":
            tasks[a["task_id"]]["status"]="cancelled"
        elif kind=="escalate":
            s["status"]="escalated_review_required";s["final"]=dict(reason=a["rationale"])
        elif kind=="finish":
            s["final"]=dict(findings=[dict(**f,claim=reg.claims[f["claim_id"]]["claim"],semantic_status="unreviewed") for f in a["findings"]],
                uncertainties=a["uncertainties"],reason=a["rationale"],human_review_required=True)
            if "task_findings" in a:
                s["final"]["task_findings"]=[dict(**f,result_sha256=fingerprint(tasks[f["task_id"]]["result"]),semantic_status="unreviewed") for f in a["task_findings"]]
            s["status"]="finished_review_required"
        elif kind=="execute_batch":
            s=self.prepare_batch(s)
            if s["status"]=="in_progress":
                # Reference backend deliberately executes the same batch serially.
                return self.merge_batch(s,[self.local_worker(t,s["trace"][-1]["decision"]) for t in self.batch_tasks(s)])
            return s
        elif kind=="execute":
            t=tasks[a["task_id"]];cap=t["capability"]
            t["status"]="running";s["executions"]+=1;s["counts"][cap]=s["counts"].get(cap,0)+1
            row["status"]="executing";self.save(s)
            begin=self.clock()
            try:
                if cap in ("fundamentals","news"):
                    context=[dict(role=tasks[d]["capability"],report=json.dumps(tasks[d]["result"],ensure_ascii=False))
                             for d in t["depends_on"]]
                    if sum(len(r["report"]) for r in context)>60000:
                        raise ValueError("dependency context exceeds ceiling")
                    record=self.backend.execute(cap,self.event,t["objective"],context,t["id"])
                    if record["role"]!=cap or record["variant"]!="C":
                        raise ValueError("worker identity mismatch")
                    obs=self.ingest(reg,record,len(s["records"]))
                    s["records"].append(dict(task_id=t["id"],record=record))
                    t["result"]=dict(report=record["report"],observable=obs,
                        reported_usd=resource_cost(record,getattr(self.backend,"rates",None)))
                    if not obs["report_present"]:
                        raise ValueError("empty analyst report")
                elif cap in ("retrieve","stress","financial"):
                    t["result"]=self.local_result(t)
                elif cap=="verify":
                    t["result"]=dict(verifications=self.verifier.verify(reg,t["claim_ids"]))
                t["status"]="completed";row["status"]="completed"
            except BudgetExceeded:
                t["status"]="failed";row["status"]="budget_blocked";s["status"]="budget_review_required"
            except Exception:
                t["status"]="failed";row["status"]="task_failed"
                t["error"]="Capability failed; inspect durable trace and replan or escalate."
            finally:
                t["elapsed_seconds"]=max(0.,self.clock()-begin)
        s["registry"]=reg.snapshot()
        self.save(s)
        return s

    def ingest(self,reg,record,step):
        return reg.ingest(self.event,record,step)

    def local_result(self,t):
        if t["capability"]=="retrieve":
            return search_passages(self.verifier,t["objective"])
        if t["capability"]=="stress":
            return stress_scenarios(Config(exposure_bps=self.m.exposure_bps,lam=self.m.risk_aversion))
        if t["capability"]=="financial" and self.financial is not None:
            return deepcopy(self.financial)
        raise ValueError("not an authorised read-only capability")

    def prepare_batch(self,state):
        s=deepcopy(state);row=s["trace"][-1]
        if s["status"]!="in_progress" or row["status"]!="accepted":
            raise ValueError("batch requires accepted action")
        if self.expired():
            row["status"]="deadline_blocked";s["status"]="deadline_review_required";self.save(s);return s
        a=self.gate.check(row["action"],s["tasks"],self.registry(s),s["executions"],s["counts"])
        if a["action"]!="execute_batch":
            raise ValueError("not a batch")
        for tid in a["task_ids"]:
            t=s["tasks"][tid];t["status"]="running"
            cap=t["capability"];s["counts"][cap]=s["counts"].get(cap,0)+1
            s["executions"]+=1
        row["status"]="executing_batch"
        self.save(s)
        return s

    def batch_tasks(self,s):
        row=s["trace"][-1]
        if row["status"]!="executing_batch":
            raise ValueError("batch not authorised")
        return [deepcopy(s["tasks"][i]) for i in row["action"]["task_ids"]]

    def local_worker(self,t,decision):
        # No registry, budget, provider, task-state or checkpoint mutation.
        begin=time.monotonic()
        try:
            if t["status"]!="running" or t["capability"] not in self.available:
                raise ValueError("worker not authorised")
            result=self.local_result(t);status="completed"
        except Exception:
            result=None;status="failed"
        return dict(decision=decision,task_id=t["id"],status=status,result=result,
            elapsed_seconds=time.monotonic()-begin)

    def merge_batch(self,state,results):
        s=deepcopy(state);row=s["trace"][-1];expected=self.batch_tasks(s)
        selected=[r for r in results if r["decision"]==row["decision"]]
        by_id={r["task_id"]:r for r in selected}
        if len(by_id)!=len(selected) or set(by_id)!={t["id"] for t in expected}:
            raise ValueError("missing or duplicate batch results")
        for t in expected:
            r=by_id[t["id"]]
            if r["status"] not in ("completed","failed"):
                raise ValueError("invalid batch outcome")
            s["tasks"][t["id"]].update(status=r["status"],result=r["result"],elapsed_seconds=r["elapsed_seconds"])
        row["status"]="completed" if all(r["status"]=="completed" for r in selected) else "task_failed"
        row["batch_task_ids"]=[t["id"] for t in expected]
        self.save(s)
        return s

def reference(runtime):
    s=runtime.initial();runtime.save(s)
    while s["status"]=="in_progress":
        s=runtime.propose(s)
        if s["status"]!="in_progress":
            break
        s=runtime.validate(s)
        if s["status"]=="in_progress" and s["trace"][-1]["status"]=="accepted":
            s=runtime.apply(s)
    runtime.save(s)
    return runtime.snapshot(s)
