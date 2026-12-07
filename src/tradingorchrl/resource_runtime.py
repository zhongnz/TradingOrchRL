"""Resource-aware opt-in plan policy. No semantic truth labels or paid concurrency."""
from copy import deepcopy
import json

from .orchestrator import Gate,CAPABILITIES,text
from .plan_runtime import PlanRuntime,PlanSupervisor,PROMPT

VERSION="resource_plan_v1"
PROMPT_RESOURCE=PROMPT.replace("cite local completed","cite completed").replace("cite local completed","cite completed")+"""
Use the response schema supplied by the provider. All top-level fields are
required; use empty arrays for fields irrelevant to the action. Use the short
claim IDs from admissible.unverified_claim_ids and claims, not guessed IDs.
For final findings use only the exact IDs in admissible.evidence_references:
findings use claim IDs and task_findings use completed task IDs, including
analyst tasks. Analyst-task references are unreviewed report commentary,
not independent evidence. The resource envelope reserves capacity for outstanding required deliverables.
Verification for accounting/risk is automatically scheduled when necessary
and feasible; do not spend its reserved slot on discretionary research.
When no plan or finish is admissible, escalate; existing results are retained.
Never imply that automatic provenance checks validate financial semantics.
"""

def obj(properties):
    return dict(type="object",properties=properties,required=list(properties),additionalProperties=False)
S={"type":"string"}
def arr(item):
    return dict(type="array",items=item)
SCHEMA=obj(dict(action=dict(type="string",enum=["plan","finish","escalate"]),rationale=S,
    tasks=arr(obj(dict(key=S,capability=dict(type="string",enum=list(CAPABILITIES)),objective=S,
                       depends_on=arr(S),claim_ids=arr(S)))),
    findings=arr(obj(dict(claim_id=S,comment=S))),
    task_findings=arr(obj(dict(task_id=S,comment=S))),uncertainties=arr(S)))
RESPONSE_FORMAT=dict(type="json_schema",json_schema=dict(name="research_director",strict=True,schema=SCHEMA))

class ResourceSupervisor(PlanSupervisor):
    kind="llm_resource_plan"
    def propose(self,view):
        payload=json.dumps(view,ensure_ascii=False,allow_nan=False)
        if len(payload)>160000:
            raise ValueError("planner context ceiling")
        ticket=self.budget.reserve(dict(role="supervisor",decision=view["decision_number"],policy=VERSION))
        reply=self.llm.invoke([("system",PROMPT_RESOURCE),("human",payload)])
        self.budget.finish(ticket,getattr(reply,"usage_metadata",None))
        return reply.content

class ReferenceGate(Gate):
    """Extend only the synthesis reference contract, not execution authority."""
    def check(self,raw,tasks,registry,executions,counts):
        if not isinstance(raw,dict) or raw.get("action")!="finish" or "task_findings" not in raw:
            return super().check(raw,tasks,registry,executions,counts)
        a=deepcopy(raw);refs=a.pop("task_findings")
        out=super().check(a,tasks,registry,executions,counts)
        if not isinstance(refs,list) or len(refs)>12:
            raise ValueError("invalid task findings")
        seen=set()
        for f in refs:
            if not isinstance(f,dict) or set(f)!={"task_id","comment"}:
                raise ValueError("invalid task finding")
            tid=text(f["task_id"],"task ID",32)
            if tid in seen or tid not in tasks or tasks[tid]["status"]!="completed" or tasks[tid].get("result") is None:
                raise ValueError("task finding requires unique completed task with result")
            seen.add(tid);f["task_id"]=tid;f["comment"]=text(f["comment"],"comment",2000)
        out["task_findings"]=refs
        return out

class ResourceRuntime(PlanRuntime):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.gate=ReferenceGate(self.m,self.available)

    def aliases(self,s):
        # Registry insertion order is stable; aliases never replace canonical audit IDs.
        return {f"C{i+1:03d}":c["claim_id"] for i,c in enumerate(s["registry"]["claims"])}

    def envelope(self,s,wave=()):
        q=self.quality(s);caps=[t["capability"] for t in wave]
        remaining=min(self.m.max_tasks-len(s["tasks"]),self.m.max_executions-s["executions"])
        counts=dict(s["counts"])
        for cap in caps:
            counts[cap]=counts.get(cap,0)+1
        def possible(cap):
            return cap in self.available and counts.get(cap,0)<CAPABILITIES[cap]["limit"]
        # Optimistic lower bound on still-needed task slots, conditional on proposed
        # tasks succeeding. Does not guarantee data availability, latency or cost.
        needed=[];impossible=[]
        def require(cap):
            if cap in needed:
                return
            if possible(cap):
                needed.append(cap)
            else:
                impossible.append(cap)
        analyst=bool(set(caps)&{"fundamentals","news"})
        financial=bool(q["financial_task_ids"]) or "financial" in caps
        evidence=bool(q["quotation_matched_claim_ids"]) or financial or analyst
        if self.profile=="accounting" and "financial" in self.available and not financial:
            require("financial");evidence=True
        if not evidence and self.profile!="general":
            if possible("financial"):
                require("financial")
            elif possible("fundamentals"):
                require("fundamentals");analyst=True
            elif possible("news"):
                require("news");analyst=True
            else:
                impossible.append("financial_evidence")
        elif self.profile=="general" and not (evidence or q["retrieval_task_ids"] or "retrieve" in caps):
            if possible("retrieve"):
                require("retrieve")
            else:
                impossible.append("primary_evidence")
        if self.profile=="position_risk" and not q["stress_task_ids"] and "stress" not in caps:
            require("stress")
        verify_needed=(self.profile in ("accounting","position_risk") and
            (bool(s["registry"]["claims"]) or analyst) and not q["provenance_checked_claim_ids"] and "verify" not in caps)
        if verify_needed:
            require("verify")
        if self.profile=="accounting" and not (q["retrieval_task_ids"] or q["provenance_checked_claim_ids"] or
                "retrieve" in caps or "verify" in caps or verify_needed):
            require("retrieve")
        return dict(remaining_slots=remaining-len(caps),reserved_capabilities=needed,
            reserved_slots=len(needed),discretionary_slots=max(0,remaining-len(caps)-len(needed)),
            infeasible_capabilities=impossible,feasible=not impossible and remaining-len(caps)>=len(needed))

    def admissible(self,s):
        a=super().admissible(s)
        aliases=self.aliases(s);reverse={v:k for k,v in aliases.items()}
        a["unverified_claim_ids"]=[reverse[x] for x in a["unverified_claim_ids"]]
        a["resource_envelope"]=self.envelope(s)
        if a["max_wave_tasks"]==0:
            a["capabilities"]={};a["unverified_claim_ids"]=[]
        a["evidence_references"]=dict(claim_ids=list(aliases),
            task_ids=[dict(task_id=t["id"],capability=t["capability"],
                           evidence_class="unreviewed_analyst_report" if t["capability"] in ("fundamentals","news") else "local_result_not_semantic_verdict")
                      for t in s["tasks"].values() if t["status"]=="completed" and t.get("result") is not None])
        if not a["resource_envelope"]["feasible"] and "plan" in a["actions"]:
            a["actions"].remove("plan")
        return a

    def view(self,s):
        v=super().view(s);rev={x:k for k,x in self.aliases(s).items()}
        for c in v["claims"]:
            c["claim_id"]=rev[c["claim_id"]]
        for key in ("quotation_matched_claim_ids","provenance_checked_claim_ids","unquoted_claim_ids"):
            v["quality"][key]=[rev[x] for x in v["quality"][key]]
        for t in v["tasks"]:
            r=t.get("result")
            if not r:
                continue
            if t["capability"]=="retrieve":
                r["passages"]=[dict(source_id=p["source_id"],start=p["start"],end=p["end"],excerpt=p["excerpt"][:500]) for p in r["passages"][:3]]
            elif t["capability"]=="verify":
                t["result"]=dict(checks=[dict(claim_id=rev[x["claim_id"]],semantic_status="unreviewed",
                   citation_statuses=[q["current_quote_status"] for q in x["citation_checks"]],
                   candidate_excerpt_count=len(x["candidate_excerpts"])) for x in r["verifications"]])
            elif t["capability"]=="financial":
                t["result"]=dict(status=r["status"],calculations=r["calculations"],note=r["note"])
        return v

    def compile(self,s,raw):
        if isinstance(raw,str):
            raw=json.loads(raw)
        if not isinstance(raw,dict):
            raise ValueError("invalid proposal")
        a=deepcopy(raw);kind=a.get("action")
        # Provider schema uses a fixed envelope. Reject contradictory nonempty fields.
        if set(a)==set(SCHEMA["properties"]):
            unused={"plan":("findings","task_findings","uncertainties"),"finish":("tasks",),
                    "escalate":("tasks","findings","task_findings","uncertainties")}.get(kind,())
            for k in unused:
                if a.pop(k)!=[]:
                    raise ValueError("irrelevant fields must be empty")
        aliases=self.aliases(s);known=set(aliases.values())
        def canonical(cid):
            if isinstance(cid,str) and cid in aliases:
                return aliases[cid]
            if isinstance(cid,str) and cid in known:
                return cid
            raise ValueError("unknown evidence claim ID")
        if kind=="plan":
            for t in a.get("tasks",[]):
                if isinstance(t,dict) and isinstance(t.get("claim_ids"),list):
                    t["claim_ids"]=[canonical(x) for x in t["claim_ids"]]
        elif kind=="finish":
            for f in a.get("findings",[]):
                if isinstance(f,dict) and "claim_id" in f:
                    f["claim_id"]=canonical(f["claim_id"])
        compiled=super().compile(s,a)
        if kind=="plan":
            env=self.envelope(s,compiled["tasks"])
            if not env["feasible"]:
                raise ValueError("wave consumes reserved deliverable capacity: "+json.dumps(env,sort_keys=True))
        return compiled

    def automatic_assurance(self,state):
        s=deepcopy(state)
        if s["status"]!="in_progress" or self.expired() or self.profile not in ("accounting","position_risk"):
            return s
        q=self.quality(s)
        if q["provenance_checked_claim_ids"] or not s["registry"]["claims"]:
            return s
        if "verify" not in self.available or s["counts"].get("verify",0)>=CAPABILITIES["verify"]["limit"]:
            return s
        if min(self.m.max_tasks-len(s["tasks"]),self.m.max_executions-s["executions"])<=0:
            return s
        ids=self.registry(s).targets(5)
        if not ids:
            return s
        s=self.internal(s,dict(action="create",capability="verify",objective="Required targeted provenance inspection; not semantic validation.",
                  depends_on=[],claim_ids=ids,rationale="Reserved automatic assurance deliverable."))
        if s["status"]=="in_progress":
            tid=f"T{len(s['tasks'])-1:03d}"
            s=self.internal(s,dict(action="execute",task_id=tid,rationale="Execute reserved automatic assurance task."))
        return s

    def ask(self,state):
        s=self.automatic_assurance(state)
        if s["status"]!="in_progress":
            return s
        if self.admissible(s)["actions"]==["escalate"]:
            s["status"]="resource_infeasible_review_required"
            self.save(s);return s
        return super().ask(s)

    def snapshot(self,s):
        out=super().snapshot(s)
        out.update(kind=VERSION,policy="resource",resource_envelope=self.envelope(s))
        if out["final"] and out["status"]=="finished_review_required":
            for f in out["final"].get("task_findings",[]):
                cap=s["tasks"][f["task_id"]]["capability"]
                f["evidence_class"]="unreviewed_analyst_report" if cap in ("fundamentals","news") else "local_result_not_semantic_verdict"
        if out["status"] not in ("in_progress","finished_review_required"):
            # Preserve usable results without inventing synthesis or upgrading terminal status.
            q=out["quality"]
            out["partial_assessment"]=dict(status="partial_unreviewed",terminal_reason=out["status"],
                completed_tasks=[dict(task_id=t["id"],capability=t["capability"],result=t["result"]) for t in out["tasks"]
                                 if t["status"]=="completed" and t.get("result") is not None],
                claims=deepcopy(out["registry"]["claims"]),completion_gaps=q["completion_gaps"],
                uncertainties=["No independent semantic validation or complete prose coverage.",
                               "Incomplete investigation or synthesis; not a completed assessment."],
                human_review_required=True)
        return out
