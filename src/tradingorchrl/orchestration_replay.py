"""Offline replay of archived rejected proposals against both plan compilers.

No LLM or worker invocation, no private labels. State reconstruction is
limited to accepted sequential create/execute/cancel traces from v0.4.1.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from .branching import load_development
from .financial_capability import load_financial
from .orchestrator import Mandate,OfflineBackend
from .plan_runtime import PlanRuntime
from .resource_runtime import ResourceRuntime
from .pilot_run import fingerprint
from .channels import read

class NoCalls:
    kind="offline_replay"
    def propose(self,view):
        raise RuntimeError("offline compiler replay must not call supervisor")

def reconstruct(rt,archive,decision):
    s=rt.initial()
    s["plans"]=deepcopy(archive["plans"][:decision])
    terminal={t["id"]:t for t in archive["tasks"]}
    records={r["task_id"]:r["record"] for r in archive["analyst_records"]}
    reg=rt.registry(s)
    for row in archive["trace"]:
        if row["plan_decision"]>=decision:
            break
        a=row["action"];kind=a["action"]
        if kind=="create":
            tid=row["task_id"];t=deepcopy(terminal[tid])
            if t["revision"] or t["capability"]!=a["capability"] or t["objective"]!=a["objective"] or t["depends_on"]!=a["depends_on"] or t["claim_ids"]!=a["claim_ids"]:
                raise ValueError("unsupported changed archived task")
            t.update(status="pending",result=None)
            s["tasks"][tid]=t
        elif kind=="execute":
            tid=a["task_id"];t=deepcopy(terminal[tid])
            if row["status"]!="completed" or t["status"]!="completed":
                raise ValueError("replay requires completed execution")
            s["tasks"][tid]=t;cap=t["capability"]
            s["counts"][cap]=s["counts"].get(cap,0)+1;s["executions"]+=1
            if cap in ("fundamentals","news"):
                record=records[tid]
                rt.ingest(reg,record,len(s["records"]))
                s["records"].append(dict(task_id=tid,record=record))
            elif cap=="verify":
                for v in t["result"]["verifications"]:
                    reg.verifications.append(deepcopy(v))
                    reg.claims[v["claim_id"]]["verification_ids"].append(v["verification_id"])
        elif kind=="cancel":
            s["tasks"][a["task_id"]]["status"]="cancelled"
        else:
            raise ValueError("unsupported archived action")
        s["trace"].append(deepcopy(row))
    s["registry"]=reg.snapshot()
    return s

def verdict(rt,s,raw):
    try:
        rt.compile(s,raw)
    except (ValueError,TypeError,KeyError) as err:
        return dict(accepted=False,error=str(err))
    return dict(accepted=True,error=None)

def audit(event,financial,root,*,allow_assumed=False):
    root=Path(root);plan=read(root/"run_plan.json");summary=read(root/"summary.json")
    if plan["policy"]!="plan" or plan["event_sha256"]!=fingerprint(event.to_dict()) or plan["financial_sha256"]!=fingerprint(financial):
        raise ValueError("original plan archive/event/mapping required")
    if summary["plan_sha256"]!=fingerprint(plan):
        raise ValueError("plan fingerprint mismatch")
    results=[]
    for case in plan["cases"]:
        cid=case["case_id"];a=read(root/cid/"orchestration.json")
        sm=next(x for x in summary["results"] if x["case_id"]==cid)
        if a["event_sha256"]!=plan["event_sha256"] or fingerprint(a["trace"])!=sm["trace_sha256"] or fingerprint(a["plans"])!=sm["plan_trace_sha256"]:
            raise ValueError("archive fingerprint mismatch")
        args=(event,Mandate(**case["mandate"]),NoCalls(),OfflineBackend())
        old=PlanRuntime(*args,profile=cid,financial=financial,allow_assumed=allow_assumed)
        new=ResourceRuntime(*args,profile=cid,financial=financial,allow_assumed=allow_assumed)
        terminal=reconstruct(old,a,len(a["plans"]))
        if terminal["registry"]!=a["registry"] or terminal["counts"]!=a["capability_counts"]:
            raise ValueError("reconstructed terminal state mismatch")
        for row in a["plans"]:
            i=row["decision"];s=reconstruct(old,a,i)
            prior=verdict(old,s,row["proposal"]);revised=verdict(new,s,row["proposal"])
            expected=row["status"]=="accepted"
            if prior["accepted"]!=expected or (not expected and prior["error"]!=row["error"]):
                raise ValueError("baseline rejection not reproduced")
            results.append(dict(case_id=cid,decision=i,action=json.loads(row["proposal"])["action"] if isinstance(row["proposal"],str) else row["proposal"]["action"],
                original=prior,revised=revised,original_status=row["status"],
                envelope=new.envelope(s)))
    return dict(kind="offline_compiler_replay_v1",event_id=event.event_id,archive_plan_sha256=fingerprint(plan),
        proposals=len(results),original_rejections=sum(not r["original"]["accepted"] for r in results),
        original_rejections_now_accepted=sum(not r["original"]["accepted"] and r["revised"]["accepted"] for r in results),
        previously_accepted_now_blocked=sum(r["original"]["accepted"] and not r["revised"]["accepted"] for r in results),
        results=results,note="Counterfactual compiler decisions on original historical states, not execution, regenerated synthesis, financial validation or a full alternative trajectory.")

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("split","event-id","financial-mappings","archive"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--allow-assumed-availability",action="store_true")
    a=p.parse_args();_,events=load_development(a.split,a.allow_assumed_availability)
    event=next(e for e in events if e.event_id==a.event_id)
    print(json.dumps(audit(event,load_financial(event,a.split,a.financial_mappings),a.archive,
        allow_assumed=a.allow_assumed_availability),indent=2))
