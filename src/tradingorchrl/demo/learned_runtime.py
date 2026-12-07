"""Bridge shared empirical observation encoding to the existing governed graph."""
from copy import deepcopy
import json
import numpy as np

from ..empirical_state import encode
from ..hybrid import Ops
from ..orchestrator import NativeBackend,OfflineBackend
from ..resource_runtime import ResourceRuntime
from .policy_adapter import wave
from .native_learning import ACTIONS

class MatchedNativeBackend(NativeBackend):
    """Same variant-C worker prompt and raw prior-report contract as donor data."""
    kind="native_frozen_matched_variant_c"
    def execute(self,role,event,objective,context,task_id):
        self.native.run_key=task_id
        prior=[dict(role=r["role"],report=json.loads(r["report"])["report"]) for r in context]
        return self.native.run(role,event,prior,variant="C")

class MeasuredFixtureBackend(OfflineBackend):
    """Invented resource observations, explicitly labelled synthetic."""
    kind="synthetic_measured_fixture"
    rates=("1","1")
    def execute(self,*a,**kw):
        r=super().execute(*a,**kw)
        r["usage"]=[dict(input_tokens=10000,output_tokens=0)]
        r["latency_seconds"]=10.
        return r

def worker_wave(role,prior):
    p=wave([role],"Investigate the frozen earnings evidence using the pinned variant-C research protocol.")
    p["rationale"]="Learned research allocation; independently validate this acquisition."
    p["tasks"][0]["depends_on"]=list(prior)
    return p

class LearnedRuntime(ResourceRuntime):
    """Additional policy mask; the existing compiler and scheduler remain authoritative."""
    def view(self,s):
        v=super().view(s)
        workers=[t for t in s["tasks"].values() if t["capability"] in ACTIONS[:2]]
        completed=[t["id"] for t in workers if t["status"]=="completed"]
        bridge=dict(options=[],observation=None,prior_tasks=completed,reason=None)
        # Stress is a mandatory deterministic deliverable, not an RL action.
        if self.profile=="position_risk" and not v["quality"]["stress_task_ids"]:
            p=wave(["stress"],"Calculate hypothetical exposure stress under mandate assumptions.")
            p["rationale"]="Mandatory deterministic stress deliverable, outside learned action space."
            try:self.compile(s,p)
            except (ValueError,TypeError,KeyError):bridge["reason"]="Mandatory stress not feasible."
            else:bridge["mandatory"]=p
        elif len(completed)!=len(workers) or len(s["records"])!=len(completed):
            bridge["reason"]="Worker failed or missing observation; escalate without imputation."
        else:
            records=[r["record"] for r in s["records"]]
            try:
                o=Ops.from_record(encode(self.event,records,self.backend.rates))
            except (ValueError,TypeError,KeyError):
                bridge["reason"]="Unknown or incompatible resource observations; no learned continuation."
            else:
                bridge["observation"]=dict(o.__dict__)
                supported=self.supervisor.environment.actions(o)
                for role in supported:
                    if role=="stop":
                        bridge["options"].append(role);continue
                    try:self.compile(s,worker_wave(role,completed))
                    except (ValueError,TypeError,KeyError):continue
                    bridge["options"].append(role)
                if not bridge["options"]:bridge["reason"]="No supported and authorised learned action."
        v["learned_bridge"]=bridge
        return v

    def ask(self,state):
        # Parent may carry out automatic assurance before asking the policy.
        self.supervisor.last_decision=None
        count=len(state["plans"])
        s=super().ask(state)
        if len(s["plans"])>count and self.supervisor.last_decision is not None:
            s["plans"][-1]["learned_decision"]=deepcopy(self.supervisor.last_decision)
            self.save(s)
        return s

class LearnedSupervisor:
    """Samples the trained policy; LLM only synthesises once STOP is selected."""
    def __init__(self,environment,policy,artifact,delegate,seed=42):
        self.environment=environment;self.policy=policy;self.artifact=artifact;self.delegate=delegate
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,99]))
        self.last_decision=None
        self.kind="learned_operational_rsrl" if environment.spec.lam else "learned_operational_rl"

    def choose_action(self,o,options,v):
        _,ids,p=self.policy.distribution(o,options)
        chosen=ACTIONS[ids[int(self.rng.choice(len(ids),p=p))]]
        return dict(origin="trained_policy",probabilities={ACTIONS[i]:float(w) for i,w in zip(ids,p)},action=chosen)

    def propose(self,v):
        b=v["learned_bridge"]
        if b.get("mandatory"):
            self.last_decision=dict(origin="deterministic_mandatory",action="stress")
            return b["mandatory"]
        options=b["options"]
        if not options:
            self.last_decision=dict(origin="independent_mask",action="escalate",reason=b["reason"])
            return dict(action="escalate",rationale=b["reason"] or "No supported acquisition.")
        o=Ops(**b["observation"]).validate()
        decision=self.choose_action(o,options,v)
        chosen=decision["action"]
        self.last_decision=dict(decision,observation=b["observation"],allowed=list(options))
        if chosen not in options:
            return dict(action="escalate",rationale="Controller selected no valid supported action; review required.")
        if chosen!="stop":
            p=worker_wave(chosen,b["prior_tasks"])
            p["rationale"]="Research allocation from "+self.last_decision["origin"]+"; independently validate acquisition."
            return p
        if "finish" not in v["admissible"]["actions"]:
            return dict(action="escalate",rationale="Controller STOP selected; independent completion requirements remain unmet.")
        # Never let the synthesis LLM choose another acquisition. The same
        # final synthesis model is reused, with only finish/escalate allowed.
        view=deepcopy(v);view["admissible"]["actions"]=["finish","escalate"]
        view["admissible"]["capabilities"]={};view["admissible"]["max_wave_tasks"]=0
        view["learned_stop_facts"]=dict(analyst_count=o.steps,analyst_horizon=self.environment.spec.max_workers,
            remaining_task_slots=v["admissible"]["resource_envelope"]["remaining_slots"],
            allowed_before_stop=list(options),note="Do not confuse analyst horizon with task capacity. Quotation/provenance inspection is not semantic validation. Do not assert financial correctness or recommend trading.")
        raw=self.delegate.propose(view)
        a=json.loads(raw) if isinstance(raw,str) else raw
        if not isinstance(a,dict) or a.get("action") not in ("finish","escalate"):
            return dict(action="escalate",rationale="Final synthesis did not honour the learned stop boundary.")
        if a["action"]=="finish":
            a=deepcopy(a)
            why="Controller STOP selected among supported options." if len(options)>1 else "STOP was the only supported controller action."
            a["rationale"]=why+" Analyst invocations: "+str(o.steps)+"/"+str(self.environment.spec.max_workers)+". Remaining task slots: "+str(v["admissible"]["resource_envelope"]["remaining_slots"])+". Mechanical deliverables met; financial semantics require human review."
            for finding in a.get("task_findings",[]):
                task=next((t for t in v["tasks"] if t["id"]==finding["task_id"]),None)
                if task and task["capability"]=="stress" and task.get("result"):
                    rows=task["result"]["results"]
                    finding["comment"]="Hypothetical unconditioned time-zero scenarios only: "+"; ".join(r["decision"]+": mean net P&L "+format(r["metrics"]["mean_net_pnl_bps"],".4g")+" NAV bps, ES "+format(r["metrics"]["es_bps"],".4g")+" NAV bps" for r in rows)+". Not an estimated outcome or trading recommendation."
                elif task and task["capability"]=="verify":
                    finding["comment"]="Targeted provenance inspection completed. This does not establish financial correctness or semantic entailment."
        return a
