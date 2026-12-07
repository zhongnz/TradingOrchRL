"""Small policy adapters for the existing resource-aware runtime.

Do not map synthetic policy weights or state features into the native graph.
All proposals still pass the independent compiler and resource gate.
"""
from ..resource_runtime import ResourceRuntime

def wave(caps,objective):
    return dict(action="plan",rationale="Predetermined research wave; no adaptive selection.",
                tasks=[dict(key="t"+str(i),capability=cap,objective=objective,
                            depends_on=[] if i==0 else ["t"+str(i-1)],claim_ids=[])
                       for i,cap in enumerate(caps)])

class FixedRuntime(ResourceRuntime):
    """Same gates and automatic assurance; no discretionary replanning."""
    def admissible(self,s):
        a=super().admissible(s)
        if s["tasks"] and "plan" in a["actions"]:
            a["actions"].remove("plan")
        return a

class FixedSupervisor:
    kind="fixed_wave_common_synthesis"
    def __init__(self,delegate,profile,financial):
        self.delegate=delegate;self.profile=profile;self.financial=financial
    def propose(self,v):
        a=v["admissible"]
        if "plan" in a["actions"] and not v["tasks"]:
            caps=["retrieve","fundamentals"]
            if self.profile=="position_risk":
                caps.append("stress")
            elif self.financial:
                caps.append("financial")
            if any(c not in a["capabilities"] for c in caps) or len(caps)>a["max_wave_tasks"]:
                return dict(action="escalate",rationale="Fixed schedule does not fit current permissions or slots.")
            return wave(caps,v["mandate"]["objective"])
        if "finish" in a["actions"]:
            # Same native synthesis model/prompt as the adaptive policy.
            return self.delegate.propose(v)
        return dict(action="escalate",rationale="Fixed schedule cannot satisfy completion requirements.")

class FixtureSupervisor:
    """Scripted smoke demonstration, explicitly not a learned or LLM policy."""
    kind="scripted_fixture"
    def propose(self,v):
        a=v["admissible"]
        if "finish" in a["actions"]:
            return dict(action="finish",rationale="Scripted fixture review.",
                        findings=[dict(claim_id=c["claim_id"],comment="Invented fixture claim; not financial advice.") for c in v["claims"][:10]],
                        task_findings=[dict(task_id=t["task_id"],comment="Inspect this local fixture result.") for t in a["evidence_references"]["task_ids"]],
                        uncertainties=["Synthetic source and assumptions; no semantic validation."])
        if "plan" in a["actions"]:
            caps=a["capabilities"]
            done={t["capability"] for t in v["tasks"] if t["status"]=="completed"}
            for cap in a["resource_envelope"]["reserved_capabilities"]:
                if cap in caps:
                    return wave([cap],v["mandate"]["objective"])
            for cap in ("fundamentals","retrieve","stress","news"):
                if cap in caps and cap not in done:
                    return wave([cap],v["mandate"]["objective"])
        return dict(action="escalate",rationale="Fixture has no further useful authorised task.")
