"""Matched four-policy native decision protocol, separate from legacy free-form LLM."""
import json
from dataclasses import asdict
from .learned_runtime import LearnedSupervisor

PROTOCOL="matched_variant_c_two_worker_v1"
POLICIES=("fixed","adaptive","rl","rsrl")
SELECT_PROMPT=("Select exactly one authorised next acquisition or stop. You control research allocation, "
               "not financial analysis or trading. Use the observable mechanical evidence, costs, "
               "remaining worker horizon and stipulated risk assumptions. Do not interpret quotation "
               "matches as semantic correctness. Choose only an action in allowed. No new tasks or arguments.")
SELECT_SCHEMA={"type":"json_schema","json_schema":{"name":"matched_acquisition","strict":True,
    "schema":{"type":"object","properties":{"action":{"type":"string","enum":["fundamentals","news","stop"]},
    "rationale":{"type":"string"}},"required":["action","rationale"],"additionalProperties":False}}}

class Selector:
    def __init__(self,llm,budget):
        self.llm=llm;self.budget=budget
    def choose(self,observation,options,spec,decision):
        payload=dict(observation=observation,allowed=list(options),scenario=asdict(spec))
        ticket=self.budget.reserve(dict(role="supervisor",decision=decision,policy=PROTOCOL,stage="acquisition"))
        reply=self.llm.invoke([("system",SELECT_PROMPT),("human",json.dumps(payload,allow_nan=False))])
        self.budget.finish(ticket,getattr(reply,"usage_metadata",None))
        try:
            a=json.loads(reply.content)
            if not isinstance(a,dict) or set(a)!={"action","rationale"} or a["action"] not in options or not isinstance(a["rationale"],str) or len(a["rationale"])>2000:
                raise ValueError("invalid constrained selection")
        except (ValueError,TypeError,KeyError):
            return dict(origin="llm_selector_invalid",action="escalate",reason="Invalid selection; no retries.")
        return dict(origin="llm_selector",**a)

class MatchedSupervisor(LearnedSupervisor):
    """Fixed and constrained LLM share the exact same runtime and synthesis."""
    def __init__(self,environment,delegate,policy,selector=None):
        super().__init__(environment,None,None,delegate)
        if policy not in ("fixed","adaptive"):raise ValueError("unsupported matched controller")
        self.selector=selector;self.mode=policy
        self.kind="matched_fixed" if policy=="fixed" else "matched_llm" if selector else "matched_scripted_fixture"

    def choose_action(self,o,options,v):
        if len(options)==1:
            return dict(origin="single_admissible_action",action=options[0])
        if self.mode=="fixed":
            desired="fundamentals" if o.steps==0 else "news" if o.steps==1 else "stop"
            chosen=desired if desired in options else "stop" if "stop" in options else options[0]
            return dict(origin="fixed_schedule",action=chosen)
        if self.selector:
            return self.selector.choose(dict(o.__dict__),options,self.environment.spec,v["decision_number"])
        # Explicitly scripted offline fixture, not a surrogate paid LLM result.
        chosen="stop" if o.quoted>=self.environment.spec.quote_target and "stop" in options else "news" if "news" in options else options[0]
        return dict(origin="scripted_fixture",action=chosen)
