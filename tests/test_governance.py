import json
from types import SimpleNamespace
from pathlib import Path
from tradingorchrl.evidence import Event,Source,digest
from tradingorchrl.governance import capability_registry,required_sources,masked_factory,coverage_metrics
from tradingorchrl.controlled_experiment import schedule,run_trials
from tradingorchrl.tradingagents_adapter import SnapshotTools

TOOLS=("get_news","get_global_news")
def factory(llm):
    def node():
        return TOOLS
    return node

def event():
    s=Source("S","sec:one","https://www.sec.gov/x","Revenue rose.",
        "2025-01-01T00:00:00Z","2025-01-01T00:00:00Z","2025-02-01T00:00:00Z",
        digest("Revenue rose."),"documented",("get_news",))
    return Event("E","AAPL","320193","2025-01-02T00:00:00Z",500,(s,))

def test_masked_native_factory_does_not_mutate_upstream():
    assert masked_factory(factory,("get_news",))(None)()==("get_news",)
    assert factory(None)()==TOOLS

def test_registry_and_blocked_dispatch():
    e=event()
    registry=capability_registry(e,TOOLS)
    assert registry=={"get_global_news":[],"get_news":["S"]}
    assert required_sources(e,registry)==["S"]
    t=SnapshotTools(e)
    assert not json.loads(t.dispatch("get_global_news",{},{"get_news"},mask=True))["sources"]
    assert t.calls[-1]["status"]=="blocked"

def record(served=()):
    return dict(report="report",claims=[],claim_parse_status="parsed",calls=[],
                evidence=dict(eligible_source_ids=["S"],served_source_ids=list(served)))

def test_empty_claims_do_not_imply_accuracy():
    m=coverage_metrics(record(),["S"])
    assert m["investigation_status"]=="incomplete"
    assert m["factual_accuracy"] is None
    assert coverage_metrics(record(["S"]),["S"])["investigation_status"]=="retrieval_complete"
    assert coverage_metrics(record(),[])["investigation_status"]=="incomplete"

def test_randomised_schedule_and_resume(tmp_path):
    e=event()
    trials=schedule([e],"news",5,42)
    assert trials==schedule([e],"news",5,42)
    assert len(trials)==20
    for i in range(0,20,4):
        assert {t["variant"] for t in trials[i:i+4]}==set("ABCD")
    class Worker:
        calls=0
        def run(self,role,event,variant):
            self.calls+=1
            r=record()
            return dict(**r,variant=variant,role=role,metrics=coverage_metrics(r,["S"]),usage=[])
    w=Worker()
    summary=run_trials([e],w,tmp_path,trials)
    assert len(summary)==4 and w.calls==20
    assert len(json.loads((tmp_path/"prose_review_queue.json").read_text()))==20
    assert run_trials([e],w,tmp_path,trials)==summary
    assert w.calls==20


def test_native_controlled_variants_scripted(monkeypatch):
    # Exercise the adapter's actual control loop without a provider or upstream
    # dependency. The factory uses the same TOOLS global contract as the pin.
    import sys
    from types import ModuleType,SimpleNamespace
    import tradingorchrl.tradingagents_adapter as adapter
    class Message:
        def __init__(self,content="",**kw):
            self.content=content
            self.__dict__.update(kw)
    messages=ModuleType("langchain_core.messages")
    messages.HumanMessage=messages.ToolMessage=Message
    turn=ModuleType("tradingagents.agents.analysts.turn")
    turn.WRAP_UP="wrap up"
    monkeypatch.setitem(sys.modules,"langchain_core.messages",messages)
    monkeypatch.setitem(sys.modules,"tradingagents.agents.analysts.turn",turn)
    module=ModuleType("fake_native_news")
    module.TOOLS=tuple(SimpleNamespace(name=n) for n in TOOLS)
    exec("def create_news_analyst(llm):\n    def node(state):\n        return llm(state,TOOLS)\n    return node",module.__dict__)
    monkeypatch.setattr(adapter,"import_module",lambda name:module)
    monkeypatch.setattr(adapter,"check_pin",lambda:None)
    def scripted(actions):
        seen=[]
        def llm(state,tools):
            seen.append((tuple(t.name for t in tools),[m.content for m in state["messages"]]))
            choice=actions[len(seen)-1]
            if choice is None:
                reply=Message('{"claims":[]}',tool_calls=[],usage_metadata={"input_tokens":10,"output_tokens":5})
                return {"messages":[reply],"news_report":reply.content}
            reply=Message("",tool_calls=[dict(name=choice,args={},id="call")],
                          usage_metadata={"input_tokens":10,"output_tokens":5})
            return {"messages":[reply],"news_report":""}
        return llm,seen
    llm,seen=scripted([None])
    a=adapter.NativeAnalyst(llm,"scripted").run("news",event(),variant="A")
    assert len(seen)==1 and seen[0][0]==TOOLS
    assert "Corporate-event investigation mandate" not in seen[0][1][0]
    assert a["metrics"]["investigation_status"]=="incomplete"
    llm,seen=scripted([None])
    adapter.NativeAnalyst(llm,"scripted").run("news",event(),variant="B")
    assert seen[0][0]==TOOLS and "Corporate-event investigation mandate" in seen[0][1][0]
    llm,seen=scripted(["get_global_news",None])
    c=adapter.NativeAnalyst(llm,"scripted").run("news",event(),variant="C")
    assert seen[0][0]==("get_news",)
    assert c["metrics"]["blocked_calls"]==1
    assert c["governance"]["gate_events"]==[]
    llm,seen=scripted([None,"get_news",None])
    d=adapter.NativeAnalyst(llm,"scripted").run("news",event(),variant="D")
    assert len(seen)==3 and all(names==("get_news",) for names,_ in seen)
    assert any("Completion gate:" in m for m in seen[1][1])
    assert d["governance"]["accepted_by_gate"]
    assert d["metrics"]["primary_retrieval_complete"]
    assert d["metrics"]["factual_accuracy"] is None
    llm,seen=scripted([None,None])
    d=adapter.NativeAnalyst(llm,"scripted").run("news",event(),variant="D")
    assert len(seen)==2 and not d["governance"]["accepted_by_gate"]
    assert d["metrics"]["investigation_status"]=="incomplete"
    assert tuple(t.name for t in module.TOOLS)==TOOLS
