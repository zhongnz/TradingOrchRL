"""Local intelligent orchestration UI. Offline scripted or explicitly paid LLM."""
import json
from importlib.util import find_spec
import os
from pathlib import Path
from uuid import uuid4
import streamlit as st

from tradingorchrl.branching import load_development
from tradingorchrl.orchestrator import CAPABILITIES,Mandate,PaidTerms,launch
from tradingorchrl.workbench import fixture

st.set_page_config(page_title="TradingOrchRL | Intelligent Orchestration",layout="wide")
st.title("TradingOrchRL · Intelligent Orchestration")
st.caption("Dynamic task graph · bounded delegation · frozen financial evidence · human review")
st.warning("Research only. No trading, live market access, validated financial recommendations or trained RL. Offline mode uses a scripted policy, not an LLM.")

with st.sidebar:
    mode=st.radio("Execution mode",["Offline scripted fixture","LLM + native financial analysts (paid)"])
    available_runtimes=["reference"]
    try:
        if find_spec("langgraph.graph") is not None and find_spec("langgraph.checkpoint.sqlite") is not None:
            available_runtimes.append("langgraph")
    except (ModuleNotFoundError,ImportError):
        pass
    runtime=st.selectbox("Execution runtime",available_runtimes,format_func=lambda r:"LangGraph (local SQLite)" if r=="langgraph" else "Python reference")
    if runtime=="langgraph":
        st.caption("Separate graph nodes and durable local checkpoints. No automatic replay or cross-process resume; CLI supports explicit approval interrupts.")
    elif len(available_runtimes)==1:
        st.caption('Install the optional graph extra to enable LangGraph.')
    st.header("Mandate constraints")
    exposure=st.slider("Hypothetical exposure (NAV bps)",0,2000,500,25)
    risk=st.slider("Scenario risk aversion",0.,2.,.5,.05)
    allowed=st.multiselect("Permitted capabilities",list(CAPABILITIES),default=list(CAPABILITIES))
    task_limit=st.number_input("Maximum tasks",min_value=1,max_value=12,value=8)
    execution_limit=st.number_input("Maximum executions",min_value=1,max_value=10,value=6)
    decision_limit=st.number_input("Maximum supervisory proposals",min_value=1,max_value=40,value=24)
    deadline=st.number_input("Soft deadline (seconds)",min_value=1,max_value=3600,value=600)
    st.caption("Deadline checked between actions, not a hard interrupt. Scenario risk aversion is a mandate input, not a learned policy.")
    if mode.startswith("LLM"):
        split=st.text_input("Sealed development split","results/earnings-sealed/development")
        assumed=st.checkbox("Accept assumed historical availability convention")
        mapping_path=st.text_input("Optional authorised source-layout mapping JSON",value="")

def render(r):
    st.subheader("Last submitted investigation")
    st.caption(r["event_id"]+" · "+r.get("runtime","reference")+" · "+r["supervisor"]+" · "+r["backend"]+" · "+r["status"])
    st.text(r["mandate"]["objective"])
    a,b,c,d=st.columns(4)
    a.metric("Tasks created",len(r["tasks"]))
    b.metric("Executions",r["executions"])
    c.metric("Distinct claims",r["registry"]["metrics"]["distinct_text_claims"])
    d.metric("Rejected proposals",sum(t["status"]=="rejected" for t in r["trace"]))
    if r["budget"]:
        st.json(r["budget"],expanded=False)
    graph,trace,evidence,final=st.tabs(["Task graph","Supervisory trace","Evidence and claims","Final assessment"])
    with graph:
        # Use trusted task IDs and fixed capability/status values, never model prose in DOT.
        lines=["digraph G {","rankdir=LR;"]
        for t in r["tasks"]:
            tid=t["id"]
            lines.append(tid+' [label="'+tid+'\\n'+t["capability"]+'\\n'+t["status"]+'"];')
            for dep in t["depends_on"]:
                lines.append(dep+" -> "+tid+";")
        lines.append("}")
        if r["tasks"]:
            st.graphviz_chart("\n".join(lines))
        for t in r["tasks"]:
            with st.expander(t["id"]+" · "+t["capability"]+" · "+t["status"]):
                st.text(t["objective"])
                st.caption("Dependencies: "+(", ".join(t["depends_on"]) or "none")+" · revisions: "+str(t["revision"]))
                if t.get("result") is not None:
                    st.json(t["result"],expanded=False)
    with trace:
        for t in r["trace"]:
            a=t.get("action",{})
            st.caption("Decision "+str(t["decision"])+" · "+str(t["status"])+" · "+a.get("action","not accepted"))
            if a:
                st.text(a.get("rationale",""))
            if t.get("error"):
                st.text(t["error"])
            with st.expander("Recorded proposal"):
                st.json(t,expanded=False)
    with evidence:
        for claim in r["registry"]["claims"]:
            with st.expander("Claim "+claim["claim_id"][:12]):
                st.text(claim["claim"])
                st.caption("Semantic status: unreviewed")
                st.json(claim["occurrences"],expanded=False)
        for v in r["registry"]["verifications"]:
            with st.expander("Verification "+v["claim_id"][:12]):
                st.text(v["claim"])
                for hit in v["literal_claim_locations"]+v["candidate_excerpts"]:
                    st.caption(hit["source_id"]+" · "+hit["method"])
                    st.text(hit["excerpt"])
    with final:
        st.info("Human review required. Model comments are interpretation, not certified facts.")
        if r["final"]:
            for f in r["final"].get("findings",[]):
                st.text(f["claim"])
                st.text(f["comment"])
            for f in r["final"].get("task_findings",[]):
                st.caption("Task "+f["task_id"]+" · result "+f["result_sha256"][:12])
                st.text(f["comment"])
            for u in r["final"].get("uncertainties",[]):
                st.text("Uncertainty: "+u)
            st.text(r["final"].get("reason",""))
        else:
            st.write("No final synthesis; inspect the trace and unresolved tasks.")
    st.download_button("Download complete orchestration trace",json.dumps(r,indent=2,allow_nan=False),
        file_name="orchestration.json",mime="application/json")

try:
    paid=mode.startswith("LLM")
    if paid:
        if not assumed:
            st.info("Accept the historical availability convention first.")
            st.stop()
        _,events=load_development(split,True)
        event=st.selectbox("Frozen earnings event",events,format_func=lambda e:e.event_id)
    else:
        event=fixture()
    st.caption(event.ticker+" · frozen cutoff "+event.as_of)
    with st.form("mandate"):
        objective=st.text_area("Financial research objective",value="Investigate the earnings disclosure and identify relevant risks and uncertainties.",max_chars=4000)
        if paid:
            st.info("Confirmed execution sends frozen evidence and mandate to the configured OpenAI model. Do not enter confidential data.")
            model=st.text_input("Exact model ID","gpt-4.1-mini-2025-04-14")
            ir=st.text_input("Confirmed input USD per million tokens")
            orr=st.text_input("Confirmed output USD per million tokens")
            cap=st.number_input("Confirmed billed input token ceiling",min_value=1,value=1047576)
            outcap=st.number_input("Output token ceiling",min_value=1,value=4000)
            calls=st.number_input("Shared maximum model calls",min_value=1,value=30)
            dollars=st.text_input("Estimated shared USD budget","5")
            confirmed=st.checkbox("I confirm provider terms and consent to new paid API calls for this run.")
        submit=st.form_submit_button("Run investigation")
    if submit:
        try:
            mandate=Mandate(objective,float(exposure),float(risk),int(task_limit),int(execution_limit),
                int(decision_limit),float(deadline),tuple(allowed)).validate()
            terms=None
            if paid:
                if not confirmed or not os.environ.get("OPENAI_API_KEY"):
                    raise ValueError("Explicit confirmation and local OPENAI_API_KEY required")
                terms=PaidTerms(model,int(cap),int(outcap),ir,orr,int(calls),dollars).validate()
            financial=None
            if paid and mapping_path.strip():
                from tradingorchrl.financial_capability import load_financial
                financial=load_financial(event,split,mapping_path)
            path=Path("results")/"intelligent-orchestration"/uuid4().hex
            st.session_state.pop("orchestration_result",None)
            st.session_state["orchestration_path"]=str(path)
            with st.spinner("Executing authorised investigation"):
                r=launch(event,mandate,path,paid=paid,confirmed=confirmed if paid else False,terms=terms,allow_assumed=paid,runtime=runtime,financial=financial)
            st.session_state["orchestration_result"]=r
        except Exception:
            st.error("Run rejected or failed. Check mandate, local API settings and any saved run directory. No automatic retry.")
    if "orchestration_path" in st.session_state:
        st.caption("Last submitted run: "+st.session_state["orchestration_path"])
    if "orchestration_result" in st.session_state:
        render(st.session_state["orchestration_result"])
except (ValueError,KeyError,OSError,TypeError):
    st.error("Unable to load the frozen event or validate local inputs.")
