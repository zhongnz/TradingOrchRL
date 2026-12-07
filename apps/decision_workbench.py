"""Local no-API demonstration. Run from repository root."""
import json
from pathlib import Path
import streamlit as st
from tradingorchrl.branching import load_development
from tradingorchrl.channels import read
from tradingorchrl.pilot_run import fingerprint
from tradingorchrl.workbench import Config, FixtureWorker, ArchivedWorker, fixture, run

st.set_page_config(page_title="TradingOrchRL | Decision Workbench", layout="wide")
st.title("TradingOrchRL · Decision Workbench")
st.caption("Research demonstration · adaptive investigation · no trading or new API calls")
st.info("Scenario assumptions and quotation diagnostics are not financial predictions, correctness labels or validated risk estimates.")
with st.sidebar:
    st.header("Investigation settings")
    mode=st.radio("Evidence",["Synthetic fixture","Recorded development trajectory"])
    exposure=st.slider("Hypothetical exposure (NAV bps)",0,2000,100,25)
    lam=st.slider("Scenario risk aversion λ",0.,2.,.5,.05)
    eta=st.number_input("Scenario fixed threshold η (NAV bps)",min_value=0.,value=50.)
    max_workers=st.slider("Maximum analyst invocations",1,2,2)
    config=Config(exposure_bps=float(exposure),lam=lam,eta_bps=float(eta),max_workers=max_workers)
    if mode=="Recorded development trajectory":
        split=st.text_input("Local sealed development split","results/earnings-sealed/development")
        archive=st.text_input("Local completed branch archive","results/branch-expanded")
        assumed=st.checkbox("Accept assumed historical availability convention")
        st.caption("Only intact recorded paths are replayed; no cross-branch report splicing.")
    else:
        st.caption("All fixture evidence and signal assessments are invented.")

try:
    if mode=="Recorded development trajectory":
        if not assumed:
            st.warning("Explicit availability assumption required to load historical events.")
            st.stop()
        m,events=load_development(Path(split),True)
        plan=read(Path(archive)/"run_plan.json")
        ids={t["event_id"] for t in plan["trials"]}
        candidates=[e for e in events if e.event_id in ids]
        if not candidates:
            raise ValueError("Archive has no events in selected split")
        event=st.selectbox("Historical event",candidates,format_func=lambda e:e.event_id)
        trials=[t for t in plan["trials"] if t["event_id"]==event.event_id]
        trial=st.selectbox("Recorded path",trials,format_func=lambda t:t["trial_id"]+" · "+" → ".join(t["branch"])+" · repetition "+str(t["repetition"]+1))
        worker=ArchivedWorker(archive,event,trial["trial_id"],fingerprint(m))
    else:
        event=fixture();worker=FixtureWorker()
    st.subheader(event.ticker+" · Investigation scope")
    st.caption(f"Frozen cutoff: {event.as_of} · {len(event.sources)} sources · hypothetical exposure {exposure} NAV bps")
    with st.expander("Frozen source evidence"):
        for source in event.sources:
            st.caption(source.source_id+" · "+source.availability_basis)
            st.text(source.text)
    policies=["fixed","heuristic"]
    if mode=="Synthetic fixture":
        policies.append("scenario_voi")
        st.caption("Scenario VOI assumes invented benign signals if a worker is invoked, independent signal accuracies, fixed η and hypothetical returns.")
    else:
        st.caption("Historical UI does not automatically assign financial signals. VOI with explicit human signal assessment is available in the CLI.")
    results=[run(event,worker,config,p,assessor=(lambda role,report:"benign") if p=="scenario_voi" else None) for p in policies]
    st.subheader("Compare supervisory policies")
    def cost_text(v):
        return "Not measured" if v is None else "$"+format(v,".5f")
    def time_text(v):
        return "Not measured" if v is None else format(v,".2f")+"s"
    st.table([{"Policy":r["policy"],"Analysts":r["metrics"]["workers"],
        "Recorded token cost":cost_text(r["metrics"]["reported_token_cost_usd"]),
        "Recorded worker latency":time_text(r["metrics"]["worker_latency_seconds"]),
        "Financial accuracy":"Not adjudicated"} for r in results])
    st.caption("Historical costs and latency are recorded for the consumed path prefix, not new executions. This is a stopping comparison on one path, not a counterfactual branch comparison.")
    for tab,result in zip(st.tabs([r["policy"].replace("_"," ").title() for r in results]),results):
        with tab:
            st.write("Status: "+result["status"].replace("_"," "))
            for step in result["trace"]:
                st.markdown("**Step "+str(step["step"])+" · "+step["action"].title()+"**")
                st.write(step["reason"])
                if "action_values_bps" in step:
                    st.caption("Hypothetical transformed costs; lower is better. Fixed η, one-step lookahead, not calibrated ES.")
                    st.json(step["action_values_bps"])
                    st.write("Assumed adverse scenario probability:",round(step["assumed_posterior_adverse"],4))
            for i,report in enumerate(result["reports"]):
                with st.expander(f"Report {i+1} · {report['role']}"):
                    obs=report["observable"]
                    st.write({"Primary retrieval complete":obs["retrieval_complete"],
                        "Recoverable claims":obs["recovered_claims"],
                        "Claims with matched quotations":obs["exactly_quoted_claims"],
                        "Financial accuracy":"Not adjudicated"})
                    st.text(report["report"])
            st.download_button("Download execution trace",json.dumps(result,indent=2,allow_nan=False),
                file_name=result["policy"]+"-workbench.json",mime="application/json",key=result["policy"])
except (ValueError,KeyError,OSError,TypeError) as error:
    st.error("Unable to load workbench inputs: "+str(error))
