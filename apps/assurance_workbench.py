"""Local assurance workbench. No API calls without an explicit form submission."""
import json
import os
from pathlib import Path
from uuid import uuid4
import streamlit as st

from tradingorchrl.assurance_workbench import Config, PaidTerms, execute_paid, run, stress_scenarios
from tradingorchrl.branching import load_development
from tradingorchrl.channels import read
from tradingorchrl.pilot_run import fingerprint
from tradingorchrl.workbench import ArchivedWorker, FixtureWorker, fixture

st.set_page_config(page_title="TradingOrchRL | Assurance Workbench",layout="wide")
st.title("TradingOrchRL · Agentic Assurance Workbench")
st.caption("Local research demonstration | bounded delegation | targeted evidence verification | human review")
st.warning("No trading, no empirically validated risk forecasts. Evidence matches and candidate passages do not establish semantic correctness.")

with st.sidebar:
    st.header("Investigation mandate")
    mode=st.radio("Execution mode",["Synthetic fixture","Historical replay","New native execution (paid)"])
    exposure=st.slider("Hypothetical exposure (NAV bps)",0,2000,100,25)
    lam=st.slider("Scenario risk aversion λ",0.,2.,.5,.05)
    max_workers=st.slider("Maximum analyst invocations",1,2,2)
    verify_limit=st.slider("Maximum targeted claims (one batch)",0,5,5)
    config=Config(exposure_bps=float(exposure),lam=lam,max_workers=max_workers)
    st.caption("Heuristic: investigate further on weak retrieval/quotation diagnostics or assumed stress loss ≥100 NAV bps. λ affects only the scenario comparison, not the heuristic.")
    if mode!="Synthetic fixture":
        split=st.text_input("Sealed development split","results/earnings-sealed/development")
        assumed=st.checkbox("Accept assumed historical availability convention")
    if mode=="Historical replay":
        archive=st.text_input("Completed local archive","results/branch-expanded")

def render_result(result):
    met=result["metrics"];reg=result["registry"];rm=reg["metrics"]
    st.write("Status: "+result["status"].replace("_"," "))
    cols=st.columns(4)
    cols[0].metric("Analyst invocations",met["analysts"])
    cols[1].metric("Verification batches",met["verification_batches"])
    cols[2].metric("Distinct text claims",rm["distinct_text_claims"])
    cols[3].metric("Claims targeted",rm["targeted_claims"])
    st.caption("All recovered claims remain semantically unreviewed. Reports with no structured claims: "+str(rm["reports_without_recoverable_claims"]))
    cost=met["reported_token_cost_usd"];latency=met["recorded_or_new_analyst_seconds"]
    st.write("Reported token cost: "+("Not measured" if cost is None else "$"+format(cost,".5f"))+
             " · Analyst time: "+("Not measured" if latency is None else format(latency,".2f")+"s")+
             " · Local verifier: "+format(met["local_verifier_seconds"],".3f")+"s")
    if "budget" in result:
        st.json(result["budget"],expanded=False)
    trace,claims,evidence,reports=st.tabs(["Decision trace","Claim registry","Targeted verification","Analyst reports"])
    with trace:
        for t in result["trace"]:
            st.markdown("**Step "+str(t["step"])+" · "+t["action"].title()+"**")
            st.write(t["reason"])
            st.caption("Permitted: "+", ".join(t["available_actions"])+" · "+t.get("status","terminal"))
    with claims:
        st.caption("Exact normalised-text grouping, not semantic deduplication. Occurrences retain their report and citation provenance.")
        if not reg["claims"]:
            st.info("No recoverable structured claims. Full report review is still required.")
        for c in reg["claims"]:
            with st.expander("Claim "+c["claim_id"][:12]+" · "+str(len(c["occurrences"]))+" occurrence(s)"):
                st.text(c["claim"])
                st.caption("Semantic status: unreviewed; targeted: "+str(bool(c["verification_ids"])))
                for o in c["occurrences"]:
                    st.caption(o["report_id"]+" · "+o["role"])
                    st.json(o["citations"],expanded=False)
    with evidence:
        st.caption("Verifier searched only the authorised frozen snapshot. Candidate passages are ranked by token overlap or literal matching, not entailment. Review periods, units, scope and context manually.")
        if not reg["verifications"]:
            st.info("No targeted verification was selected.")
        for v in reg["verifications"]:
            with st.expander("Verification "+v["claim_id"][:12]):
                st.text(v["claim"])
                st.caption("Original citation checks")
                st.json(v["citation_checks"],expanded=False)
                for hit in v["literal_claim_locations"]+v["candidate_excerpts"]:
                    st.caption(hit["source_id"]+" · "+hit["method"]+" · offsets "+str(hit["start"])+":"+str(hit["end"]))
                    st.text(hit["excerpt"])
    with reports:
        for i,r in enumerate(result["reports"]):
            with st.expander("Analyst "+str(i+1)+" · "+r["role"]):
                obs=r["observable"]
                st.write({"Primary retrieval complete":obs["retrieval_complete"],
                    "Recovered claims":obs["recovered_claims"],
                    "Claims with matched quotations":obs["exactly_quoted_claims"],
                    "Financial correctness":"Not adjudicated"})
                st.text(r["report"])
    st.download_button("Download complete assurance trace",json.dumps(result,indent=2,allow_nan=False),
        file_name=result["policy"]+"-assurance.json",mime="application/json",key="download-"+result["policy"])

def risk_panel(cfg):
    st.subheader("Hypothetical financial scenario comparison")
    scenario=stress_scenarios(cfg)
    st.caption(scenario["note"])
    st.write({"Assumed adverse probability":cfg.prior,"Adverse asset return":cfg.adverse_return,
              "Benign asset return":cfg.benign_return,"Hedge fraction":cfg.hedge_fraction,
              "Hedge fee (position bps)":cfg.hedge_fee_bps,"ES confidence":cfg.alpha,"Risk aversion":cfg.lam})
    rows=[]
    for r in scenario["results"]:
        m=r["metrics"]
        rows.append({"Hypothetical action":r["decision"],"Adverse P&L (NAV bps)":round(r["outcomes"][0]["pnl"],3),
            "Expected P&L (NAV bps)":round(m["mean_pnl_bps"],3),"ES (NAV bps)":round(m["es_bps"],3),
            "Regret + λ ES (NAV bps)":round(m["objective_bps"],3)})
    st.table(rows)

try:
    if mode=="Synthetic fixture":
        event=fixture();worker=FixtureWorker()
    else:
        if not assumed:
            st.info("Explicit historical availability assumption required.")
            st.stop()
        manifest,events=load_development(Path(split),True)
        event=st.selectbox("Historical event",events,format_func=lambda e:e.event_id)
        if mode=="Historical replay":
            plan=read(Path(archive)/"run_plan.json")
            trials=[t for t in plan["trials"] if t["event_id"]==event.event_id]
            if not trials:
                raise ValueError("No recorded paths for this event")
            trial=st.selectbox("Intact recorded path",trials,format_func=lambda t:t["trial_id"]+" · "+" → ".join(t["branch"]))
            worker=ArchivedWorker(archive,event,trial["trial_id"],fingerprint(manifest))
    st.subheader(event.ticker+" · Frozen event")
    st.caption(event.as_of+" · "+str(len(event.sources))+" permitted sources")
    with st.expander("Source evidence"):
        for s in event.sources:
            st.caption(s.source_id+" · "+s.availability_basis)
            st.text(s.text)
    if mode!="New native execution (paid)":
        results=[run(event,worker,config,policy=p,verify_limit=verify_limit,allow_assumed=(mode!="Synthetic fixture"))
                 for p in ("fixed","adaptive_assurance")]
        st.subheader("Compare investigation paths")
        st.table([{"Policy":r["policy"],"Analysts":r["metrics"]["analysts"],
                   "Verifier batches":r["metrics"]["verification_batches"],
                   "Claims targeted":r["registry"]["metrics"]["targeted_claims"],
                   "Semantic accuracy":"Not adjudicated"} for r in results])
        if mode=="Historical replay":
            st.caption("Same intact path, prefix decisions only. Local verification is new computation; archived analyst costs and latency are historical. No new API calls.")
        selection=st.radio("Inspect policy",["adaptive_assurance","fixed"],horizontal=True)
        render_result(next(r for r in results if r["policy"]==selection))
        risk_panel(config)
    else:
        st.info("A new run sends frozen evidence to the configured OpenAI model. No requests occur until you submit the confirmed form. Do not use confidential data; local demonstration only.")
        with st.form("native_execution"):
            policy=st.selectbox("Supervisory policy",["adaptive_assurance","fixed"])
            model=st.text_input("Exact model ID","gpt-4.1-mini-2025-04-14")
            cap=st.number_input("Confirmed billed input ceiling",min_value=1,value=1047576,step=1)
            output_cap=st.number_input("Output token ceiling",min_value=1,value=2500,step=1)
            input_rate=st.text_input("Confirmed input USD per million tokens")
            output_rate=st.text_input("Confirmed output USD per million tokens")
            budget=st.text_input("Estimated USD budget limit","2")
            calls=st.number_input("Maximum model calls",min_value=1,value=6,step=1)
            confirmed=st.checkbox("I confirm model, pricing, token ceilings and consent to new paid API calls for this run.")
            submitted=st.form_submit_button("Execute new investigation")
        if submitted:
            terms=PaidTerms(model,int(cap),int(output_cap),input_rate,output_rate,int(calls),budget)
            output=Path("results")/"assurance-native"/uuid4().hex
            try:
                terms.validate()
                if not confirmed:
                    raise ValueError("Explicit paid confirmation required")
                if not os.environ.get("OPENAI_API_KEY"):
                    raise ValueError("Set OPENAI_API_KEY locally before launching the application")
                st.session_state.pop("last_native",None)
                st.session_state["last_native_path"]=str(output)
                st.caption("Durable run directory: "+str(output))
                with st.spinner("Executing explicitly authorised investigation"):
                    result=execute_paid(event,config,terms,output,confirmed=True,allow_assumed=True,
                        verify_limit=verify_limit,policy=policy)
                st.session_state["last_native"]=result
            except ValueError as error:
                # Provider exceptions may contain sensitive data. Do not expose raw exception text.
                st.error("Run rejected or failed validation. Check confirmed pricing, configuration and local ledger. No automatic retry.")
            except Exception:
                st.error("Execution failed. Check the durable local run directory and budget ledger before retrying. No automatic retry.")
        if "last_native_path" in st.session_state:
            st.caption("Last submitted run directory: "+st.session_state["last_native_path"])
        if "last_native" in st.session_state:
            result=st.session_state["last_native"]
            st.subheader("Last completed native run")
            st.caption("Saved event: "+result["event_id"]+" · settings below reflect that run, not current sidebar.")
            st.json(result["config"],expanded=False)
            render_result(result)
            risk_panel(Config(**result["config"]))
except (ValueError,KeyError,OSError,TypeError):
    st.error("Unable to load or validate local inputs. Check sealed split, archive, configuration and file integrity.")
