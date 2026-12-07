"""Local research demonstration. No paid work on import, render or refresh."""
import json
from pathlib import Path
import os
import re
import subprocess
import sys
from uuid import uuid4

import streamlit as st

from tradingorchrl.demo.replay import load_case,load_single,compare_archives,steps,read
from tradingorchrl.demo.risk_lab import scenarios,recompute
from tradingorchrl.demo.learned_lab import train as train_policies
from tradingorchrl.hybrid import Scenario
from tradingorchrl.orchestration_acceptance import CASES

st.set_page_config(page_title="TradingOrchRL | Research Terminal",layout="wide")
st.title("TradingOrchRL")
st.caption("Adaptive financial research orchestration · research demonstrator")
st.warning("Public historical data or explicitly synthetic fixtures only. No orders, investment recommendations, calibrated market forecasts or live trained RL.")

ROOT=Path("results")
ARCHIVES=[ROOT/"orchestration-acceptance",ROOT/"orchestration-acceptance-plan",ROOT/"orchestration-acceptance-resource"]
PROFILES={"position_risk":"Position risk","summary":"Executive summary","accounting":"Accounting investigation","general":"General research"}
CAPS={"fundamentals":"Fundamentals analyst","news":"News analyst","retrieve":"Evidence retrieval",
      "financial":"Financial extraction","verify":"Provenance inspection","stress":"Hypothetical stress"}

def graph(tasks):
    colors={"completed":"#15803d","pending":"#64748b","running":"#2563eb","failed":"#b91c1c","cancelled":"#b45309"}
    ids={t["id"] for t in tasks if re.fullmatch(r"T[0-9]{3}",t["id"])}
    lines=["digraph G {","rankdir=LR;","node [shape=box,style=rounded];"]
    for t in tasks:
        tid=t["id"]
        if tid not in ids:continue
        cap=CAPS.get(t["capability"],"Unknown capability")
        status=t["status"] if t["status"] in colors else "pending"
        lines.append(f'{tid} [label="{tid}\\n{cap}\\n{status}",color="{colors[status]}"];')
        for dep in t["depends_on"]:
            if dep in ids:lines.append(f"{dep} -> {tid};")
    lines.append("}")
    if ids:st.graphviz_chart("\n".join(lines))
    else:st.caption("No tasks registered yet.")

def render(r,*,historical=False,details=True):
    st.subheader(r["ticker"]+" · "+r["status"].replace("_"," "))
    st.caption(r["event_id"]+" | "+r.get("supervisor","")+" | "+r.get("backend",""))
    st.text(r["mandate"]["objective"])
    q=r.get("quality") or {}
    budget=r.get("budget") or {}
    reg=r["registry"]
    proposals=r.get("plans",r["trace"])
    columns=st.columns(5)
    columns[0].metric("Executions",r["executions"])
    columns[1].metric("Policy proposals",len(proposals))
    columns[2].metric("Rejected proposals",sum(x["status"]=="rejected" for x in proposals))
    amount=budget.get("case_accounted_usd",budget.get("accounted_usd"))
    columns[3].metric("Accounted API cost","No API" if amount is None else "$"+format(float(amount),".5f"))
    columns[4].metric("Elapsed",format(r["elapsed_seconds"],".1f")+"s")
    if budget:
        st.caption("Accounted usage or reservations, not provider invoice. Calls: "+str(budget.get("case_attempts",budget.get("attempts"))))
    st.markdown("#### Task dependencies")
    graph(r["tasks"])
    st.caption("Graph shows declared dependencies, not parallel execution. Current resource runtime schedules tasks sequentially.")
    for t in r["tasks"]:
        with st.expander(t["id"]+" · "+CAPS.get(t["capability"],t["capability"])+" · "+t["status"]):
            st.text(t["objective"])
            if details and t.get("result") is not None:st.json(t["result"],expanded=False)
    if r.get("resource_envelope"):
        with st.expander("Resource envelope"):
            st.json(r["resource_envelope"])
    if not details:
        if proposals:
            latest=proposals[-1]
            st.caption("Latest policy decision: "+latest["status"])
            if latest.get("action",{}).get("rationale"):st.text(latest["action"]["rationale"])
            if latest.get("error"):st.warning(latest["error"])
            if latest.get("learned_decision"):st.json(latest["learned_decision"],expanded=False)
        return
    findings,trace,evidence=st.tabs(["Assessment","Decision log","Evidence"])
    with findings:
        st.info("Mechanical completion is not financial correctness. All interpretations require human review.")
        if q:
            st.write({"registered_claims":len(reg["claims"]),"quotation_matched":len(q["quotation_matched_claim_ids"]),
                      "provenance_inspected":len(q["provenance_checked_claim_ids"]),
                      "semantic_validation":q["semantic_validation"],"report_issues":q["report_format_or_coverage_issues"]})
            for g in q["completion_gaps"]:st.warning(g)
        if r.get("partial_assessment"):
            st.warning("Partial result — not a completed assessment.")
            st.json(r["partial_assessment"],expanded=False)
        if r["final"]:
            for f in r["final"].get("findings",[]):
                st.text(f["claim"])
                st.text(f["comment"])
            for f in r["final"].get("task_findings",[]):
                st.caption(f["task_id"]+" · "+f.get("evidence_class","unreviewed result"))
                st.text(f["comment"])
            for u in r["final"].get("uncertainties",[]):st.text("Uncertainty: "+u)
        else:st.caption("No final synthesis.")
        for t in r["tasks"]:
            if t["status"]=="completed" and t["capability"] in ("financial","stress"):
                st.markdown("**"+CAPS[t["capability"]]+" — "+t["id"]+"**")
                st.json(t["result"],expanded=True)
    with trace:
        rows=steps(r)
        if rows:
            i=st.slider("Recorded event index",1,len(rows),len(rows),key="step_"+r["event_id"]+"_"+r.get("policy","action")+"_"+str(len(rows))) if len(rows)>1 else 1
            for item in rows[:i]:
                row=item["row"];a=row.get("action",{})
                st.caption(item["kind"]+" · "+str(row["decision"])+" · "+row["status"]+" · "+a.get("action",""))
                if a.get("rationale"):st.text(a["rationale"])
                if row.get("error"):st.text(row["error"])
                if row.get("learned_decision"):st.json(row["learned_decision"],expanded=False)
                if a.get("tasks"):
                    st.write([CAPS.get(t["capability"],t["capability"]) for t in a["tasks"]])
            with st.expander("Raw event at selected index"):st.json(rows[i-1],expanded=False)
            st.caption("Log playback uses recorded event order; graph and assessment above are the final snapshot.")
    with evidence:
        for c in reg["claims"]:
            with st.expander(c["claim_id"][:12]+" · "+("inspected" if c["verification_ids"] else "not inspected")):
                st.text(c["claim"])
                st.caption("Semantic status: unreviewed")
                st.json(c["occurrences"],expanded=False)
        for t in reg["verifications"]:
            with st.expander("Provenance check "+t["claim_id"][:12]):st.json(t,expanded=False)
        for rec in r.get("analyst_records",[]):
            with st.expander("Original analyst report "+rec["task_id"]):st.text(rec["record"]["report"])
    st.download_button("Download complete trace",json.dumps(r,indent=2,allow_nan=False),
                       file_name="orchestration.json",mime="application/json")

page=st.sidebar.radio("Workspace",["Recorded investigations","Research terminal","Policy arena","Risk lab","Learned policies"])
st.sidebar.caption("Local execution · no external tracing enabled by this application")

if page=="Recorded investigations":
    st.header("Authentic execution playback")
    source=st.radio("Archive type",["Three-mandate acceptance archive","Single demo run"])
    try:
        if source.startswith("Three"):
            root=st.text_input("Extracted acceptance archive directory",str(ARCHIVES[-1]))
            profile=st.selectbox("Mandate",["position_risk","summary","accounting"],format_func=PROFILES.get)
            p,r,m=load_case(root,profile)
            st.success("Recorded acceptance archive: plan, trace and final result references checked.")
        else:
            root=st.text_input("Single demo run directory","results/demo-run")
            p,r=load_single(root)
            st.success("Recorded demo run: full result and plan fingerprints checked.")
            if p.get("learned_artifact_sha256"):
                artifact=read(Path(root)/"learned_model.json")
                with st.expander("Recorded learned policy provenance"):
                    st.json({k:artifact[k] for k in ("spec","provenance","initial_metrics","trained_metrics","benchmarks") if k in artifact},expanded=True)
        render(r,historical=True)
    except (ValueError,KeyError,OSError,TypeError,StopIteration) as e:
        st.info("Load a completed local archive. "+str(e))

elif page=="Research terminal":
    st.header("Single investigation")
    mode=st.radio("Execution source",["Synthetic fixture (offline)","Native TradingAgents (paid)"])
    native=mode.startswith("Native")
    proc=st.session_state.get("demo_proc")
    active=proc is not None and proc.poll() is None
    profile=st.selectbox("Completion profile",list(PROFILES),format_func=PROFILES.get,disabled=active)
    policy=st.radio("Policy",["adaptive","fixed","rl","rsrl"],format_func={"adaptive":"Resource-aware adaptive LLM","fixed":"Predetermined wave, same gates and synthesis","rl":"Learned risk-neutral research allocation","rsrl":"Learned CVaR-sensitive research allocation"}.get,disabled=active)
    learned=policy in ("rl","rsrl")
    if learned:
        st.info("Learned controller directly selects fundamentals, news and stop. Training uses donor operational transitions and a stipulated exposure-weighted evidence-shortfall proxy, NOT actual financial loss. Position-risk stress and verification remain deterministic. No mapped extraction, market forecast or trading.")
    with st.form("demo_launch"):
        objective=st.text_area("Research mandate",CASES.get(profile,"Inspect the evidence and identify unresolved uncertainties."),max_chars=4000,disabled=active)
        exposure=st.slider("Hypothetical exposure (NAV bps)",0,2000,500,25,disabled=active)
        lam=st.slider("Risk aversion mandate input (not a learned native policy)",0.,2.,.5,.05,disabled=active)
        slots=st.number_input("Maximum task executions",1,10,5,disabled=active)
        deadline=st.number_input("Soft deadline (seconds)",10,600,180,disabled=active)
        allowed=st.multiselect("Permitted capabilities",list(CAPS),default=list(CAPS),format_func=CAPS.get,disabled=active)
        if learned:
            loss_model=st.selectbox("Operational loss model",["legacy","severity_mixture"],index=1)
            risk_alpha=st.select_slider("Proxy CVaR confidence",options=[.8,.9,.95,.99],value=.95)
            latency_price=st.select_slider("Assumed opportunity cost (NAV bps/second)",options=[.02,.1,.2,.5,1.],value=.02)
            st.caption("Severity mixture is stipulated, mean-preserving and uncalibrated. Inspect the exact benchmark; different optimal policies are not guaranteed.")
            updates=st.slider("Offline policy training updates",1,150,60)
            train_seed=st.number_input("Policy training seed",0,1000000,42)
            if native:transitions=st.text_input("Empirical transition archive","results/dev-observable-transitions")
        if native:
            split=st.text_input("Sealed development split","results/earnings-sealed/development")
            event=st.text_input("Exact frozen event ID","AAPL-0000320193-25-000055")
            mapping=st.text_input("Authorised source-layout mapping","results/development-financial-mappings-v2.json") if not learned else ""
            model=st.text_input("Model","gpt-4.1-mini-2025-04-14")
            rate_in=st.text_input("Confirmed USD per million input tokens")
            rate_out=st.text_input("Confirmed USD per million output tokens")
            input_cap=st.number_input("Confirmed billed input ceiling",min_value=1,value=1047576)
            output_cap=st.number_input("Output token ceiling",min_value=1,value=4000)
            calls=st.number_input("Maximum API calls",1,72,24)
            dollars=st.text_input("Estimated dollar cap","2")
            assumed=st.checkbox("Accept assumed historical availability convention")
            consent=st.checkbox("I confirm provider terms and authorise this new paid run using public evidence only.")
            st.caption("Requires a locally configured OpenAI key and pinned TradingAgents installation. No automatic retries.")
        else:
            inject=st.checkbox("Inject malformed analyst report (synthetic failure)") if not learned else False
        start=st.form_submit_button("Launch investigation",disabled=active)
    if start and not active:
        try:
            if learned and profile not in ("summary","position_risk"):raise ValueError("Learned policies support summary and position risk only.")
            if learned and policy=="rsrl" and lam<=0:raise ValueError("RSRL requires positive risk aversion.")
            if not allowed:raise ValueError("Select at least one permitted capability.")
            if native:
                if not (consent and assumed and os.environ.get("OPENAI_API_KEY")):
                    raise ValueError("Explicit consent, availability convention and local API key required.")
                from tradingorchrl.assurance_workbench import PaidTerms
                PaidTerms(model,int(input_cap),int(output_cap),rate_in,rate_out,int(calls),dollars).validate()
                # Validate scope before launch and before any paid action.
                from tradingorchrl.branching import load_development
                from tradingorchrl.financial_capability import load_financial
                _,events=load_development(split,True)
                e=next((e for e in events if e.event_id==event),None)
                if e is None:raise ValueError("Unknown frozen event ID.")
                if mapping.strip():load_financial(e,split,mapping)
            out=ROOT/"demo-runs"/uuid4().hex
            out.parent.mkdir(parents=True,exist_ok=True)
            args=[sys.executable,"-m","tradingorchrl.demo.service","--mode","native" if native else "fixture",
                  "--policy",policy,"--profile",profile,"--objective",objective,"--output-dir",str(out),
                  "--exposure-bps",str(exposure),"--risk-aversion",str(lam),"--max-executions",str(slots),"--deadline-seconds",str(deadline),"--allowed",*allowed]
            if learned:args+=["--training-updates",str(updates),"--training-seed",str(train_seed),"--loss-model",loss_model,"--risk-alpha",str(risk_alpha),"--latency-bps-per-second",str(latency_price)]
            if learned and native:args+=["--transitions",transitions]
            if native:
                args+=["--split",split,"--event-id",event,"--model",model,"--input-rate",rate_in,"--output-rate",rate_out,
                       "--input-token-ceiling",str(input_cap),"--output-token-cap",str(output_cap),"--max-calls",str(calls),"--budget-usd",dollars,
                       "--allow-assumed-availability","--execute-paid"]
                if mapping.strip():args+=["--financial-mappings",mapping]
            elif inject:args+=["--inject-failure"]
            # No shell; no API key in argv, logs or Streamlit session state.
            proc=subprocess.Popen(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            st.session_state["demo_proc"]=proc;st.session_state["demo_path"]=str(out);st.session_state["demo_exit_seen"]=False
            st.rerun()
        except (ValueError,OSError,TypeError,KeyError) as e:st.error(str(e))
    if "demo_path" in st.session_state:
        @st.fragment(run_every="1s" if active else None)
        def progress():
            root=Path(st.session_state["demo_path"]);p=st.session_state["demo_proc"]
            st.caption("Run directory: "+str(root))
            rc=p.poll()
            if rc is None:st.info("Local execution in progress. This view refreshes saved snapshots; no model call is triggered by refresh.")
            elif rc!=0:st.error("Run stopped with an error. Inspect the durable run directory; no automatic retry.")
            try:
                r=read(root/"orchestration.json")
                render(r,details=rc is not None)
                if (root/"learned_model.json").exists():
                    with st.expander("Learned controller provenance and proxy-model results"):
                        artifact=read(root/"learned_model.json")
                        st.write(artifact["note"])
                        st.json({k:artifact[k] for k in ("spec","provenance","initial_metrics","trained_metrics")},expanded=True)
                        st.download_button("Download trained controller",json.dumps(artifact,indent=2),file_name="learned_model.json",key="native_weights")
            except (OSError,KeyError,ValueError):st.caption("No readable investigation snapshot yet.")
            if rc is not None:
                st.caption("Execution process exited with code "+str(rc)+".")
                if not st.session_state.get("demo_exit_seen"):
                    st.session_state["demo_exit_seen"]=True
                    st.rerun()
        progress()

elif page=="Policy arena":
    st.header("Policy arena")
    tab=st.radio("Comparison",["Recorded engineering versions","Matched single demo runs"])
    if tab.startswith("Recorded"):
        profile=st.selectbox("Mandate",["position_risk","summary","accounting"],format_func=PROFILES.get)
        paths=[st.text_input("Archive "+str(i+1),str(p)) for i,p in enumerate(ARCHIVES)]
        try:
            rows=compare_archives(paths,profile)
            st.dataframe(rows,use_container_width=True,hide_index=True)
            import pandas as pd
            st.bar_chart(pd.DataFrame(rows).set_index("policy")[["proposals"]],horizontal=True)
            st.caption("Same event/mandates/model/resource settings; policies and completion gates differ. Descriptive engineering runs, not independent quality scores.")
        except (OSError,ValueError,KeyError,StopIteration,TypeError) as e:st.info("Load all three original archives. "+str(e))
    else:
        left=st.text_input("First completed demo run directory")
        right=st.text_input("Second completed demo run directory")
        if left and right:
            try:
                p1,r1=load_single(left);p2,r2=load_single(right)
                keys=("event_sha256","mandate","mode","completion_profile","model_terms","financial_sha256","inject_failure","allow_assumed")
                if (p1["policy"] in ("rl","rsrl")) != (p2["policy"] in ("rl","rsrl")):
                    raise ValueError("Learned acquisition protocol differs from free-form policies; not a matched comparison.")
                if any(p1[k]!=p2[k] for k in keys):raise ValueError("Run inputs differ; comparison is not matched.")
                if p1["policy"] in ("rl","rsrl"):
                    a1=read(Path(left)/"learned_model.json");a2=read(Path(right)/"learned_model.json")
                    same_spec=lambda a:{k:v for k,v in a["spec"].items() if k!="lam"}
                    if same_spec(a1)!=same_spec(a2) or any(a1[k]!=a2[k] for k in ("provenance","seed","updates","batch_size","feature_names","actions")):
                        raise ValueError("Learned training settings differ beyond risk weighting.")
                rows=[]
                for p,r in ((p1,r1),(p2,r2)):
                    budget=r["budget"] or {}
                    rows.append(dict(policy=p["policy"],status=r["status"],executions=r["executions"],
                        proposals=len(r["plans"]),rejected=sum(t["status"]=="rejected" for t in r["plans"]),
                        api_calls=budget.get("attempts",0),usd=budget.get("accounted_usd"),seconds=r["elapsed_seconds"],
                        claims=len(r["registry"]["claims"])))
                st.dataframe(rows,hide_index=True,use_container_width=True)
                st.caption("Matched declared inputs and common gates/synthesis. Single stochastic run per policy; no adjudicated quality or economic performance. Learned policies share the pinned variant-C worker protocol; their training assumptions and artifacts must be checked separately.")
            except (ValueError,OSError,KeyError,TypeError) as e:st.error(str(e))

elif page=="Risk lab":
    st.header("Risk laboratory")
    st.info("Hypothetical financial consequences. This recomputes policies in the finite hybrid model; it is not a market forecast, native RL or globally optimised CVaR.")
    source=st.radio("Operational transitions",["Invented fixture","Recorded empirical transitions"])
    path=st.text_input("Extracted transition directory","results/dev-observable-transitions") if source.startswith("Recorded") else None
    try:
        ds,cs=scenarios(path)
        event=st.selectbox("Context",sorted(cs))
        with st.form("risk_scenario"):
            c1,c2,c3=st.columns(3)
            with c1:
                lam=st.number_input("Risk aversion λ",0.,2.,.02,.005,format="%.3f")
                exposure=st.slider("Exposure (NAV bps)",50,2000,500,25)
                eta=st.slider("Fixed η (NAV bps)",0,500,50)
                alpha=st.slider("CVaR confidence",.80,.99,.95,.01)
            with c2:
                fund=st.slider("Assumed fundamental signal accuracy",.5,.95,.8,.05)
                news=st.slider("Assumed news signal accuracy",.5,.95,.65,.05)
                half=st.number_input("Information half-life (seconds)",10,3600,120)
                prior=st.slider("Assumed adverse probability",.05,.95,.25,.05)
            with c3:
                shock=st.slider("Adverse return magnitude (%)",1,50,20)
                deadline=st.number_input("Deadline (seconds)",10,600,180)
                usd=st.number_input("API budget (USD)",.0,1.,.10,.01)
            calculate=st.form_submit_button("Recompute policies")
        if calculate:
            sc=Scenario(lam=lam,exposure_bps=exposure,eta_bps=eta,alpha=alpha,fund_accuracy=fund,news_accuracy=news,
                        half_life_seconds=half,prior=prior,adverse_return=-shock/100,deadline_seconds=deadline,budget_usd=usd)
            st.session_state["risk_result"]=recompute(ds,cs,event,sc)
            st.session_state["risk_source"]=(source,path,event)
        if st.session_state.get("risk_source")== (source,path,event):
            r=st.session_state["risk_result"];rows=sorted(r["rows"],key=lambda x:x["objective_bps"])
            st.caption("Results correspond to the last submitted scenario.")
            st.dataframe([{k:x[k] for k in ("policy","initial_action","mean_workers","mean_api_usd","mean_seconds","mean_regret_bps","es_bps","objective_bps","fixed_eta_ru_objective_bps")} for x in rows],hide_index=True,use_container_width=True)
            import pandas as pd
            chart=pd.DataFrame(rows).set_index("policy")
            st.bar_chart(chart[["mean_regret_bps","es_bps"]])
            st.caption("Fixed-η planner minimises transformed objective; ranking by separately evaluated ES need not agree. No empirical signal accuracy is estimated.")
            with st.expander("Submitted scenario and expected action counts"):st.json(r,expanded=False)
            st.download_button("Download scenario results",json.dumps(r,indent=2),file_name="risk-lab.json")
    except (ValueError,OSError,KeyError,TypeError) as e:st.error("Unable to evaluate scenario: "+str(e))


else:
    st.header("Learned orchestration policies")
    with st.expander("Native operational proxy: exact tail-risk benchmark (offline)"):
        from tradingorchrl.demo.native_learning import Spec,Environment
        from tradingorchrl.demo.tail_benchmark import benchmarks,train_mixture
        from tradingorchrl.hybrid import fit_excluding
        from dataclasses import replace
        bsource=st.radio("Benchmark transition source",["Empirical archive","Invented fixture"],key="tail_source")
        bpath=st.text_input("Transition archive", "results/dev-observable-transitions",key="tail_path") if bsource.startswith("Empirical") else None
        try:
            bd,bc=scenarios(bpath)
            be=st.selectbox("Excluded context",sorted(bc),key="tail_context")
            with st.form("tail_benchmark"):
                bm=st.radio("Proxy loss model",["legacy","severity_mixture"],index=1)
                ba=st.select_slider("Confidence",options=[.8,.9,.95,.99],value=.95)
                bl=st.select_slider("Risk aversion",options=[.1,.5,1.],value=.5)
                bt=st.select_slider("Assumed opportunity cost (bps/s)",options=[.02,.1,.2,.5,1.],value=.02)
                learn=st.checkbox("Also train matched RL/RSRL locally",value=False)
                go=st.form_submit_button("Evaluate exact global CVaR benchmark")
            if go:
                from tradingorchrl.demo.native_learning import train
                from tradingorchrl.demo.tail_benchmark import distribution
                _,sz,ns=bc[be];spec=Spec(loss_model=bm,alpha=ba,lam=bl,latency_bps_per_second=bt)
                from tradingorchrl.demo.native_learning import fixture_kernel
                kernel=fit_excluding(bd,"event",be,12) if bpath else fixture_kernel(sz,ns)
                env=Environment(kernel,spec,sz,ns)
                bench=benchmarks(env)
                if learn:
                    rn,_=train(Environment(kernel,replace(spec,lam=0.),sz,ns))
                    rs,_=train(env)
                    bench["rows"].update(learned_rn=distribution(env,rn),learned_rs=distribution(env,rs))
                st.session_state["tail_benchmark_result"]=(bsource,bpath,be,dict(spec.__dict__),bench)
            prev=st.session_state.get("tail_benchmark_result")
            if prev and prev[:3]==(bsource,bpath,be):
                _,_,_,submitted_spec,bench=prev
                st.caption("Last submitted assumptions: "+str(submitted_spec))
                st.metric("Exact risk-sensitive objective gain (proxy NAV bps)",format(bench["oracle_objective_gain_bps"],".6f"))
                st.write("Oracle action disagreements: "+str(bench["oracle_action_disagreements"])+"/"+str(bench["reachable_states"]))
                st.dataframe([dict(policy=k,**{name:v[name] for name in ("mean_cost_bps","mean_proxy_loss_bps","proxy_es_bps","objective_bps","mean_workers","voluntary_stop_probability","mass_above_var")}) for k,v in bench["rows"].items()],hide_index=True)
                st.caption("All policies evaluated at the same risk weight. Exact oracle globally optimises eta; learned policies need not reach it. Hypothetical proxy, not actual financial loss.")
                st.download_button("Download exact benchmark",json.dumps(dict(spec=submitted_spec,result=bench),indent=2),file_name="tail-benchmark.json")
        except (ValueError,OSError,KeyError,TypeError) as e:st.info("Select a valid transition archive or fixture: "+str(e))
    st.info("Original synthetic simulator, not the empirical hybrid or native TradingAgents environment. Train real masked REINFORCE policies here. Immediate stop may outperform both; this is an honest diagnostic, not an alpha claim.")
    with st.form("learned"):
        lam=st.number_input("Evaluation and RSRL risk aversion",0.,2.,.5,.05)
        updates=st.slider("Gradient updates",1,100,30)
        batch=st.selectbox("Training batch size",[64,128,256],index=1)
        seed=st.number_input("Training seed",0,1000000,42)
        submitted=st.form_submit_button("Train and evaluate RL and RSRL (offline)")
    if submitted:
        with st.spinner("Training two local masked policies; no API calls"):
            st.session_state["learned_result"]=train_policies(lam=lam,updates=updates,batch_size=batch,seed=seed)
    if "learned_result" in st.session_state:
        import pandas as pd
        r=st.session_state["learned_result"]
        st.caption("Last submitted training settings: "+str(r["scenario"]["updates"])+" updates · batch "+str(r["scenario"]["batch_size"])+" · λ "+str(r["scenario"]["lam"]))
        st.dataframe([{k:x[k] for k in ("policy","mean_cost_bps","mean_regret_bps","es_bps","objective_bps","mean_elapsed")} for x in r["rows"]],hide_index=True,use_container_width=True)
        chart=pd.DataFrame(r["rows"]).set_index("policy")
        st.bar_chart(chart[["mean_regret_bps","es_bps"]])
        st.caption("Exact synthetic population outcomes, all policies evaluated at the same λ. Extra independent quantile-calibration trajectories for RSRL; training interaction counts are not matched.")
        probs=pd.DataFrame(r["initial_probabilities"])
        context=st.selectbox("Inspect initial action probabilities",sorted({(x["exposure_bps"],x["half_life"],x["reliability"]) for x in r["initial_probabilities"]}),format_func=lambda c:f"{c[0]} NAV bps · half-life {c[1]} · reliability {c[2]}")
        subset=probs[(probs.exposure_bps==context[0]) & (probs.half_life==context[1]) & (probs.reliability==context[2])].set_index("policy")
        st.bar_chart(subset.drop(columns=["exposure_bps","half_life","reliability"]).fillna(0).T)
        choice=st.selectbox("Inspect one sampled trajectory",list(r["trajectories"]))
        st.json(r["trajectories"][choice],expanded=False)
        st.caption("This sample is illustrative, not a performance estimate. Full population metrics above include all supported paths.")
        st.download_button("Download trained weights, metrics and traces",json.dumps(r,indent=2),file_name="learned-lab.json")
