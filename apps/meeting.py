"""Read-only, local institutional meeting dashboard. No paid actions on render."""
import json
from pathlib import Path
import re

import altair as alt
import pandas as pd
import streamlit as st

from tradingorchrl.demo.meeting import load_suite
from tradingorchrl.demo.replay import load_case,load_single,read
from tradingorchrl.demo.convergence import PRESETS
from tradingorchrl.demo.meeting_presentation import (STYLE,LABELS,COLORS,CAPS,METHODS,PRESET_NAMES,
    default_sensitivity,overview,comparison_bars,flows,risk_summary,status_name)

st.set_page_config(page_title="TradingOrchRL | Policy Arena",layout="wide",initial_sidebar_state="expanded")
st.markdown(STYLE,unsafe_allow_html=True)
st.title("TradingOrchRL | Policy Arena")
st.caption("QUANTITATIVE RESEARCH  /  Risk-sensitive reinforcement learning for adaptive multi-agent orchestration")
st.sidebar.markdown("### Research workspace")
page=st.sidebar.radio("Presentation section",["01 · Native comparison","02 · Risk & learning","03 · Historical replay"],label_visibility="collapsed")
st.sidebar.caption("Local, read-only presentation. No model calls, training or trading.")
with st.sidebar.expander("Local research assets",expanded=True):
    root=st.text_input("Matched suite","results/demo-meeting")
    conv=st.text_input("Convergence benchmark","results/demo-convergence.json")
    sens=st.text_input("Sensitivity benchmark",default_sensitivity())
st.sidebar.caption("Human review required. Native measurements and hypothetical proxy risk are distinct.")

def html(content):
    st.markdown(content,unsafe_allow_html=True)

def graph(tasks):
    lines=['digraph G {','rankdir=LR;','graph [bgcolor="transparent"];','node [shape=box,style="rounded,filled",fillcolor="#f0f4f8",fontcolor="#17334c",color="#8aa0b6",fontname="Helvetica"];']
    ids={t["task"] for t in tasks}
    if not all(re.fullmatch(r"T[0-9]{3}",i) for i in ids):raise ValueError("invalid task ID")
    for t in tasks:
        tid=t["task"];cap=CAPS.get(t["capability"],"Unknown")
        status=t["status"] if t["status"] in ("completed","failed","cancelled","pending","running") else "other"
        color="#007E80" if status=="completed" else "#b45309"
        lines.append(f'{tid} [label="{tid}\\n{cap}\\n{status}",color="{color}"];')
        for dep in t["depends_on"]:
            if dep in ids:lines.append(f"{dep} -> {tid};")
    lines.append("}")
    if tasks:st.graphviz_chart("\n".join(lines))

def details(root,r):
    _,result=load_single(Path(root)/r["policy"])
    st.subheader(LABELS[r["policy"]])
    c=st.columns(3)
    c[0].metric("Registered claims",r["claims"])
    c[1].metric("Quotation matches",r["quotation_matches"])
    c[2].metric("Provenance inspected",r["provenance_inspected"])
    st.caption("Different mechanical measures; not independent semantic validation. Strict controller observations may differ from recovered registry evidence.")
    q=result["quality"]
    issues=q.get("report_format_or_coverage_issues",[])
    if issues:st.warning("Report format or coverage issues recorded. See execution evidence below.")
    if r["completion_gaps"]:st.warning("Mechanical completion gaps: "+"; ".join(r["completion_gaps"]))
    st.markdown("**Task dependency graph**")
    graph(r["trajectory"])
    st.caption("Edges are actual declared dependencies; the runtime executes sequentially.")
    st.markdown("**Controller decision log**")
    records=[]
    for i,d in enumerate(r["decisions"],1):
        o=d.get("observation",{})
        records.append({"Step":i,"Action":CAPS.get(d["action"],d["action"]),"Origin":d["origin"].replace("_"," "),
            "Allowed":" · ".join(d.get("allowed",[])),"Strict quotes":o.get("quoted"),"Parse failures":o.get("failures"),
            "Chosen probability":d.get("probabilities",{}).get(d["action"])})
    if records:
        st.dataframe(pd.DataFrame(records),hide_index=True,use_container_width=True,
                     column_config={"Chosen probability":st.column_config.NumberColumn(format="%.4f")})
        decision=st.selectbox("Inspect a recorded decision",list(range(len(r["decisions"]))),
                             format_func=lambda i:f"{i+1} · {CAPS.get(r['decisions'][i]['action'],r['decisions'][i]['action'])}")
        d=r["decisions"][decision]
        if d.get("probabilities"):
            df=pd.DataFrame([{"Action":CAPS.get(a,a),"Probability":p} for a,p in d["probabilities"].items()])
            chart=alt.Chart(df).mark_bar(color=COLORS[r["policy"]],cornerRadiusEnd=3).encode(
                x=alt.X("Probability:Q",scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format="%")),
                y=alt.Y("Action:N",sort=None,title=None),tooltip=["Action",alt.Tooltip("Probability:Q",format=".5f")]).properties(height=100)
            st.altair_chart(chart,use_container_width=True)
        if d.get("rationale"):st.text(d["rationale"])
        with st.expander("Exact decision record"):st.json(d,expanded=False)
    with st.expander("Assessment and raw evidence (unreviewed)"):
        st.warning("Archived model synthesis may contain unsupported or misleading financial interpretations. Quotation and provenance checks do not establish semantic correctness.")
        st.json(result["final"] or result.get("partial_assessment"),expanded=False)
        if issues:st.json(issues,expanded=False)
        st.json(result["registry"],expanded=False)
    st.download_button("Download full recorded investigation",json.dumps(result,indent=2),file_name=r["policy"]+"-investigation.json")

if page.startswith("01"):
    try:
        p,s=load_suite(root)
        html(overview(p,s))
        if not s["complete"]:st.warning("Partial suite. Missing or interrupted cases are not represented as completed runs.")
        st.markdown("### Execution comparison")
        html(comparison_bars(s["rows"],s["mode"]=="native"))
        html(flows(s["rows"]))
        st.caption("One stochastic run per controller. Recorded differences are descriptive, not statistically established efficiency or evidence-quality gains.")
        st.markdown("### Operational scorecard")
        df=pd.DataFrame([{"Controller":LABELS[r["policy"]],"Status":status_name(r["status"]),"Tasks":r["task_count"],
                          "Analysts":r["analysts"],"Elapsed (s)":r["seconds"],"API calls":r["api_calls"],"Accounted USD":float(r["accounted_usd"]),
                          "Claims":r["claims"],"Quote matches":r["quotation_matches"],"Provenance checked":r["provenance_inspected"],
                          "Voluntary STOP":r["voluntary_stop"]} for r in s["rows"]])
        if not df.empty:
            st.dataframe(df,hide_index=True,use_container_width=True,column_config={"Elapsed (s)":st.column_config.NumberColumn(format="%.1f"),
                         "Accounted USD":st.column_config.NumberColumn(format="$%.5f")})
            st.caption("Semantic financial validation has not been established. Counts do not measure claim correctness or materiality.")
            st.markdown("### Decision evidence")
            policy=st.selectbox("Controller to inspect",[r["policy"] for r in s["rows"]],format_func=LABELS.get,index=len(s["rows"])-1)
            details(root,next(r for r in s["rows"] if r["policy"]==policy))
        with st.expander("Experiment protocol and integrity"):
            st.json(p,expanded=False)
            st.caption("Verified suite and child fingerprints; these are consistency checks, not signed external attestations.")
            st.text(s["plan_sha256"])
        st.download_button("Export operational comparison",json.dumps(dict(plan=p,summary=s),indent=2),file_name="meeting-comparison.json")
    except (OSError,ValueError,KeyError,TypeError) as err:
        st.info("Load a local matched suite in the sidebar. "+str(err))
        st.code("python -m tradingorchrl.demo.meeting --mode fixture --output-dir results/demo-meeting-fixture",language="bash")

elif page.startswith("02"):
    st.markdown("### Risk-aware research allocation")
    st.warning("Hypothetical evidence-shortfall proxy, not actual P&L or calibrated financial risk. No claim of financial efficacy.")
    try:
        b=read(conv)
        if b["kind"]!="demo_convergence_v1":raise ValueError("wrong convergence benchmark")
        c=st.columns(2)
        name=c[0].selectbox("Scenario",list(PRESETS),index=2,format_func=PRESET_NAMES.get)
        method=c[1].selectbox("Training method",["sampled","exact","imitation","imitation_finetune"],index=3,format_func=METHODS.get)
        sc=b["scenarios"][name]
        spec=sc["spec"]
        st.caption(f"CVaR confidence {spec['alpha']:.0%} · λ {spec['lam']:g} · assumed latency opportunity cost {spec['latency_bps_per_second']:g} NAV bps/s")
        html(risk_summary(sc,method))
        st.caption("The illustrative separation preset was selected after examining the earlier sensitivity grid. The opportunity cost is stipulated, not a measured fund expense.")
        st.markdown("### Learning convergence")
        rows=[]
        for r in sc["rows"]:
            m=r["metrics"];rows.append(dict(method=METHODS.get(r["method"],r["method"]),policy="Neutral" if r["policy"]=="rn" else "Risk-sensitive",
                seed=r["seed"],objective=m["objective_bps"],proxy_es=m["proxy_es_bps"],mean_proxy_loss=m["mean_proxy_loss_bps"],
                mean_cost=m["mean_cost_bps"],workers=m["mean_workers"],voluntary_stop=m["voluntary_stop_probability"],oracle_gap=r["oracle_gap_bps"]))
        for k in ("oracle_rn","oracle_rs","fixed_news_fund","one_news","untrained"):
            m=sc["benchmarks"]["rows"][k];rows.append(dict(method=METHODS[k],policy="Baseline",seed=None,objective=m["objective_bps"],
                proxy_es=m["proxy_es_bps"],mean_proxy_loss=m["mean_proxy_loss_bps"],mean_cost=m["mean_cost_bps"],workers=m["mean_workers"],
                voluntary_stop=m["voluntary_stop_probability"],oracle_gap=m["objective_bps"]-sc["benchmarks"]["oracle"]["objective_bps"]))
        df=pd.DataFrame(rows)
        learned=df[df.policy=="Risk-sensitive"]
        chart=alt.Chart(learned).mark_bar(color="#007e80",cornerRadiusEnd=3).encode(
            x=alt.X("mean(oracle_gap):Q",title="Mean gap to exact optimum (proxy NAV bps)"),
            y=alt.Y("method:N",sort="-x",title=None),tooltip=["method",alt.Tooltip("mean(oracle_gap):Q",format=".4f")]).properties(height=175)
        st.altair_chart(chart,use_container_width=True)
        st.caption("Sampled REINFORCE averages all recorded seeds. Deterministic model-informed methods are evaluated once. Oracle imitation is not purely experience-based RL.")
        st.markdown("### Resource–tail risk trade-off")
        colors=alt.Scale(domain=["Neutral","Risk-sensitive","Baseline"],range=["#7A65B0","#007E80","#7C8CA3"])
        chart=alt.Chart(df).mark_circle(size=100,opacity=.85).encode(
            x=alt.X("mean_cost:Q",title="Mean modelled operational cost (NAV bps)",scale=alt.Scale(zero=False)),
            y=alt.Y("proxy_es:Q",title="Proxy Expected Shortfall (NAV bps)",scale=alt.Scale(zero=False)),
            color=alt.Color("policy:N",scale=colors,title=None),
            tooltip=["method","policy","seed",alt.Tooltip("mean_cost:Q",format=".3f"),alt.Tooltip("proxy_es:Q",format=".3f"),alt.Tooltip("objective:Q",format=".3f")]).properties(height=300)
        st.altair_chart(chart,use_container_width=True)
        with st.expander("All evaluated policies and scenario assumptions"):
            st.dataframe(df,hide_index=True,use_container_width=True)
            st.json(spec,expanded=False)
            st.caption(b.get("note",""))
        st.download_button("Export selected model scenario",json.dumps(sc,indent=2),file_name=name+"-model.json")
    except (OSError,ValueError,KeyError,TypeError) as err:st.info("Load the offline convergence benchmark: "+str(err))
    try:
        b=read(sens)
        if b["kind"]!="native_proxy_tail_sensitivity_v1" or len(b["rows"])!=120:raise ValueError("wrong or incomplete sensitivity benchmark")
        st.markdown("### Sensitivity explorer")
        c=st.columns(3)
        alpha=c[0].select_slider("CVaR confidence",options=[.8,.9,.95,.99],value=.99)
        lam=c[1].select_slider("Risk aversion",options=[.1,.5,1.],value=1.)
        loss=c[2].radio("Loss model",["severity_mixture","legacy"],format_func=lambda x:x.replace("_"," ").title())
        selected=[r for r in b["rows"] if r["model"]==loss and r["alpha"]==alpha and r["lam"]==lam]
        if len(selected)!=5:raise ValueError("incomplete selected scenario")
        gain=pd.DataFrame([dict(latency=r["latency_bps_per_second"],gain=r["oracle_objective_gain_bps"]) for r in selected])
        long=pd.DataFrame([dict(latency=r["latency_bps_per_second"],policy=label,proxy_es=r[key]["proxy_es_bps"]) for r in selected for label,key in (("Neutral","oracle_rn"),("Risk-sensitive","oracle_rs"))])
        c=st.columns(2)
        with c[0]:
            st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("latency:Q",title="Assumed latency cost (bps/s)"),y=alt.Y("proxy_es:Q",title="Proxy ES (NAV bps)",scale=alt.Scale(zero=False)),
                color=alt.Color("policy:N",scale=alt.Scale(domain=["Neutral","Risk-sensitive"],range=["#7A65B0","#007E80"]),title=None),tooltip=["policy","latency","proxy_es"]).properties(height=235),use_container_width=True)
        with c[1]:
            st.altair_chart(alt.Chart(gain).mark_bar(color="#007e80",cornerRadiusEnd=3).encode(
                x=alt.X("latency:O",title="Assumed latency cost (bps/s)",sort="ascending"),y=alt.Y("gain:Q",title="Exact RS objective gain (proxy bps)"),tooltip=["latency","gain"]).properties(height=235),use_container_width=True)
        st.caption("Precomputed exact policies from the full 120-cell grid. Zero advantage is a valid result. No new training or API calls.")
        with st.expander("Selected grid values"):st.dataframe(gain,hide_index=True)
    except (OSError,ValueError,KeyError,TypeError) as err:st.info("Load the offline sensitivity benchmark: "+str(err))

else:
    st.markdown("### Historical execution library")
    st.info("Authentic previous executions; not part of the matched four-policy comparison.")
    try:
        path=st.text_input("Resource-aware acceptance archive","results/orchestration-acceptance-resource")
        case=st.selectbox("Mandate",["position_risk","summary","accounting"])
        p,r,m=load_case(path,case)
        st.subheader(r["event_id"])
        st.caption(status_name(r["status"]))
        graph([dict(task=t["id"],capability=t["capability"],status=t["status"],depends_on=t["depends_on"]) for t in r["tasks"]])
        with st.expander("Recorded assessment (unreviewed)"):st.json(r["final"],expanded=False)
        with st.expander("Metrics and evidence"):st.json(m,expanded=False)
    except (OSError,ValueError,KeyError,TypeError,StopIteration) as err:st.info("Load the original acceptance archive: "+str(err))
    for policy in ("rl","rsrl"):
        try:
            candidates=sorted(Path("results").glob("demo-native-"+policy+"-*"),reverse=True)
            default=str(candidates[0]) if candidates else "results/demo-native-"+policy
            path=st.text_input("Original native "+policy.upper()+" directory",default)
            p,r=load_single(path)
            if p["policy"]!=policy or p["mode"]!="native":raise ValueError("not the requested native learned archive")
            st.subheader(policy.upper()+" — original native run")
            st.caption("Historical legacy objective; distinct from the upgraded comparison.")
            graph([dict(task=t["id"],capability=t["capability"],status=t["status"],depends_on=t["depends_on"]) for t in r["tasks"]])
            with st.expander("Original controller decisions"):st.json([x["learned_decision"] for x in r["plans"] if "learned_decision" in x],expanded=False)
        except (OSError,ValueError,KeyError,TypeError) as err:st.info("Optional original learned archive: "+str(err))
