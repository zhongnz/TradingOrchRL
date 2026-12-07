"""Pure presentation helpers for the read-only meeting application.

Never change execution results or conflate worker quote matches with correctness.
HTML values from archives are escaped; CSS is scoped to the meeting dashboard.
"""
from html import escape
from pathlib import Path

LABELS={"fixed":"Fixed workflow","adaptive":"Adaptive LLM","rl":"Risk-neutral RL","rsrl":"Risk-sensitive RL"}
COLORS={"fixed":"#7C8CA3","adaptive":"#486A9D","rl":"#7A65B0","rsrl":"#007E80"}
CAPS={"fundamentals":"Fundamentals","news":"News","stress":"Stress analysis","verify":"Provenance inspection",
      "retrieve":"Retrieval","financial":"Financial extraction","stop":"Stop","escalate":"Escalate"}
METHODS={"sampled":"Sampled REINFORCE","exact":"Exact gradient","imitation":"Oracle imitation","imitation_finetune":"Imitation + fine-tuning",
         "oracle_rn":"Neutral DP oracle","oracle_rs":"Risk-sensitive DP oracle","fixed_news_fund":"Fixed news → fundamentals",
         "one_news":"One news analyst","untrained":"Untrained"}
PRESET_NAMES={"reference":"Reference · low latency cost","cost_pressure":"Cost pressure · high latency cost",
              "illustrative_separation":"Illustrative separation · 99% confidence"}

STYLE="""<style>
.tor-dashboard {font-family:inherit;color:#142b43;background:#f5f7fa;padding:20px 22px;border-radius:14px;border:1px solid #dbe3ec;line-height:1.45;}
.tor-dashboard * {box-sizing:border-box;}
.tor-dashboard h2,.tor-dashboard h3 {margin:0;color:inherit;letter-spacing:-.025em;}
.tor-dashboard h2 {font-size:25px;font-weight:700;}
.tor-dashboard h3 {font-size:16px;font-weight:650;}
.tor-dashboard p {margin:5px 0 0;font-size:13px;color:#50647b;}
.tor-dashboard .eyebrow {font-size:10px;letter-spacing:.15em;text-transform:uppercase;font-weight:700;color:#526c85;}
.tor-dashboard .hero {display:flex;justify-content:space-between;align-items:flex-start;gap:14px;flex-wrap:wrap;margin-bottom:16px;}
.tor-dashboard .hero-copy {max-width:80%;}
.tor-dashboard .tag {border-radius:5px;padding:5px 9px;background:#e3efef;color:#00686b;font-size:11px;font-weight:700;white-space:nowrap;}
.tor-dashboard .tag.warn {background:#fff0da;color:#865114;}
.tor-dashboard .grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;}
.tor-dashboard .kpi {padding:14px 15px;background:#fff;border:1px solid #dde5ee;border-radius:9px;min-width:0;}
.tor-dashboard .kpi-label {font-size:12px;color:#536980;font-weight:600;}
.tor-dashboard .kpi-value {font-size:28px;font-weight:700;line-height:1.3;letter-spacing:-.04em;font-variant-numeric:tabular-nums;color:#17334c;overflow-wrap:anywhere;}
.tor-dashboard .kpi-note {font-size:11px;color:#60758a;margin-top:2px;}
.tor-dashboard .strip {display:flex;flex-wrap:wrap;gap:8px 20px;margin:10px 0 0;font-size:12px;color:#50647b;}
.tor-dashboard .strip b {color:#19354e;}
.tor-dashboard .flow {border:1px solid #dbe3ec;border-top:4px solid var(--policy);background:#fff;border-radius:8px;padding:13px;min-width:0;}
.tor-dashboard .flow h3 {font-size:15px;min-height:22px;}
.tor-dashboard .flow .meta {display:flex;justify-content:space-between;align-items:center;margin:9px 0 12px;padding-bottom:10px;border-bottom:1px solid #e5ebf2;gap:8px;}
.tor-dashboard .flow .big {font-size:22px;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;}
.tor-dashboard .flow .small {font-size:10px;color:#536980;}
.tor-dashboard .node {background:#f0f4f8;border:1px solid #dce5ee;padding:8px 9px;border-radius:6px;min-height:49px;}
.tor-dashboard .node.worker {background:#edf4fa;border-left:3px solid var(--policy);}
.tor-dashboard .node.stop {background:#e6f1ef;border-color:#c8e2df;}
.tor-dashboard .node.issue {background:#fff0da;border-color:#efd1a7;}
.tor-dashboard .node b {display:block;font-size:13px;line-height:1.25;}
.tor-dashboard .node span {display:block;font-size:10px;margin-top:3px;color:#4c6075;overflow-wrap:anywhere;}
.tor-dashboard .arrow {height:14px;text-align:center;font-size:12px;color:#8195a9;line-height:14px;}
.tor-dashboard .foot {font-size:11px;color:#566d83;margin-top:11px;}
.tor-dashboard .empty {border:1px dashed #aab9c8;border-radius:9px;padding:20px;color:#536980;}
.tor-dashboard .compare {display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:10px;}
.tor-dashboard .bars {background:#fff;border:1px solid #dbe3ec;border-radius:8px;padding:14px;}
.tor-dashboard .bar-label {display:flex;justify-content:space-between;gap:8px;font-size:12px;font-weight:600;margin:12px 0 5px;align-items:center;}
.tor-dashboard .bar-label span:last-child {font-variant-numeric:tabular-nums;}
.tor-dashboard .track {height:9px;background:#e6edf3;border-radius:4px;overflow:hidden;}
.tor-dashboard .fill {height:9px;border-radius:4px;}
.tor-dashboard .split {display:flex;height:17px;overflow:hidden;border-radius:4px;background:#d9e5ed;margin-top:5px;}
.tor-dashboard .split span {display:block;background:#007e80;}
@media(max-width:1050px){.tor-dashboard .grid {grid-template-columns:repeat(2,minmax(0,1fr));}.tor-dashboard .hero-copy{max-width:100%;}}
@media(max-width:580px){.tor-dashboard{padding:14px;}.tor-dashboard .grid,.tor-dashboard .compare{grid-template-columns:1fr;}}
</style>"""

def e(x):return escape(str(x),quote=True)

def status_name(s):
    return "Ready for human review" if s=="finished_review_required" else str(s).replace("_"," ").capitalize()

def default_sensitivity(root="results"):
    """Prefer canonical path, then newest timestamped result by filename."""
    root=Path(root);canonical=root/"native-tail-sensitivity.json"
    if canonical.is_file():return str(canonical)
    candidates=sorted(root.glob("native-tail-sensitivity-*.json"),reverse=True)
    return str(candidates[0] if candidates else canonical)

def kpi(label,value,note):
    return '<div class="kpi"><div class="kpi-label">'+e(label)+'</div><div class="kpi-value">'+e(value)+'</div><div class="kpi-note">'+e(note)+'</div></div>'

def overview(plan,summary):
    rows=summary["rows"];m=plan["mandate"];native=summary["mode"]=="native"
    completed=sum(r["status"]=="finished_review_required" for r in rows)
    tag="RECORDED NATIVE" if native else "SYNTHETIC FIXTURE"
    if not summary["complete"]:tag+=" · PARTIAL"
    tagcls="" if native and summary["complete"] else " warn"
    costs="$"+format(float(summary["total_accounted_usd"]),".5f") if native else "No API"
    return ('<section class="tor-dashboard"><div class="hero"><div class="hero-copy"><div class="eyebrow">01 / Operational comparison</div>'
            '<h2>'+e(plan["event_id"].split("-")[0])+' · '+e(plan["profile"].replace("_"," ").title())+'</h2>'
            '<p>'+e(plan["event_id"])+' · '+e(PRESET_NAMES.get(plan["preset"],plan["preset"]))+'</p></div>'
            '<span class="tag'+tagcls+'">'+tag+'</span></div><div class="grid">'+
            kpi("Ready for human review",str(completed)+"/4","Mechanical completion only")+
            kpi("Accounted API cost",costs,"Across archived completed cases")+
            kpi("API calls",summary["total_api_calls"],str(summary["total_uncertain_attempts"])+" uncertain attempts in archived cases")+
            kpi("Voluntary STOP",str(sum(r["voluntary_stop"] for r in rows))+"/"+str(len(rows)),"Another action remained admissible")+
            '</div><div class="strip"><span>Exposure <b>'+e(format(m["exposure_bps"]/100,".2f"))+'% NAV</b></span>'
            '<span>Task cap <b>'+e(m["max_executions"])+'</b></span><span>Deadline <b>'+e(m["deadline_seconds"])+'s (soft)</b></span>'
            '<span>Learned method <b>'+e(METHODS.get(plan["training_method"],plan["training_method"]))+'</b></span></div>'
            '<div class="foot">'+("Integrity-checked recorded native runs; one run per controller. Human review required." if native else "Invented worker outputs; adaptive fixture is scripted, not a paid LLM.")+'</div></section>')

def bars(rows,key,label,unit,fmt):
    values=[max(0.,float(r[key])) for r in rows];scale=max(values+[1e-12])
    lines=['<div class="bars"><h3>'+e(label)+'</h3>']
    for r,v in zip(rows,values):
        lines.append('<div class="bar-label"><span>'+e(LABELS[r["policy"]])+'</span><span>'+e(fmt(v)+unit)+'</span></div>'
                     '<div class="track"><div class="fill" style="width:'+format(100*v/scale,".6f")+'%;background:'+COLORS[r["policy"]]+'"></div></div>')
    return "".join(lines)+"</div>"

def comparison_bars(rows,native=True):
    return '<section class="tor-dashboard"><div class="eyebrow">Observed resource use</div><div class="compare">'+bars(rows,"seconds","Elapsed time"," s",lambda v:format(v,".1f"))+bars(rows,"accounted_usd","Accounted API expenditure","",lambda v:"$"+format(v,".5f"))+'</div><div class="foot">'+("Independent archived executions; cost is accounted usage, not an invoice." if native else "Synthetic fixture timing; no real API expenditure.")+'</div></section>'

def flows(rows):
    blocks=[]
    for r in rows:
        policy=r["policy"];parts=['<div class="flow" style="--policy:'+COLORS[policy]+'"><h3>'+e(LABELS[policy])+'</h3><p>'+e(status_name(r["status"]))+'</p><div class="meta"><div><div class="big">'+e(format(r["seconds"],".1f"))+'s</div><div class="small">Elapsed</div></div><div><div class="big">'+e(r["analysts"])+'</div><div class="small">Analysts completed</div></div></div>']
        nodes=[]
        for t in r["trajectory"]:
            cap=t["capability"];kind="worker" if cap in ("fundamentals","news") else ""
            if t["status"]!="completed":kind="issue"
            nodes.append('<div class="node '+kind+'"><b>'+e(CAPS.get(cap,cap))+'</b><span>'+e(t["task"])+' · '+e(t["status"])+'</span></div>')
        last=r["decisions"][-1] if r["decisions"] else {}
        if last.get("action")=="stop":
            reason="Voluntary · alternative allowed" if r["voluntary_stop"] else "Only supported action"
            nodes.append('<div class="node stop"><b>STOP</b><span>'+e(reason)+'</span></div>')
        elif last.get("action")=="escalate":
            nodes.append('<div class="node issue"><b>Escalate</b><span>Review required</span></div>')
        parts.append('<div class="arrow">↓</div>'.join(nodes));parts.append("</div>")
        blocks.append("".join(parts))
    return '<section class="tor-dashboard"><div class="eyebrow">Recorded task sequence</div><p style="margin-bottom:12px">Task registration order, not a dependency graph or proof of parallelism.</p><div class="grid">'+("".join(blocks) or '<div class="empty">No completed case archives.</div>')+'</div></section>'

def risk_summary(sc,method):
    """Common evaluation objective, not the risk-neutral training objective."""
    candidates=[r for r in sc["rows"] if r["method"]==method]
    if not candidates:raise ValueError("method unavailable")
    # A sampled seed is not selected post hoc; aggregate all seed rows.
    groups={label:[r["metrics"] for r in candidates if r["policy"]==label] for label in ("rn","rs")}
    def mean(label,key):
        xs=groups[label]
        if not xs:raise ValueError("missing comparator")
        return sum(x[key] for x in xs)/len(xs)
    opt=sc["benchmarks"]["oracle"]["objective_bps"]
    esrn=mean("rn","proxy_es_bps");esrs=mean("rs","proxy_es_bps")
    gap=mean("rs","objective_bps")-opt
    cards=kpi("Neutral proxy ES",format(esrn,".2f")+" bps","Same evaluation confidence")+kpi("Risk-sensitive proxy ES",format(esrs,".2f")+" bps","Hypothetical evidence shortfall")+kpi("RS optimality gap",format(gap,".3f")+" bps","Versus exact model oracle")+kpi("RS objective improvement",format(mean("rn","objective_bps")-mean("rs","objective_bps"),".3f")+" bps","Neutral minus risk-sensitive")
    paths=[]
    for label,title in (("rn","Risk-neutral"),("rs","Risk-sensitive")):
        stop=mean(label,"voluntary_stop_probability")
        paths.append('<div class="bars"><h3>'+title+'</h3><div class="bar-label"><span>Voluntary STOP</span><span>'+format(stop*100,".1f")+'%</span></div><div class="split"><span style="width:'+format(stop*100,".6f")+'%"></span></div><p>Expected workers: '+format(mean(label,"mean_workers"),".3f")+'</p></div>')
    return '<section class="tor-dashboard"><div class="hero"><div><div class="eyebrow">02 / Fitted model evaluation</div><h2>'+e(METHODS.get(method,method))+'</h2><p>Common risk-sensitive evaluation objective · '+e(len(groups["rn"]))+' evaluation(s) per controller</p></div><span class="tag warn">HYPOTHETICAL PROXY</span></div><div class="grid">'+cards+'</div><div class="compare">'+"".join(paths)+'</div><div class="foot">Teal = probability of voluntary stopping. Exact population outcomes in fitted donor model; no actual P&amp;L, no financial validation. Sampled rows are averaged across all recorded seeds.</div></section>'
