"""Dependency-free diagnostic SVG figures. No extrapolated smooth frontiers."""
from html import escape
from collections import defaultdict
import numpy as np

COLORS=("#2563eb","#0d9488","#dc2626","#7c3aed","#a16207","#64748b",
        "#db2777","#0891b2","#4d7c0f","#4338ca","#9333ea")

def draw(path,groups,xlabel,ylabel,title,subtitle,connected=True):
    width,height=1050,590
    left,right,top,bottom=100,725,85,485
    xs=[x for rows in groups.values() for x,y in rows]
    ys=[y for rows in groups.values() for x,y in rows]
    xmin,xmax=min(xs),max(xs)
    ymin,ymax=min(ys),max(ys)
    xp=max((xmax-xmin)*.05,1e-8)
    yp=max((ymax-ymin)*.08,1e-8)
    xmin-=xp; xmax+=xp; ymin-=yp; ymax+=yp
    def X(x): return left+(x-xmin)/(xmax-xmin)*(right-left)
    def Y(y): return bottom-(y-ymin)/(ymax-ymin)*(bottom-top)
    def label(x,y,s,**attrs):
        attributes=" ".join(f'{k.replace("_","-")}="{escape(str(v))}"' for k,v in attrs.items())
        return f'<text x="{x}" y="{y}" {attributes}>{escape(str(s))}</text>'
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Arial,sans-serif" font-size="12" fill="#172033">',
           '<rect width="100%" height="100%" fill="white"/>',
           label(left,32,title,font_size=22,font_weight="bold"),
           label(left,55,subtitle,fill="#475569")]
    for i in range(6):
        x=xmin+(xmax-xmin)*i/5; y=ymin+(ymax-ymin)*i/5
        parts += [f'<path d="M{X(x)} {top} V{bottom} M{left} {Y(y)} H{right}" stroke="#e2e8f0" fill="none"/>',
                  label(X(x),bottom+19,f"{x:.3g}",text_anchor="middle"),
                  label(left-10,Y(y)+4,f"{y:.3g}",text_anchor="end")]
    parts += [f'<path d="M{left} {top} V{bottom} H{right}" fill="none" stroke="#334155"/>',
              label((left+right)/2,bottom+52,xlabel,text_anchor="middle",font_size=14),
              f'<g transform="translate(23 {(top+bottom)/2}) rotate(-90)">{label(0,0,ylabel,text_anchor="middle",font_size=14)}</g>']
    for i,(name,rows) in enumerate(groups.items()):
        color=COLORS[i%len(COLORS)]
        if connected:
            coords=" ".join(f"{X(x):.3f},{Y(y):.3f}" for x,y in rows)
            parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.8" opacity=".75"/>')
        for x,y in rows:
            parts.append(f'<circle cx="{X(x):.3f}" cy="{Y(y):.3f}" r="3.4" fill="{color}"><title>{escape(name)}: {x:.5g}, {y:.5g}</title></circle>')
        ly=top+18*i
        parts += [f'<circle cx="750" cy="{ly-4}" r="4" fill="{color}"/>',label(762,ly,name)]
    parts += [label(left,575,"Synthetic model diagnostics only; not financial performance evidence.",fill="#475569"),"</svg>"]
    path.write_text("\n".join(parts),encoding="utf-8")

def plot_frontier(path,rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["policy"]].append((r["mean_es_bps"],r["mean_economic_cost_bps"]))
    draw(path,groups,"Expected Shortfall (NAV bps)","Mean economic cost (NAV bps)",
         "Risk–efficiency trade-offs","Across-seed mean points at sampled risk weights; lower-left is preferable.",False)

def plot_convergence(path,rows):
    # Show E5 once (same seed/training at every lambda) and E6 for largest lambda.
    largest=max(r["lambda"] for r in rows)
    smallest=min(r["lambda"] for r in rows)
    grouped=defaultdict(list)
    for r in rows:
        if (r["policy"]=="E5_rl" and r["lambda"]==smallest) or (r["policy"]=="E6_risk_rl" and r["lambda"]==largest):
            grouped[(r["policy"],r["lambda"],r["total_training_episodes"])].append(r["optimality_gap_bps"])
    groups=defaultdict(list)
    for (policy,lam,episodes),values in sorted(grouped.items()):
        groups[f"{policy} (sweep λ={lam:g})"].append((episodes,float(np.mean(values))))
    draw(path,groups,"Total training episodes (including quantile batches)","Mean optimality gap (NAV bps)",
         "RL convergence against exact DP","Each policy evaluated under its own training objective; zero gap is optimal.")
