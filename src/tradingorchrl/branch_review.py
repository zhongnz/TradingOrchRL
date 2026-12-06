"""Conservative review assistance; candidate extraction never adjudicates facts."""
from collections import Counter
from decimal import Decimal
import re
from pathlib import Path
from .channels import read
from .budget import atomic_json
from .pilot_run import fingerprint
from .sweep import prepare_output_dir
from .evaluation import numerical_check, decimal

ALIASES={
    "revenue":r"\b(?:net sales|sales|revenues?)\b",
    "net_income":r"\b(?:net (?:income|earnings|profit|loss)|profit)\b",
    "diluted_eps":r"\b(?:diluted|EPS|earnings per share|profit per share)\b",
    "operating_income":r"\b(?:operating (?:income|profit|loss)|income from operations)\b",
    "operating_cash_flow":r"\b(?:operating cash flow|cash (?:flow|provided|generated|from|used).{0,60}operat(?:ing|ions))\b",
    "credit_loss_provision":r"\b(?:provision for credit losses|credit loss provision)\b",
}
# Explicit currency with a scale or per-share wording only. Do not interpret
# unlabeled table numbers, percentages, dates, signs in prose, or inferred YoY.
NUMBER=re.compile(r"(?<![\w.$])(?P<sign>-?)\$(?P<value>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\d,.])\s*(?P<scale>trillion|billion|million|thousand|bn|mn|per (?:diluted )?share)\b",re.I)
EPS_NUMBER=re.compile(r"(?<![\w.$(])(?P<sign>-?)\$(?P<value>\d+(?:\.\d+)?)(?![\d.,%])(?=\s*(?:[|;,.)]|$))")
SCALES={"trillion":("USD_billion",Decimal(1000)),"billion":("USD_billion",Decimal(1)),"bn":("USD_billion",Decimal(1)),
    "million":("USD_million",Decimal(1)),"mn":("USD_million",Decimal(1)),"thousand":("USD_thousand",Decimal(1)),
    "per share":("USD_per_share",Decimal(1)),"per diluted share":("USD_per_share",Decimal(1))}

def candidates(fact,report,served):
    metric=fact.get("metric_id",fact["id"].rsplit("_",1)[0])
    alias=ALIASES.get(metric)
    if not alias:
        return []
    results=[]
    for line in report.splitlines():
        if not re.search(alias,line,re.I) or len(line)>2000:
            continue
        matches=list(NUMBER.finditer(line))
        if metric=="diluted_eps":
            occupied=[(m.start(),m.end()) for m in matches]
            matches.extend(m for m in EPS_NUMBER.finditer(line) if not any(a<=m.start()<b for a,b in occupied))
        for m in matches:
            # Parenthesised negative values and mixed sign conventions require review.
            if m.start()>0 and line[m.start()-1]=="(":
                continue
            scale=m.groupdict().get("scale")
            unit,mult=SCALES[scale.lower()] if scale else ("USD_per_share",Decimal(1))
            if (metric=="diluted_eps")!=(unit=="USD_per_share"):
                continue
            v=decimal(m["sign"]+m["value"].replace(",",""))
            increment=Decimal(1).scaleb(v.as_tuple().exponent)*mult
            # A numerical-only hypothetical match: period and scope are NOT inferred.
            hypothetical=dict(value=str(v*mult),unit=unit,rounding_increment=str(increment),
                              period=fact["period"],scope=fact["scope"])
            comparison=numerical_check(fact,hypothetical)
            results.append(dict(excerpt=line,number_text=m[0],value=hypothetical["value"],unit=unit,
                rounding_increment=str(increment),numeric_only_status=comparison["status"],
                period=None,scope=None,reference_source_served=fact.get("source_id") in served))
    return results

def assist(prepared,out):
    root=Path(prepared);m=read(root/"manifest.json")
    inv=read(root/"reference_inventories_PRIVATE.json");q=read(root/"review_queue.json")
    if m["kind"]!="development_branching_v1" or fingerprint(inv)!=m["reference_sha256"] or fingerprint(q)!=m["review_queue_sha256"]:
        raise ValueError("prepared review files changed")
    refs={e["event_id"]:{f["id"]:f for f in e["facts"]} for e in inv["events"]}
    suggestions=[];counts=Counter()
    for r in q:
        for label in r["facts"]:
            f=refs[r["event_id"]][label["fact_id"]]
            cs=candidates(f,r["report"],set(r["served_source_ids"]))
            hits=[c for c in cs if c["numeric_only_status"]=="within_rounding"]
            status="one_numeric_match" if len(hits)==1 else "multiple_numeric_matches" if hits else "candidates_no_match" if cs else "no_candidate"
            counts[status]+=1
            suggestions.append(dict(review_id=r["review_id"],event_id=r["event_id"],fact_id=f["id"],
                status=status,candidates=cs,reference_period=f["period"],reference_scope=f["scope"],
                note="Numeric-only triage. Reviewer must establish metric, period, scope, sign, basis and grounding. No candidate does not establish omission."))
    dest=prepare_output_dir(out)
    atomic_json(dest/"suggestions_PRIVATE.json",suggestions)
    atomic_json(dest/"review_queue_UNLABELLED.json",q)
    result=dict(reports=len(q),fact_labels=len(suggestions),candidate_counts=dict(counts),
        review_queue_sha256=fingerprint(q),reference_sha256=fingerprint(inv),suggestions_sha256=fingerprint(suggestions),
        note="No labels filled automatically; no LLM calls; heuristics can miss table values and misassociate numbers.")
    atomic_json(dest/"manifest.json",result)
    return result

def numerical_audit(facts,report):
    by_id={f["id"]:f for f in facts}
    out=[]
    for label in report["facts"]:
        obs=label.get("observation")
        if obs is None:
            continue
        fact=by_id[label["fact_id"]]
        out.append(dict(fact_id=label["fact_id"],label=label["status"],
            **numerical_check(fact,obs),reference_source_served=fact.get("source_id") in report["served_source_ids"]))
    return out

def transition_counts(before,after):
    if set(before)!=set(after):
        raise ValueError("transition inventory changed")
    counts=Counter((before[k],after[k]) for k in before)
    return dict(matrix=[dict(before=a,after=b,count=n) for (a,b),n in sorted(counts.items())],
        corrected=counts["incorrect","correct"],repeated_error=counts["incorrect","incorrect"],
        correct_to_incorrect=counts["correct","incorrect"],
        newly_incorrect=sum(n for (a,b),n in counts.items() if a!="incorrect" and b=="incorrect"),
        omitted_to_correct=counts["omitted","correct"],indeterminate_to_correct=counts["indeterminate","correct"],
        note="Label transitions only; repeated incorrect need not be the same error, and no causal inheritance or prose clarification inferred.")

def paired_contrasts(rows):
    """Within event/repetition contrasts, not paired identical first reports."""
    blocks={}
    for r in rows:
        if r["step"]==1:
            key=(r["event_id"],r["repetition"],tuple(r["branch"]))
            if key in blocks:
                raise ValueError("duplicate second-stage observation")
            blocks[key]=r
    pairs=[]
    for (event,rep,branch),cross in sorted(blocks.items()):
        if branch[0]==branch[1]:
            continue
        same=blocks.get((event,rep,(branch[0],branch[0])))
        if same is None:
            continue
        pairs.append(dict(event_id=event,repetition=rep,cross_branch=list(branch),same_branch=same["branch"],
            cross_new=cross["new_correct_facts"],same_new=same["new_correct_facts"],
            difference=cross["new_correct_facts"]-same["new_correct_facts"]))
    return dict(pairs=pairs,note="Descriptive event/repetition-blocked comparisons; independent first-worker outputs differ. Not a causal handoff estimate or independent market observations.")
