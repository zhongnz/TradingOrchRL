"""Offline retrospective evaluation. Normalisation never establishes claim truth."""
import json
import re
from decimal import Decimal, InvalidOperation
from collections import Counter
from .evidence import digest

VERSION="financial_evaluation_v1"

def quote_status(quote,text):
    if not isinstance(quote,str) or not quote.strip():
        return "missing_quote"
    if quote in text:
        return "exact"
    q,t=(" ".join(v.split()) for v in (quote,text))
    if q in t:
        return "whitespace_normalised"
    # Ordered ellipsis fragments are only a diagnostic, never an exact match
    # or proof that omitted context supports the claim.
    parts=[p.strip() for p in re.split(r"\.{3}|…",q)]
    if len(parts)>1 and all(len(p)>=8 for p in parts):
        pos=0
        for p in parts:
            i=t.find(p,pos)
            if i<0:
                break
            pos=i+len(p)
        else:
            return "ordered_fragments"
    return "unmatched"

def normalise_report(report,sources,served_ids):
    """Return recoverable claims, preserving all errors and raw citation objects.

    sources is source_id -> original frozen text; served_ids is the trial's
    actual retrieval boundary, not the inventory of eligible sources.
    """
    blocks=re.findall(r"```json\s*(.*?)```",report,re.S|re.I)
    try:
        raw=json.loads(blocks[-1] if blocks else report)
        if not isinstance(raw,dict) or not isinstance(raw.get("claims"),list):
            raise ValueError("no claim array")
    except (ValueError,TypeError):
        return dict(parse_status="unparseable",raw_claim_count=None,claims=[],errors=["invalid_or_missing_json"])
    out=[]; errors=[]
    for i,item in enumerate(raw["claims"]):
        if not isinstance(item,dict) or not isinstance(item.get("claim"),str) or not item["claim"].strip():
            errors.append(f"C{i+1:03d}:invalid_claim")
            continue
        checked=[]
        citations=item.get("citations",[])
        if not isinstance(citations,list):
            errors.append(f"C{i+1:03d}:invalid_citation_array")
            citations=[]
        for c in citations:
            repairs=[]; sid=None; quote=None
            if isinstance(c,dict):
                sid=c.get("source_id")
                quote=c.get("quote")
                alias=c.get("exact_quote")
                if quote is None and isinstance(alias,str):
                    quote=alias
                    repairs.append("exact_quote_alias")
                elif alias is not None and quote!=alias:
                    quote=None
                    repairs.append("conflicting_quote_fields")
            elif isinstance(c,str):
                # Known ID + colon + exactly one quoted span. Ambiguous
                # multi-span strings are retained but never guessed apart.
                for key in sorted(sources,key=len,reverse=True):
                    if c.startswith(key+":"):
                        sid=key
                        tail=c[len(key)+1:].strip()
                        m=re.fullmatch(r'"([^"]+)"',tail,re.S)
                        if m:
                            quote=m[1]
                            repairs.append("citation_string")
                        else:
                            repairs.append("ambiguous_citation_string")
                        break
            if not isinstance(sid,str) or sid not in sources:
                status="unknown_source"
            elif sid not in served_ids:
                status="not_served"
            else:
                status=quote_status(quote,sources[sid])
            checked.append(dict(raw=c,source_id=sid,quote=quote,repairs=repairs,status=status))
        out.append(dict(claim_id=f"C{i+1:03d}",claim=item["claim"],citations=checked,
                        status="unverified",materiality_bps=None))
    return dict(parse_status="partial" if errors else "parsed",raw_claim_count=len(raw["claims"]),claims=out,errors=errors)

def decimal(value):
    try:
        d=Decimal(str(value))
    except InvalidOperation as e:
        raise ValueError("invalid decimal") from e
    if not d.is_finite():
        raise ValueError("nonfinite number")
    return d

SCALE={"USD":Decimal(1),"USD_thousand":Decimal(1000),"USD_million":Decimal(1000000),"USD_billion":Decimal(1000000000)}
def numerical_check(fact,observation):
    """Compare explicitly mapped numbers only; not an NLP entailment engine.

    Reviewer supplies observed value, unit, period and rounding precision.
    Unknown scope/period/unit stays indeterminate. No automatic materiality.
    """
    if observation.get("period")!=fact["period"] or observation.get("scope")!=fact["scope"]:
        return {"status":"indeterminate","reason":"period_or_scope_mismatch"}
    fu,ou=fact["unit"],observation.get("unit")
    if fu==ou:
        scale=Decimal(1)
    elif fu in SCALE and ou in SCALE:
        scale=SCALE[ou]/SCALE[fu]
    else:
        return {"status":"indeterminate","reason":"unit_mismatch"}
    try:
        expected=decimal(fact["value"])
        observed=decimal(observation["value"])*scale
        increment=decimal(observation["rounding_increment"])*scale
        if increment<=0:
            raise ValueError("nonpositive increment")
    except (ValueError,KeyError,TypeError):
        return {"status":"indeterminate","reason":"invalid_numeric_observation"}
    error=abs(expected-observed)
    return dict(status="within_rounding" if error<=increment/2 else "numeric_mismatch",
                expected=str(expected),observed=str(observed),unit=fu,absolute_error=str(error),
                tolerance=str(increment/2))

def inventory_checks(inventory):
    facts={f["id"]:f for f in inventory["facts"]}
    checks=[]
    for check in inventory.get("identities",[]):
        target=facts[check["target"]]
        total=Decimal(0)
        for term in check["terms"]:
            f=facts[term["id"]]
            if f["unit"]!=target["unit"] or f["period"]!=target["period"]:
                raise ValueError("incompatible accounting identity")
            total+=decimal(f["value"])*decimal(term["coefficient"])
        checks.append(dict(id=check["id"],expected=target["value"],computed=str(total),
                           status="pass" if total==decimal(target["value"]) else "fail"))
    return checks

def review_scores(facts,rows):
    """Every inventory fact needs an explicit label; no missing-as-wrong."""
    by_id={f["id"]:f for f in facts}
    labels={r["fact_id"]:r for r in rows}
    if len(labels)!=len(rows) or set(labels)!=set(by_id):
        raise ValueError("complete unique inventory review required")
    allowed={"correct","incorrect","omitted","indeterminate"}
    if any(r.get("status") not in allowed or not r.get("reviewer") for r in rows):
        raise ValueError("reviewer and explicit label required for every fact")
    c=Counter(r["status"] for r in rows)
    # Indeterminate is NOT silently omitted from the denominator. Report bounds.
    n=len(facts)
    if not n:
        raise ValueError("empty inventory")
    determinate=c["correct"]+c["incorrect"]
    return dict(counts=dict(c),inventory_size=n,
        coverage_lower=c["correct"]/n,coverage_upper=(c["correct"]+c["indeterminate"])/n,
        mapped_numeric_precision=c["correct"]/determinate if determinate else None,
        note="Fact-level reviewed coverage; not all-prose claim precision or economic utility.")
