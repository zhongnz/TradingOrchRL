"""Opt-in bounded format recovery; raw reports and citation status are preserved."""
import json
import re
from .workbench import observable

def recover(event,record):
    original=observable(event,record)
    report=record["report"]
    original["format_recovery"]="none"
    if len(report)>160000:
        return original
    # Exactly one unambiguous JSON claim block; tolerate the observed 3/4 fence mismatch. No invented closing delimiters,
    # string repair, or extraction of claims from arbitrary prose.
    candidates=[]
    for match in re.finditer(r"(?m)^ {0,3}\x60{3}(?:json)?[ \t]*\r?\n([\s\S]*?)^ {0,3}\x60{3,4}[ \t]*(?:\r?$)",report,re.I):
        try:
            obj=json.loads(match[1])
        except (ValueError,TypeError):
            continue
        if isinstance(obj,dict) and isinstance(obj.get("claims"),list):
            candidates.append(obj)
    if len(candidates)>1:
        original.update(normalised_claims=[],recovered_claims=0,exactly_quoted_claims=0,
                        quotation_fraction=None,parse_status="ambiguous",format_recovery="ambiguous_blocks")
        return original
    if original["parse_status"]!="unparseable" or len(candidates)!=1:
        return original
    raw=candidates[0]
    if len(raw["claims"])>100:
        return original
    recovered=observable(event,dict(record,report=json.dumps(raw,ensure_ascii=False)))
    recovered["format_recovery"]="single_unlabelled_json_block"
    return recovered
