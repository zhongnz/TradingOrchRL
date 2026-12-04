"""Deterministic controls for the frozen corporate-event analyst experiment."""
from types import FunctionType

VARIANTS=("A","B","C","D")
PROTOCOL="corporate_event_governance_v1"

def capability_registry(event,names):
    return {name:sorted(s.source_id for s in event.sources if name in s.tools)
            for name in sorted(names)}

def required_sources(event,registry):
    # Prespecified SEC-primary retrieval criterion for this pilot only.
    eligible={sid for ids in registry.values() for sid in ids}
    return sorted(s.source_id for s in event.sources
                  if s.source_id in eligible and s.family.startswith("sec:"))

def mandate(event):
    return (
        f"\nCorporate-event investigation mandate: investigate the earnings disclosure "
        f"for {event.ticker} at frozen cutoff {event.as_of}. Prioritise company-specific "
        "primary evidence. Identify reported earnings, material financial changes, "
        "risks and uncertainties with exact supporting quotations; distinguish reported "
        "facts from interpretation. Do not substitute broad macro commentary for the "
        "corporate event. Do not use future or live information. If evidence is "
        "insufficient, state precisely what was not retrieved.\n"
    )

def masked_factory(factory,tools):
    """Clone the pinned factory's globals; never mutate the upstream module.

    The pinned native factories resolve TOOLS from module globals both for
    their prompt and bind_tools call. Fail closed if that interface changes.
    """
    if not isinstance(factory,FunctionType) or "TOOLS" not in factory.__globals__:
        raise RuntimeError("pinned analyst tool interface changed")
    scope=dict(factory.__globals__,TOOLS=tuple(tools))
    clone=FunctionType(factory.__code__,scope,factory.__name__,factory.__defaults__,factory.__closure__)
    clone.__kwdefaults__=factory.__kwdefaults__
    return clone

def coverage_metrics(record,required):
    evidence=record["evidence"]
    eligible=set(evidence["eligible_source_ids"])
    served=set(evidence["served_source_ids"])
    required=set(required)
    missing=required-served
    calls=record["calls"]
    unavailable=sum(c["status"]=="unavailable" for c in calls)
    blocked=sum(c["status"]=="blocked" for c in calls)
    matched=sum(c["citation_status"]=="matched" for c in record["claims"])
    parsed=record["claim_parse_status"]=="parsed"
    text=bool(record["report"].strip())
    retrieval_complete=bool(required) and not missing
    return dict(eligible_sources=len(eligible),served_sources=len(served),
                eligible_source_coverage=len(eligible&served)/len(eligible) if eligible else None,
                required_sources=sorted(required),missing_required_sources=sorted(missing),
                primary_retrieval_complete=retrieval_complete,
                tool_calls=len(calls),unavailable_calls=unavailable,blocked_calls=blocked,
                unavailable_or_blocked_rate=(unavailable+blocked)/len(calls) if calls else None,
                structured_claims=len(record["claims"]),matched_claims=matched,
                claim_parse_success=parsed,report_present=text,
                investigation_status=("retrieval_complete" if retrieval_complete and text and parsed
                                      else "incomplete"),
                factual_accuracy=None,semantic_completion=None)
