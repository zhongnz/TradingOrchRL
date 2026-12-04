"""Point-in-time snapshot and claim contracts for the empirical pilot."""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import math
import re

def timestamp(value):
    t=datetime.fromisoformat(value.replace("Z","+00:00"))
    if t.tzinfo is None:
        raise ValueError("timezone-aware timestamp required")
    return t.astimezone(timezone.utc)

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

@dataclass(frozen=True)
class Source:
    source_id: str
    family: str
    url: str
    text: str
    published_at: str
    available_at: str
    retrieved_at: str
    sha256: str
    availability_basis: str
    tools: tuple

    def validate(self,cutoff,allow_assumed=False):
        times=[timestamp(x) for x in (self.published_at,self.available_at,self.retrieved_at,cutoff)]
        published,available,retrieved,asof=times
        if not published<=available<=asof or retrieved<available:
            raise ValueError(f"invalid or future evidence: {self.source_id}")
        if self.availability_basis not in ("documented","assumed_lag"):
            raise ValueError("unknown availability basis")
        if self.availability_basis!="documented" and not allow_assumed:
            raise ValueError("assumed historical availability requires explicit opt-in")
        if not self.source_id or not self.family or not self.text or digest(self.text)!=self.sha256:
            raise ValueError("source missing or hash mismatch")

@dataclass(frozen=True)
class Event:
    event_id: str
    ticker: str
    cik: str
    as_of: str
    exposure_bps: float
    sources: tuple

    def validate(self,allow_assumed=False):
        timestamp(self.as_of)
        if not re.fullmatch(r"[A-Z0-9.-]{1,15}",self.ticker) or not re.fullmatch(r"\d{1,10}",self.cik):
            raise ValueError("invalid instrument")
        if not self.event_id or not math.isfinite(self.exposure_bps) or not 0<=self.exposure_bps<=10000:
            raise ValueError("invalid event or exposure")
        ids=[s.source_id for s in self.sources]
        if len(ids)!=len(set(ids)):
            raise ValueError("duplicate source ID")
        for s in self.sources:
            s.validate(self.as_of,allow_assumed)
        return self

    @classmethod
    def from_dict(cls,obj):
        return cls(**{**obj,"sources":tuple(Source(**s) for s in obj["sources"])})

    def to_dict(self):
        return asdict(self)

def validate_claims(raw,sources):
    """Check citation presence/quotation only; never infer claim truth or materiality."""
    by_id={s.source_id:s for s in sources}
    out=[]
    if not isinstance(raw,list):
        raise ValueError("claims must be a list")
    for i,c in enumerate(raw):
        if not isinstance(c,dict) or not isinstance(c.get("claim"),str) or not c["claim"].strip():
            raise ValueError("invalid claim")
        citations=c.get("citations",[])
        if not isinstance(citations,list):
            raise ValueError("citations must be a list")
        checked=[]
        for citation in citations:
            if not isinstance(citation,dict):
                raise ValueError("invalid citation")
            sid=citation.get("source_id")
            quote=citation.get("quote")
            match=isinstance(sid,str) and sid in by_id and isinstance(quote,str) and bool(quote.strip()) and quote in by_id[sid].text
            checked.append(dict(source_id=sid,quote=quote,exact_quote_match=match))
        out.append(dict(claim_id=f"C{i+1:03d}",claim=c["claim"],citations=checked,
                        citation_status="matched" if checked and all(x["exact_quote_match"] for x in checked) else "unmatched",
                        status="unverified",materiality_bps=None))
    return out

def stress_loss_bps(exposure_bps,shock_fraction):
    if not math.isfinite(exposure_bps) or not math.isfinite(shock_fraction) or not 0<=exposure_bps<=10000 or not 0<=shock_fraction<=1:
        raise ValueError("invalid hypothetical exposure/shock")
    return exposure_bps*shock_fraction
