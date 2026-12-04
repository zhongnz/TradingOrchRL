"""Conservative point-in-time SEC Company Facts selection.

Company Facts is a retrospective aggregate, not a historical API snapshot.
Never expose the raw response to a policy. Filter exact period, unit, form,
accession and acceptance + assumed dissemination lag; no silent fallback.
"""
from datetime import date, timedelta
from decimal import Decimal
import json
import re
from .evidence import timestamp
from .evaluation import decimal, numerical_check

FORMS={"10-Q","10-K"}
# Deliberately limited standard entity-wide concepts; no segment inference.
CONCEPTS={
    "revenue":("RevenueFromContractWithCustomerExcludingAssessedTax","SalesRevenueNet"),
    "gross_profit":("GrossProfit",),
    "operating_expenses":("OperatingExpenses",),
    "operating_income":("OperatingIncomeLoss",),
    "net_income":("NetIncomeLoss",),
    "diluted_eps":("EarningsPerShareDiluted",),
    "operating_cash_flow":("NetCashProvidedByUsedInOperatingActivities",),
    "investing_cash_flow":("NetCashProvidedByUsedInInvestingActivities",),
    "financing_cash_flow":("NetCashProvidedByUsedInFinancingActivities",),
    "repurchases_cash_outflow":("PaymentsForRepurchaseOfCommonStock",),
    "cash":("CashAndCashEquivalentsAtCarryingValue",),
    "assets":("Assets",),
    "liabilities":("Liabilities",),
    "equity":("StockholdersEquity",),
    "current_liabilities":("LiabilitiesCurrent",),
    "noncurrent_liabilities":("LiabilitiesNoncurrent",),
    "current_marketable_securities":("MarketableSecuritiesCurrent",),
    "noncurrent_marketable_securities":("MarketableSecuritiesNoncurrent",),
}

def requests_from_inventory(inventory,quarter_starts):
    """Quarter starts must be explicit; never infer calendar quarter/YTD."""
    requests=[]
    for fact in inventory["facts"]:
        key=fact["id"].removesuffix("_prior")
        if key not in CONCEPTS:
            continue
        if fact["scope"]!="Apple_consolidated":
            raise ValueError("unsupported reference scope for this mapping")
        end,kind=fact["period"].split("_")
        start=quarter_starts[end] if kind=="quarter" else None
        if kind not in ("quarter","instant"):
            raise ValueError("unsupported period")
        unit={"USD_million":"USD","USD_per_share":"USD/shares"}[fact["unit"]]
        requests.append(dict(fact_id=fact["id"],concepts=list(CONCEPTS[key]),unit=unit,start=start,end=end))
    return requests

def filing_metadata(client,cik,start,end):
    """Join Company Facts accession to submissions acceptance timestamps."""
    history=client.submissions(cik)["filings"]
    tables=[history["recent"]]
    for f in history.get("files",[]):
        if f["filingFrom"]<=end and f["filingTo"]>=start:
            name=f["name"]
            if not re.fullmatch(r"CIK\d{10}-submissions-\d+\.json",name):
                raise ValueError("invalid archive filename")
            tables.append(json.loads(client.fetch("https://data.sec.gov/submissions/"+name)))
    result={}
    for table in tables:
        fields=("accessionNumber","filingDate","acceptanceDateTime","form")
        if len({len(table[k]) for k in fields})!=1:
            raise ValueError("inconsistent submission metadata")
        for accn,filed,accepted,form in zip(*(table[k] for k in fields)):
            if start<=filed<=end and form in FORMS and re.fullmatch(r"\d{10}-\d{2}-\d{6}",accn):
                row=dict(accn=accn,filed=filed,accepted_at=accepted,form=form)
                if accn in result and result[accn]!=row:
                    raise ValueError("conflicting accession metadata")
                result[accn]=row
    return result

def select_fact(companyfacts,filings,request,cutoff,*,lag_hours=24,allow_assumed=False):
    if not allow_assumed or type(lag_hours) is not int or lag_hours<24:
        raise ValueError("explicit assumed availability opt-in and >=24h lag required")
    asof=timestamp(cutoff)
    end=date.fromisoformat(request["end"])
    start=date.fromisoformat(request["start"]) if request["start"] else None
    if end>asof.date() or (start and start>end):
        raise ValueError("invalid request period")
    concepts=companyfacts.get("facts",{}).get("us-gaap",{})
    matches=[]
    for concept in request["concepts"]:
        for item in concepts.get(concept,{}).get("units",{}).get(request["unit"],[]):
            if item.get("end")!=request["end"] or item.get("start")!=request["start"]:
                continue
            meta=filings.get(item.get("accn"))
            if not meta or meta["form"] not in FORMS or item.get("form")!=meta["form"] or item.get("filed")!=meta["filed"]:
                continue
            try:
                accepted=timestamp(meta["accepted_at"])
                available=accepted+timedelta(hours=lag_hours)
                if available>asof or date.fromisoformat(meta["filed"])>asof.date() or accepted.date()<end:
                    continue
                val=str(decimal(item["val"]))
            except (ValueError,KeyError,TypeError,AttributeError):
                continue
            matches.append(dict(concept=concept,unit=request["unit"],start=request["start"],end=request["end"],
                                value=val,accn=meta["accn"],filed=meta["filed"],accepted_at=accepted.isoformat(),
                                available_at=available.isoformat(),form=meta["form"]))
    base=dict(fact_id=request["fact_id"],request=request)
    if not matches:
        return dict(**base,status="unavailable",selected=None,candidates=[])
    # Latest eligible submission only; conflicting duplicate contexts/aliases
    # within the latest acceptance timestamp are exposed as ambiguity.
    latest=max(timestamp(x["accepted_at"]) for x in matches)
    rows=[x for x in matches if timestamp(x["accepted_at"])==latest]
    unique={json.dumps(x,sort_keys=True):x for x in rows}
    rows=[unique[k] for k in sorted(unique)]
    if len({decimal(x["value"]) for x in rows})!=1 or len({x["accn"] for x in rows})!=1:
        return dict(**base,status="ambiguous",selected=None,candidates=rows)
    return dict(**base,status="available",selected=rows[0],candidates=rows)

def reconcile(inventory,selected):
    """Compare to independent inventory; output for evaluator, not policy."""
    facts={f["id"]:f for f in inventory["facts"]}
    rows=[]
    for row in selected:
        f=facts[row["fact_id"]]
        if row["status"]!="available":
            rows.append(dict(fact_id=f["id"],status=row["status"]))
            continue
        s=row["selected"]
        # SEC exhibit reports USD millions or cents per share. Compare at
        # issuer display precision, not arbitrarily relaxed tolerance.
        obs=dict(value=s["value"],unit="USD" if s["unit"]=="USD" else "USD_per_share",
                 period=f["period"],scope=f["scope"],
                 rounding_increment="1000000" if s["unit"]=="USD" else "0.01")
        rows.append(dict(fact_id=f["id"],**numerical_check(f,obs)))
    return rows
