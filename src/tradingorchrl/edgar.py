"""Read-only SEC collection. Acceptance is NOT proof of public dissemination."""
import json
import re
import time
from datetime import timedelta, datetime, timezone
from html.parser import HTMLParser
from urllib.request import Request, urlopen
from urllib.parse import urlsplit
from .evidence import Event, Source, digest, timestamp

class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts=[]
        self.hidden=0
    def handle_starttag(self,tag,attrs):
        if tag in ("script","style"):
            self.hidden+=1
        elif tag in ("p","div","tr","td","br","li","h1","h2","h3"):
            self.parts.append(" ")
    def handle_endtag(self,tag):
        if tag in ("script","style") and self.hidden:
            self.hidden-=1
        elif tag in ("p","div","tr","td","li"):
            self.parts.append(" ")
    def handle_data(self,data):
        if not self.hidden:
            self.parts.append(data)
    def text(self):
        return " ".join("".join(self.parts).split())

class ResponseTooLarge(ValueError):
    pass

class FilingIndex(HTMLParser):
    """Read SEC document format table rows."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.active=False
        self.row=None
        self.cell=None
        self.rows=[]
    def handle_starttag(self,tag,attrs):
        if tag=="table":
            self.active=dict(attrs).get("summary")=="Document Format Files"
        elif self.active and tag=="tr":
            self.row=[]
        elif self.row is not None and tag=="td":
            self.cell=[]
    def handle_data(self,data):
        if self.cell is not None:
            self.cell.append(data)
    def handle_endtag(self,tag):
        if tag=="td" and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell=None
        elif tag=="tr" and self.row is not None:
            self.rows.append(self.row)
            self.row=None
        elif tag=="table":
            self.active=False

class Edgar:
    def __init__(self,user_agent,fetch=None):
        if not user_agent or "@" not in user_agent or "\n" in user_agent or "\r" in user_agent:
            raise ValueError("SEC User-Agent must identify researcher and contact email")
        self.user_agent=user_agent
        self.fetch=fetch or self._get
        self.last=0.
    def _get(self,url):
        if urlsplit(url).scheme!="https" or urlsplit(url).hostname not in ("data.sec.gov","www.sec.gov"):
            raise ValueError("SEC HTTPS endpoints only")
        time.sleep(max(0.,.25-(time.monotonic()-self.last)))
        self.last=time.monotonic()
        req=Request(url,headers={"User-Agent":self.user_agent,"Accept-Encoding":"identity"})
        with urlopen(req,timeout=30) as response:
            if urlsplit(response.geturl()).hostname not in ("data.sec.gov","www.sec.gov"):
                raise ValueError("unexpected redirect")
            raw=response.read(25_000_001)
        if len(raw)>25_000_000:
            raise ResponseTooLarge("SEC response exceeds size limit")
        return raw
    def submissions(self,cik):
        if not re.fullmatch(r"\d{1,10}",str(cik)):
            raise ValueError("invalid CIK")
        return json.loads(self.fetch(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"))
    def filings(self,cik,start,end):
        body=self.submissions(cik)["filings"]
        tables=[body["recent"]]
        for f in body.get("files",[]):
            if f["filingFrom"]<=end and f["filingTo"]>=start:
                name=f["name"]
                if not re.fullmatch(r"CIK\d{10}-submissions-\d+\.json",name):
                    raise ValueError("invalid archive filename")
                tables.append(json.loads(self.fetch("https://data.sec.gov/submissions/"+name)))
        found={}
        for table in tables:
            keys=("accessionNumber","filingDate","acceptanceDateTime","form","items","primaryDocument")
            for vals in zip(*(table[k] for k in keys)):
                r=dict(zip(keys,vals))
                if start<=r["filingDate"]<=end and r["form"]=="8-K" and "2.02" in {v.strip() for v in r["items"].split(",")}:
                    found[r["accessionNumber"]]=r
        return sorted(found.values(),key=lambda r:(r["acceptanceDateTime"],r["accessionNumber"]))
    def collect(self,ticker,cik,row,exposure_bps=500):
        accession=row["accessionNumber"]
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}",accession):
            raise ValueError("invalid accession")
        accepted=timestamp(row["acceptanceDateTime"])
        # Deliberately conservative pilot convention, not verified dissemination.
        cutoff=(accepted+timedelta(days=1)).isoformat()
        url=f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-','')}/{accession}.txt"
        try:
            raw=self.fetch(url).decode("utf-8",errors="replace")
        except ResponseTooLarge:
            return self.collect_individual(ticker,cik,row,exposure_bps)
        retrieved=datetime.now(timezone.utc).isoformat()
        sources=[]
        for i,doc in enumerate(re.findall(r"<DOCUMENT>(.*?)</DOCUMENT>",raw,re.I|re.S)):
            typ=re.search(r"<TYPE>\s*([^\r\n<]+)",doc,re.I)
            if not typ or typ[1].strip().upper() not in ("8-K","EX-99.1"):
                continue
            payload=re.search(r"<TEXT>(.*?)</TEXT>",doc,re.I|re.S)
            if not payload:
                continue
            parser=TextExtractor()
            parser.feed(payload[1])
            text=parser.text()
            if not text:
                continue
            # Do not silently truncate the archival document. Reject oversized
            # pilot evidence; later use explicit, auditable chunking.
            if len(text)>200_000:
                raise ValueError("filing document exceeds pilot text limit")
            sources.append(Source(f"{accession}:{i}",f"sec:{accession}",url,text,
                                  accepted.isoformat(),cutoff,retrieved,digest(text),
                                  "assumed_lag",("get_news","get_fundamentals","get_income_statement")))
        if not sources:
            raise ValueError("no 8-K or earnings exhibit parsed")
        return Event(f"{ticker}-{accession}",ticker,str(cik),cutoff,exposure_bps,tuple(sources)).validate(True)

    def collect_individual(self,ticker,cik,row,exposure_bps=500):
        """Bounded fallback; retain only accession-local earnings documents."""
        accession=row["accessionNumber"]
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}",accession) or not re.fullmatch(r"\d{1,10}",str(cik)):
            raise ValueError("invalid accession/CIK")
        accepted=timestamp(row["acceptanceDateTime"])
        cutoff=(accepted+timedelta(days=1)).isoformat()
        base=f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-','')}/"
        parser=FilingIndex()
        parser.feed(self.fetch(base+accession+"-index.htm").decode("utf-8",errors="replace"))
        docs=[]
        for cells in parser.rows:
            if len(cells)<4 or cells[3].upper() not in ("8-K","EX-99.1"):
                continue
            seq,name,typ=cells[0],cells[2].removesuffix(" iXBRL"),cells[3].upper()
            if not re.fullmatch(r"\d+",seq) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.(?:htm|html|txt)",name,re.I) or ".." in name:
                raise ValueError("unsupported indexed document")
            docs.append((int(seq),name,typ))
        if len(docs)>20 or len({d[0] for d in docs})!=len(docs) or len({d[1] for d in docs})!=len(docs):
            raise ValueError("ambiguous or excessive indexed documents")
        primary=[d for d in docs if d[2]=="8-K"]
        if len(primary)!=1 or primary[0][1]!=row["primaryDocument"] or not any(d[2]=="EX-99.1" for d in docs):
            raise ValueError("missing or ambiguous indexed primary/earnings exhibit")
        sources=[]
        for seq,name,typ in sorted(docs):
            url=base+name
            p=TextExtractor()
            p.feed(self.fetch(url).decode("utf-8",errors="replace"))
            text=p.text()
            if not text or len(text)>200_000:
                raise ValueError("indexed document empty or exceeds text limit")
            sources.append(Source(f"{accession}:doc:{seq}",f"sec:{accession}",url,text,
                accepted.isoformat(),cutoff,datetime.now(timezone.utc).isoformat(),digest(text),
                "assumed_lag",("get_news","get_fundamentals","get_income_statement")))
        return Event(f"{ticker}-{accession}",ticker,str(cik),cutoff,exposure_bps,tuple(sources)).validate(True)
