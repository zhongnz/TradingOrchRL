from datetime import date,timedelta
import json
import pytest
from tradingorchrl.market_import import export_requirements,import_bars,write_csv,FIELDS
from tradingorchrl.evidence import Event,Source,digest
from tradingorchrl.budget import atomic_json
from tradingorchrl.pilot_run import fingerprint

def test_market_import(tmp_path):
    split=tmp_path/"split";(split/"events").mkdir(parents=True)
    text="Evidence"
    source=Source("S","sec:A","https://www.sec.gov/x",text,"2025-01-01T00:00:00Z","2025-01-02T00:00:00Z",
        "2026-01-01T00:00:00Z",digest(text),"assumed_lag",("get_news",))
    e=Event("AAPL-0000320193-25-000001","AAPL","320193","2025-02-03T12:00:00Z",500,(source,))
    path="events/"+e.event_id+".json";atomic_json(split/path,e.to_dict())
    atomic_json(split/"manifest.json",dict(kind="sealed_earnings_split_v1",split="development",
        label_boundary="2025-04-01T00:00:00Z",events=[dict(event_id=e.event_id,path=path,sha256=fingerprint(e.to_dict()),as_of=e.as_of,split="development")]))
    days=[date(2025,1,1)+timedelta(days=i) for i in range(90)]
    sessions=[d.isoformat() for d in days if d.weekday()<5]
    cal=tmp_path/"calendar.csv"
    write_csv(cal,("session","open_at","close_at"),[dict(session=d,open_at=d+"T14:30:00Z",close_at=d+"T21:00:00Z") for d in sessions])
    req=export_requirements(split,cal,tmp_path/"req")
    assert req["required_pairs"]==41
    raw=tmp_path/"raw.csv"
    write_csv(raw,FIELDS,[dict(ticker="AAPL",session=d,open="100",close="101",volume="1000",corporate_action="unknown") for d in sessions])
    result=import_bars(split,cal,raw,tmp_path/"imported",provider="fixture",archive_id="fixture",lag_minutes=60,allow_assumed=True)
    assert result["missing_pairs"]==0 and result["corporate_action_counts"]["unknown"]==41
    assert result["ignored_pairs"]==len(sessions)-41
    with pytest.raises(ValueError,match="provenance"):
        import_bars(split,cal,raw,tmp_path/"rejected",provider="fixture",archive_id="fixture",lag_minutes=60,allow_assumed=False)
