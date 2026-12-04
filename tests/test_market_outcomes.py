from datetime import datetime,timedelta,timezone
from types import SimpleNamespace
import pytest
from tradingorchrl.market_outcomes import event_market

def fixture():
    days=[datetime(2025,1,1,14,30,tzinfo=timezone.utc)+timedelta(days=i) for i in range(30)]
    cal=[dict(session=d.date().isoformat(),open_at=d,close_at=d+timedelta(hours=6,minutes=30)) for d in days]
    bars={("AAPL",s["session"]):dict(open=100+i,close=101+i,volume=1000,
           available_at=s["close_at"]+timedelta(minutes=1),corporate_action="none") for i,s in enumerate(cal)}
    e=SimpleNamespace(ticker="AAPL",as_of=(cal[5]["close_at"]+timedelta(minutes=2)).isoformat())
    return e,cal,bars

def test_strict_future_entry_and_split():
    e,c,b=fixture()
    f,labels=event_market(e,c,b,lookback=3,horizons=(1,5),delays=(0,))
    assert f["status"]=="available"
    assert f["bars"][-1]["session"]==c[5]["session"]
    assert labels[0]["entry_session"]==c[6]["session"]
    assert labels[0]["price_return"]==pytest.approx(107/106-1)
    _,labels=event_market(e,c,b,lookback=3,horizons=(1,5),delays=(0,),label_boundary=c[8]["open_at"].isoformat())
    assert labels[0]["status"]=="available"
    assert labels[1]["reason"]=="crosses_split_boundary"

def test_missing_sessions_and_actions():
    e,c,b=fixture()
    del b[("AAPL",c[4]["session"])]
    del b[("AAPL",c[7]["session"])]
    f,labels=event_market(e,c,b,lookback=3,horizons=(1,5),delays=(0,))
    assert f["status"]=="unavailable"
    assert labels[1]["reason"]=="missing_bar"
    b[("AAPL",c[6]["session"])]["corporate_action"]="split"
    _,labels=event_market(e,c,b,lookback=3,horizons=(1,),delays=(0,))
    assert labels[0]["reason"]=="corporate_action_or_nontrading"

def test_equal_open_not_executable():
    e,c,b=fixture()
    e.as_of=c[6]["open_at"].isoformat()
    _,labels=event_market(e,c,b,lookback=3,horizons=(1,),delays=(0,))
    assert labels[0]["entry_session"]==c[7]["session"]
