from tradingorchrl.empirical_state import encode
from tradingorchrl.workbench import fixture,FixtureWorker

def test_observable_state_and_repeated_text():
    e=fixture();w=FixtureWorker();r=w.run("fundamentals",e,[])
    before=encode(e,[],None);after=encode(e,[r],None);repeat=encode(e,[r,r],None)
    assert before["analyst_count"]==0 and before["matched_quote_fraction"] is None
    assert after["distinct_text_claims"]==1 and after["matched_quote_fraction"]==1
    assert repeat["fundamentals_count"]==2 and repeat["distinct_text_claims"]==1
    assert after["accounted_reported_usd"] is None
    assert not {"review_id","reference_facts","ticker","event_id","future_return","reward"}&set(after)
