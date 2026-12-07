import pytest
from tradingorchrl.demo.meeting_presentation import overview,flows,comparison_bars,risk_summary,default_sensitivity
from tradingorchrl.demo.meeting import run,load_suite
from tradingorchrl.workbench import fixture

def test_presentation_fixture_and_escape(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    root=tmp_path/"meeting"
    run(fixture(),root,updates=2,batch_size=8)
    p,s=load_suite(root)
    p["event_id"]="<script>alert(1)</script>"
    assert "<script>" not in overview(p,s)
    assert "SYNTHETIC FIXTURE" in overview(p,s)
    assert "not a paid LLM" in overview(p,s)
    assert "Task registration order" in flows(s["rows"])
    assert "Synthetic fixture timing" in comparison_bars(s["rows"],False)
    s["rows"][0]["trajectory"][0]["task"]="<img onerror=alert(1)>"
    assert "<img" not in flows(s["rows"])

def test_risk_summary_averages_seeds():
    m=lambda v:dict(proxy_es_bps=v,objective_bps=v,voluntary_stop_probability=.5,mean_workers=1.5)
    sc=dict(rows=[dict(method="sampled",policy=k,metrics=m(v)) for k,vs in (("rn",[10,20,30]),("rs",[8,18,28])) for v in vs],benchmarks={"oracle":{"objective_bps":16.}})
    out=risk_summary(sc,"sampled")
    assert "20.00 bps" in out and "18.00 bps" in out and "2.000 bps" in out
    assert "3 evaluation(s)" in out and "HYPOTHETICAL PROXY" in out

def test_discover_sensitivity(tmp_path):
    for name in ("native-tail-sensitivity-20260101.json","native-tail-sensitivity-20260102.json"):(tmp_path/name).touch()
    assert default_sensitivity(tmp_path).endswith("20260102.json")
    (tmp_path/"native-tail-sensitivity.json").touch()
    assert default_sensitivity(tmp_path).endswith("native-tail-sensitivity.json")
