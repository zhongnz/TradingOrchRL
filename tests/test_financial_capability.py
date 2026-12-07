import pytest
from test_financial_extraction import fixture
from tradingorchrl.financial_capability import calculate

def test_financial_capability():
    e,entry,m=fixture()
    r=calculate(e,entry,m)
    assert r["status"]=="available"
    assert r["calculations"][0]["absolute_change"]=="10.0"
    assert float(r["calculations"][0]["percentage_change"])==pytest.approx(100/9)
    m["metrics"][0]["value"]="100"
    with pytest.raises(ValueError,match="unexpected"):
        calculate(e,entry,m)
