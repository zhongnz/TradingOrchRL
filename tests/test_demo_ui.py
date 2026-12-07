from pathlib import Path
import pytest

def test_demo_loads_without_paid_call():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    path=Path(__file__).resolve().parents[1]/"apps"/"demo.py"
    at=AppTest.from_file(str(path),default_timeout=15).run()
    assert not at.exception
    assert at.title[0].value=="TradingOrchRL"
    at.sidebar.radio[0].set_value("Risk lab").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert len(at.dataframe)==1
    at.sidebar.radio[0].set_value("Research terminal").run()
    assert not at.exception
    assert any("Launch investigation" in b.label for b in at.button)
