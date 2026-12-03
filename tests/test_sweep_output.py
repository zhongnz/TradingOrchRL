import pytest
from tradingorchrl.sweep import prepare_output_dir,main

def test_fresh_and_empty_directories(tmp_path):
    fresh=tmp_path/"new"
    assert prepare_output_dir(fresh)==fresh
    assert prepare_output_dir(fresh)==fresh

@pytest.mark.parametrize("name",["seed_42_lambda_5.json","convergence.svg","manifest.json",".hidden"])
def test_nonempty_directory_is_preserved(tmp_path,name):
    old=tmp_path/name
    old.write_text("keep me")
    with pytest.raises(ValueError,match="not empty"):
        prepare_output_dir(tmp_path)
    assert old.read_text()=="keep me"

def test_cli_rejects_nonempty_before_running(tmp_path,monkeypatch):
    import tradingorchrl.sweep as sweep
    old=tmp_path/"manifest.json"
    old.write_text("previous run")
    def fail(*args,**kwargs):
        pytest.fail("experiment should not have started")
    monkeypatch.setattr(sweep,"experiment",fail)
    with pytest.raises(SystemExit) as exc:
        main(["--output-dir",str(tmp_path)])
    assert exc.value.code==2
    assert old.read_text()=="previous run"
