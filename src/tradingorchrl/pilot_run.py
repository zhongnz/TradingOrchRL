"""Resumable pilot execution with immutable scientific configuration."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from .budget import atomic_json
from .evidence import digest

def fingerprint(obj):
    return digest(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False))

@contextmanager
def locked_run(path,resume,plan):
    root=Path(path)
    root.mkdir(parents=True,exist_ok=True)
    lock=root/".run.lock"
    # Exclusive create prevents concurrent runners; crash lock requires manual review.
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    try:
        with os.fdopen(fd,"w") as f:
            f.write(str(os.getpid()))
        plan_path=root/"run_plan.json"
        if resume:
            if not plan_path.exists() or json.loads(plan_path.read_text(encoding="utf-8"))!=plan:
                raise ValueError("resume requires exactly matching run plan and snapshot hashes")
        else:
            if any(p!=lock for p in root.iterdir()):
                raise ValueError("output directory is not empty; use --resume only for matching run")
            atomic_json(plan_path,plan)
        yield root
    finally:
        lock.unlink()

def read_record(path,identity):
    obj=json.loads(path.read_text(encoding="utf-8"))
    if obj.get("identity")!=identity or obj.get("record_sha256")!=fingerprint(obj.get("record")):
        raise ValueError(f"invalid or changed completed worker record: {path.name}")
    record=obj["record"]
    if not isinstance(record.get("report"),str) or not isinstance(record.get("claims"),list):
        raise ValueError("invalid worker record")
    return record

def write_record(path,identity,record):
    # Separate sidecar retains backward-compatible record JSON for summarisation.
    envelope=dict(identity=identity,record=record,record_sha256=fingerprint(record))
    atomic_json(path,envelope)
