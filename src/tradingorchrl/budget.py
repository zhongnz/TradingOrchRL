"""Durable conservative per-request accounting; not a provider billing guarantee."""
import json
import os
from threading import RLock
from functools import wraps
from pathlib import Path
from decimal import Decimal, InvalidOperation

class BudgetExceeded(RuntimeError):
    pass

def atomic_json(path,obj):
    path=Path(path)
    temp=path.with_name(path.name+".tmp")
    with temp.open("w",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,path)

def money(value):
    try:
        x=Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid monetary value") from exc
    if not x.is_finite() or x<0:
        raise ValueError("expected finite nonnegative monetary value")
    return x

def synchronized(fn):
    @wraps(fn)
    def locked(self,*a,**kw):
        with self._mutex:
            return fn(self,*a,**kw)
    return locked

class Budget:
    """Reserve a worst-case stated per-call cost BEFORE invoking a model.

    The input ceiling must cover the model's full billed context, and the
    prices must be conservative upper bounds for the selected provider/model.
    Unknown outcomes retain the full reservation. Actual invoice may differ.
    The caller must hold the run-directory lock for the entire lifetime.
    """
    def __init__(self,path,*,max_calls,limit_usd,input_cap,output_cap,input_rate,output_rate,require_existing=False):
        self._mutex=RLock()
        self.path=Path(path)
        self.max_calls=max_calls
        self.limit=money(limit_usd)
        self.input_cap,self.output_cap=input_cap,output_cap
        self.input_rate,self.output_rate=money(input_rate),money(output_rate)
        if type(max_calls) is not int or max_calls<1 or type(input_cap) is not int or input_cap<1 or type(output_cap) is not int or output_cap<1 or self.limit<=0 or self.input_rate<=0 or self.output_rate<=0:
            raise ValueError("positive call cap, dollar cap, token ceilings and rates required")
        self.terms=dict(input_cap=input_cap,output_cap=output_cap,
                        input_rate=str(self.input_rate),output_rate=str(self.output_rate))
        self.reserve_cost=self.cost(input_cap,output_cap)
        if self.path.exists():
            self.data=json.loads(self.path.read_text(encoding="utf-8"))
            if self.data["terms"]!=self.terms:
                raise ValueError("budget pricing/token terms changed; use a new output directory")
        else:
            if require_existing:
                raise ValueError("resume requires existing budget ledger; refusing to reset spending history")
            self.data=dict(version=1,terms=self.terms,attempts=[])
        self.data["limits"]=dict(max_calls=max_calls,limit_usd=str(self.limit))
        self.save()
    def cost(self,i,o):
        return (self.input_rate*i+self.output_rate*o)/Decimal(1000000)
    @synchronized
    def save(self):
        atomic_json(self.path,self.data)
    @synchronized
    def spent(self):
        return sum((money(a["accounted_usd"]) for a in self.data["attempts"]),Decimal(0))
    @synchronized
    def reserve(self,context):
        if any(a["status"]=="overrun" for a in self.data["attempts"]):
            raise BudgetExceeded("reported usage exceeded stated token ceiling; new calls blocked")
        if len(self.data["attempts"])>=self.max_calls or self.spent()+self.reserve_cost>self.limit:
            raise BudgetExceeded("call or estimated-dollar reservation limit reached")
        i=len(self.data["attempts"])
        self.data["attempts"].append(dict(index=i,context=context,status="reserved",
             accounted_usd=str(self.reserve_cost),usage=None))
        self.save()
        return i
    @synchronized
    def finish(self,index,usage):
        a=self.data["attempts"][index]
        if a["status"]!="reserved":
            raise ValueError("attempt already settled")
        a["usage"]=usage
        if isinstance(usage,dict):
            i,o=usage.get("input_tokens"),usage.get("output_tokens")
            if type(i) is int and type(o) is int and i>=0 and o>=0:
                a["accounted_usd"]=str(self.cost(i,o))
                a["status"]="reported" if i<=self.input_cap and o<=self.output_cap else "overrun"
            else:
                a["status"]="unknown"
        else:
            a["status"]="unknown"
        self.save()
        if a["status"]=="overrun":
            raise BudgetExceeded("provider reported usage above stated token ceiling; review ledger")
    @synchronized
    def summary(self):
        return dict(attempts=len(self.data["attempts"]),accounted_usd=str(self.spent()),
                    next_call_reservation_usd=str(self.reserve_cost),
                    max_calls=self.max_calls,limit_usd=str(self.limit),
                    uncertain_attempts=sum(a["status"] in ("reserved","unknown") for a in self.data["attempts"]))
