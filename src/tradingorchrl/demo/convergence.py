"""Exact gradients and oracle distillation for the existing masked linear policy.

All evaluations are in the fitted operational donor model, not held-out
financial performance. The oracle has a larger policy class than the student.
"""
from dataclasses import asdict,replace
import math
import numpy as np
from ..exact import weighted_tail
from .native_learning import ACTIONS,FEATURES,Environment,Policy,Spec,train,features
from .tail_benchmark import atoms,oracle,distribution,benchmarks

METHODS=("sampled","exact","imitation","imitation_finetune")
PRESETS={
    "reference":dict(alpha=.95,lam=.5,latency_bps_per_second=.02),
    "cost_pressure":dict(alpha=.95,lam=.5,latency_bps_per_second=1.),
    "illustrative_separation":dict(alpha=.99,lam=1.,latency_bps_per_second=1.),
}

class Tree:
    """Enumerate operational paths once; integrate terminal severity analytically."""
    def __init__(self,env):
        self.env=env;self.states=[];self.index={};self.paths=[];self.base=[];self.cost=[];losses=[]
        def visit(o,path,w):
            if o not in self.index:
                self.index[o]=len(self.states);self.states.append(o)
            i=self.index[o]
            for a in env.actions(o):
                nxt=path+[i*3+ACTIONS.index(a)]
                if a=="stop":
                    cost,ls=atoms(env,o)
                    for q,l in ls:
                        self.paths.append(nxt);self.base.append(w*q);self.cost.append(cost);losses.append(l)
                else:
                    for q,n in env.outcomes(o,a):visit(n,nxt,w*q)
        visit(env.initial,[],1.)
        self.n=len(self.states);self.x=np.stack([features(o) for o in self.states])
        self.mask=np.array([[a in env.actions(o) for a in ACTIONS] for o in self.states])
        self.paths=np.array([p+[self.n*3]*(3-len(p)) for p in self.paths],dtype=int)
        self.base=np.array(self.base);self.cost=np.array(self.cost);self.loss=np.array(losses)
        self.support,self.loss_idx=np.unique(self.loss,return_inverse=True)

    def probabilities(self,w):
        logits=np.where(self.mask,self.x@w.T,-np.inf)
        p=np.exp(logits-logits.max(axis=1,keepdims=True))
        return p/p.sum(axis=1,keepdims=True)

    def objective(self,w,eta=None):
        p=self.probabilities(w);mass=self.base*np.prod(np.append(p.ravel(),1.)[self.paths],axis=1)
        if not np.isclose(mass.sum(),1.,atol=1e-9):raise ArithmeticError("invalid path mass")
        c=self.env.spec
        dist=dict(zip(self.support,np.bincount(self.loss_idx,weights=mass,minlength=len(self.support))))
        var,es=weighted_tail(dist,c.alpha)
        threshold=var if eta is None else eta
        values=self.cost+self.loss+c.lam*np.maximum(self.loss-threshold,0)/(1-c.alpha)
        v=float(mass@values+c.lam*threshold)
        # Exact score-function sum, holding one globally optimal eta fixed.
        agg=np.bincount(self.paths.ravel(),weights=np.repeat(mass*values,3),minlength=self.n*3+1)[:-1].reshape(self.n,3)
        g=(agg-p*agg.sum(axis=1,keepdims=True)).T@self.x
        return v,g,float(var),float(es)

    def imitation(self,w,teacher):
        p=self.probabilities(w)
        targets=np.array([ACTIONS.index(teacher.choose(o,self.env.actions(o))) for o in self.states])
        # Equal mass by nontrivial decision stage, then uniform over states.
        # Counterfactual coverage prevents only learning the oracle's own path.
        nontrivial=self.mask.sum(axis=1)>1
        stages=np.array([o.steps for o in self.states]);weight=np.zeros(self.n)
        unique=np.unique(stages[nontrivial])
        for s in unique:
            m=nontrivial&(stages==s);weight[m]=1/(len(unique)*m.sum())
        target=np.eye(3)[targets]
        ce=-float(weight@np.log(np.maximum(p[np.arange(self.n),targets],1e-300)))
        g=((p-target)*weight[:,None]).T@self.x
        return ce,g

def descend(w,fn,updates):
    """Bounded normalised descent with backtracking on the stated objective."""
    w=w.copy();hist=[]
    for i in range(updates):
        value,g,*_=fn(w);norm=float(np.linalg.norm(g))
        accepted=False;step=0.
        if norm>1e-10:
            direction=g/norm
            for step in (2.,1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625):
                candidate=np.clip(w-step*direction,-40.,40.)
                new=fn(candidate)[0]
                if new<value-1e-10:
                    w=candidate;value=new;accepted=True;break
        hist.append(dict(update=i+1,objective=float(value),gradient_norm=norm,step=step if accepted else 0.))
        if not accepted:break
    return w,hist

def optimise(env,method,*,updates=60,batch_size=128,seed=42):
    if method not in METHODS:raise ValueError("unsupported optimisation method")
    if type(updates) is not int or not 1<=updates<=150 or type(batch_size) is not int or not 8<=batch_size<=512 or type(seed) is not int or seed<0:
        raise ValueError("invalid training settings")
    if method=="sampled":
        p,a=train(env,updates=updates,batch_size=batch_size,seed=seed)
        a["training_method"]=method
        return p,a
    tree=Tree(env);w=Policy().weights;initial=distribution(env,Policy(w));phases={}
    if method.startswith("imitation"):
        teacher,_=oracle(env)
        w,h=descend(w,lambda x:tree.imitation(x,teacher),updates);phases["imitation_cross_entropy"]=h
    if method in ("exact","imitation_finetune"):
        w,h=descend(w,tree.objective,updates);phases["exact_global_ru"]=h
    p=Policy(w);metrics=distribution(env,p);v=tree.objective(w)[0]
    if not math.isclose(v,metrics["objective_bps"],abs_tol=1e-7):raise ArithmeticError("exact path evaluator disagreement")
    return p,dict(kind="native_operational_model_informed_v1",training_method=method,
                  feature_names=list(FEATURES),actions=list(ACTIONS),spec=asdict(env.spec),
                  weights=w.tolist(),updates=updates,batch_size=batch_size,seed=seed,
                  initial_metrics=initial,trained_metrics=metrics,training=phases,
                  benchmarks=benchmarks(env),
                  note="Exact model-based gradients or oracle imitation, not sampled-experience RL. Finite fitted operational proxy; no financial validation. Seed unused for deterministic methods.")

def compare(env,*,updates=60,batch_size=128,seeds=(42,44,46)):
    b=benchmarks(env);neutral=Environment(env.kernel,replace(env.spec,lam=0.),env.initial.size,env.initial.sources)
    rows=[]
    for method in METHODS:
        # Deterministic methods run once, rather than pseudo-replication.
        for seed in seeds if method=="sampled" else seeds[:1]:
            for label,e in (("rn",neutral),("rs",env)):
                p,a=optimise(e,method,updates=updates,batch_size=batch_size,seed=seed)
                m=distribution(env,p)
                rows.append(dict(method=method,policy=label,seed=seed if method=="sampled" else None,
                                 metrics=m,oracle_gap_bps=m["objective_bps"]-b["oracle"]["objective_bps"],artifact=a))
    return dict(spec=asdict(env.spec),benchmarks=b,rows=rows)

def cli():
    import argparse,json
    from pathlib import Path
    from ..hybrid import load,fit_excluding
    from ..budget import atomic_json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transitions",required=True);p.add_argument("--event-id",required=True);p.add_argument("--output",required=True)
    p.add_argument("--updates",type=int,default=60);p.add_argument("--batch-size",type=int,default=128)
    a=p.parse_args();path=Path(a.output)
    if path.exists():raise ValueError("refusing to overwrite prior benchmark")
    m,ds,contexts=load(a.transitions);_,size,sources=contexts[a.event_id]
    k=fit_excluding(ds,"event",a.event_id,12)
    results={name:compare(Environment(k,Spec(loss_model="severity_mixture",**params),size,sources),updates=a.updates,batch_size=a.batch_size) for name,params in PRESETS.items()}
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(path,dict(kind="demo_convergence_v1",event_id=a.event_id,transitions_sha256=m["transitions_sha256"],
                         scenarios=results,note="Three disclosed presets; illustrative separation selected after earlier sensitivity sweep, not independent validation. All methods evaluated on common proxy model."))
    print(json.dumps({name:len(r["rows"]) for name,r in results.items()}))
if __name__=="__main__":cli()
