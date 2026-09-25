from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

def _prompt_blocks(pred):
    return list(pred.groupby("prompt_key",sort=False).groups.values())

def metrics(pred):
    y=pred.label.astype(str); p=pred.pred.astype(str)
    return {"accuracy":float(accuracy_score(y,p)),"macro_f1":float(f1_score(y,p,average="macro")),"n_rows":len(pred),"n_prompts":pred.prompt_key.nunique()}

def bootstrap_ci(pred,B=2000,seed=0):
    rng=np.random.default_rng(seed); blocks=_prompt_blocks(pred); vals=np.empty((B,2),dtype=float)
    for b in range(B):
        chosen=rng.integers(0,len(blocks),len(blocks)); idx=np.concatenate([np.asarray(blocks[i],dtype=int) for i in chosen])
        s=pred.loc[idx]; vals[b,0]=accuracy_score(s.label.astype(str),s.pred.astype(str)); vals[b,1]=f1_score(s.label.astype(str),s.pred.astype(str),average="macro")
    return {"accuracy_lo":float(np.quantile(vals[:,0],.025)),"accuracy_hi":float(np.quantile(vals[:,0],.975)),
            "macro_f1_lo":float(np.quantile(vals[:,1],.025)),"macro_f1_hi":float(np.quantile(vals[:,1],.975))}

def prompt_block_permutation_p(pred,reps=5000,seed=0):
    # OOF predictions are fixed; within each unseen prompt block, permute the
    # candidate identity labels. This respects the matched prompt structure.
    rng=np.random.default_rng(seed); obs=accuracy_score(pred.label.astype(str),pred.pred.astype(str))
    blocks=[pred.loc[idx] for idx in _prompt_blocks(pred)]; ge=0
    for _ in range(reps):
        correct=0; total=0
        for g in blocks:
            true=g.label.astype(str).to_numpy().copy(); rng.shuffle(true)
            pr=g.pred.astype(str).to_numpy(); correct+=int(np.sum(true==pr)); total+=len(g)
        if correct/max(1,total)>=obs-1e-15: ge+=1
    return (ge+1)/(reps+1)

def summarize_cell(pred,cfg,do_perm=False,seed_offset=0):
    m=metrics(pred); m.update(bootstrap_ci(pred,int(cfg["bootstrap_reps"]),int(cfg["seed"])+seed_offset))
    m["p_vs_exchangeable_chance"]=prompt_block_permutation_p(pred,int(cfg["randomization_reps"]),int(cfg["seed"])+991+seed_offset) if do_perm else np.nan
    return m

def paired_accuracy_delta(a,b,reps=5000,seed=0):
    # a and b are two OOF prediction sets for the same task. Compare only
    # matched row keys and aggregate the difference within prompt blocks.
    aa=a[["row_key","prompt_key","label","pred"]].rename(columns={"label":"label_a","pred":"pred_a"})
    bb=b[["row_key","label","pred"]].rename(columns={"label":"label_b","pred":"pred_b"})
    m=aa.merge(bb,on="row_key",how="inner",validate="one_to_one")
    if len(m)==0: return {"delta_accuracy":np.nan,"ci_lo":np.nan,"ci_hi":np.nan,"p":np.nan,"n_prompts":0}
    if not (m.label_a.astype(str)==m.label_b.astype(str)).all(): raise RuntimeError("paired delta label mismatch")
    m["da"]=(m.pred_a.astype(str)==m.label_a.astype(str)).astype(float)-(m.pred_b.astype(str)==m.label_b.astype(str)).astype(float)
    d=m.groupby("prompt_key").da.mean().to_numpy(); obs=float(d.mean()); rng=np.random.default_rng(seed)
    boot=np.empty(reps)
    for i in range(reps): boot[i]=rng.choice(d,size=len(d),replace=True).mean()
    # paired sign-flip randomization tests equality of prompt-level performance.
    null=np.empty(reps)
    for i in range(reps): null[i]=(d*rng.choice([-1.0,1.0],size=len(d))).mean()
    p=(1+np.sum(np.abs(null)>=abs(obs)-1e-15))/(reps+1)
    return {"delta_accuracy":obs,"ci_lo":float(np.quantile(boot,.025)),"ci_hi":float(np.quantile(boot,.975)),"p":float(p),"n_prompts":len(d)}

def bh_fdr(pvals):
    p=np.asarray(pvals,dtype=float); out=np.full_like(p,np.nan)
    ok=np.isfinite(p); idx=np.flatnonzero(ok)
    if not len(idx): return out
    order=idx[np.argsort(p[idx])]; m=len(order); q=np.empty(m,float); prev=1.0
    for rank in range(m,0,-1):
        i=order[rank-1]; val=min(prev,p[i]*m/rank); q[rank-1]=val; prev=val
    for j,i in enumerate(order): out[i]=q[j]
    return out
