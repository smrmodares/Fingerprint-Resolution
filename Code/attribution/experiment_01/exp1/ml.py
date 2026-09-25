from __future__ import annotations
import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from .features import FeatureSpace

def inner_prompt_split(train_df,seed,outer_fold,val_fraction=0.2):
    rng=np.random.default_rng(int(seed)+1009*int(outer_fold)+17)
    val=set()
    u=train_df[["prompt_key","dataset"]].drop_duplicates()
    for ds,g in u.groupby("dataset",sort=True):
        keys=g.prompt_key.to_numpy(dtype=object).copy(); rng.shuffle(keys)
        n=max(1,int(round(len(keys)*val_fraction)))
        val.update(keys[:n].tolist())
    mask=train_df.prompt_key.isin(val).to_numpy()
    if mask.all() or (~mask).all(): raise RuntimeError("invalid inner prompt split")
    return ~mask,mask

def _new_lr(C,seed):
    return LogisticRegression(C=float(C),penalty="l2",solver="saga",max_iter=2500,tol=1e-4,
                              random_state=int(seed),n_jobs=-1)

def _new_mlp(hidden,cfg,seed):
    m=cfg["mlp"]
    return MLPClassifier(hidden_layer_sizes=tuple(hidden),activation=str(m.get("activation","relu")),solver="adam",
        alpha=float(m["weight_decay"]),batch_size=int(m["batch_size"]),
        learning_rate_init=float(m["lr"]),max_iter=1,warm_start=False,
        shuffle=True,random_state=int(seed),tol=0.0,n_iter_no_change=999999)

def select_lr_C(train_df,feature_name,cfg,pos_cache,outer_fold):
    trmask,vmask=inner_prompt_split(train_df,cfg["seed"],outer_fold)
    a=train_df.iloc[np.flatnonzero(trmask)].reset_index(drop=True)
    b=train_df.iloc[np.flatnonzero(vmask)].reset_index(drop=True)
    fs=FeatureSpace(feature_name,cfg,pos_cache); Xa=fs.fit_transform(a); Xb=fs.transform(b)
    ya=a.label.astype(str).to_numpy(); yb=b.label.astype(str).to_numpy()
    best=None
    for C in cfg["lr_C_grid"]:
        clf=_new_lr(C,int(cfg["seed"])+outer_fold)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); clf.fit(Xa,ya)
        pred=clf.predict(Xb); score=f1_score(yb,pred,average="macro")
        cand=(score,-abs(np.log10(float(C))),float(C))
        if best is None or cand>best[0]: best=(cand,float(C))
    return best[1]

def select_mlp_epochs(train_df,feature_name,classifier_name,cfg,pos_cache,outer_fold):
    hidden=cfg["mlp"]["hidden1"] if classifier_name=="mlp1" else cfg["mlp"]["hidden2"]
    trmask,vmask=inner_prompt_split(train_df,cfg["seed"],outer_fold)
    a=train_df.iloc[np.flatnonzero(trmask)].reset_index(drop=True)
    b=train_df.iloc[np.flatnonzero(vmask)].reset_index(drop=True)
    fs=FeatureSpace(feature_name,cfg,pos_cache); Xa=fs.fit_transform(a); Xb=fs.transform(b)
    ya=a.label.astype(str).to_numpy(); yb=b.label.astype(str).to_numpy(); classes=np.unique(train_df.label.astype(str))
    clf=_new_mlp(hidden,cfg,int(cfg["seed"])+outer_fold)
    best_epoch=1; best=-np.inf; bad=0
    for epoch in range(1,int(cfg["mlp"]["max_epochs"])+1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.partial_fit(Xa,ya,classes=classes if epoch==1 else None)
        score=f1_score(yb,clf.predict(Xb),average="macro")
        if score>best+1e-5:
            best=score; best_epoch=epoch; bad=0
        else:
            bad+=1
        if bad>=int(cfg["mlp"]["patience"]): break
    return best_epoch

def fit_predict_fold(train_df,test_df,feature_name,classifier_name,cfg,pos_cache,outer_fold):
    if classifier_name=="lr":
        C=select_lr_C(train_df,feature_name,cfg,pos_cache,outer_fold)
        tune={"C":C}
    else:
        epochs=select_mlp_epochs(train_df,feature_name,classifier_name,cfg,pos_cache,outer_fold)
        tune={"epochs":epochs}
    fs=FeatureSpace(feature_name,cfg,pos_cache)
    Xtr=fs.fit_transform(train_df); Xte=fs.transform(test_df)
    ytr=train_df.label.astype(str).to_numpy()
    if classifier_name=="lr":
        clf=_new_lr(tune["C"],int(cfg["seed"])+outer_fold+5000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); clf.fit(Xtr,ytr)
    else:
        hidden=cfg["mlp"]["hidden1"] if classifier_name=="mlp1" else cfg["mlp"]["hidden2"]
        clf=_new_mlp(hidden,cfg,int(cfg["seed"])+outer_fold+5000)
        classes=np.unique(ytr)
        for epoch in range(1,int(tune["epochs"])+1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.partial_fit(Xtr,ytr,classes=classes if epoch==1 else None)
    pred=clf.predict(Xte).astype(str); probs=clf.predict_proba(Xte); classes=clf.classes_.astype(str)
    return pred,probs,classes,tune

def evaluate_oof(df,feature_name,classifier_name,cfg,pos_cache,task_id,view):
    needed={"dataset","prompt_id","prompt_key","row_key","model","fold","label","text","_embedding"}
    miss=needed-set(df.columns)
    if miss: raise RuntimeError(f"{task_id}/{view}: missing columns {sorted(miss)}")
    rec=[]; tuning=[]
    t0=time.time()
    for fold in range(int(cfg["outer_folds"])):
        train=df[df.fold!=fold].reset_index(drop=True); test=df[df.fold==fold].reset_index(drop=True)
        if train.empty or test.empty: continue
        print(f"[ML] task={task_id} view={view} feature={feature_name} clf={classifier_name} fold={fold+1}/{cfg['outer_folds']} train={len(train)} test={len(test)}",flush=True)
        pred,prob,classes,tune=fit_predict_fold(train,test,feature_name,classifier_name,cfg,pos_cache,fold)
        tuning.append({"fold":fold,**tune})
        for i,r in enumerate(test.itertuples()):
            row={"dataset":r.dataset,"prompt_id":r.prompt_id,"prompt_key":r.prompt_key,"row_key":r.row_key,
                 "model":r.model,"label":str(r.label),"pred":str(pred[i]),"fold":fold,
                 "task":task_id,"view":view,"feature":feature_name,"classifier":classifier_name}
            for j,c in enumerate(classes): row["prob__"+c]=float(prob[i,j])
            rec.append(row)
    out=pd.DataFrame(rec)
    out.attrs["tuning"]=tuning; out.attrs["elapsed_seconds"]=time.time()-t0
    return out,tuning
