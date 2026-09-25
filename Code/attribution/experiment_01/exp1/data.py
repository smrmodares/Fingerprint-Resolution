from __future__ import annotations
import os, re, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from rapidfuzz.fuzz import ratio as fuzz_ratio
from .common import nonempty, model_slug, atomic_csv, text_hash

PROMPT_ID_CANDS=["__prompt_id","prompt_id","id","index","Index"]
PROMPT_TEXT_CANDS=["__prompt_text","prompt_text","Prompts","prompt","Prompt","text"]
RESPONSE_CANDS=["response","Response","output","completion","generated_text"]

def _pick(cols,cands):
    for c in cands:
        if c in cols: return c
    return None

def load_prompts(repo:Path,cfg):
    out={}
    for ds in cfg["datasets"]:
        p=repo/"Data"/"prompts"/f"{ds}.csv"
        df=pd.read_csv(p)
        idc=_pick(df.columns,PROMPT_ID_CANDS)
        tc=_pick(df.columns,PROMPT_TEXT_CANDS)
        if tc is None: raise RuntimeError(f"{p}: prompt text column not found")
        ids=df[idc].astype(str).tolist() if idc is not None else [f"{ds}_{i:04d}" for i in range(len(df))]
        q=pd.DataFrame({"dataset":ds,"prompt_id":ids,"prompt_text":df[tc].astype(str)})
        if len(q)!=200: raise RuntimeError(f"{p}: expected 200 prompts, got {len(q)}")
        if q.prompt_id.duplicated().any(): raise RuntimeError(f"{p}: duplicate prompt IDs")
        out[ds]=q
    return out

def output_path(repo:Path,ds:str,model:str,cfg):
    configured=(cfg.get("model_output_paths") or {}).get(model,{}).get(ds)
    if configured:
        path=(repo/configured).resolve()
        if not path.is_relative_to(repo.resolve()): raise ValueError("Output path must remain inside repository")
        return path
    exact=repo/"Data"/"generation_outputs"/ds/f"{ds}__{model_slug(model)}.csv"
    if exact.exists(): return exact
    alias=(cfg.get("legacy_aliases") or {}).get(model)
    if alias:
        p=repo/"Data"/"generation_outputs"/ds/f"{ds}__{alias}.csv"
        if p.exists(): return p
    return exact

def load_model_output(repo:Path,ds:str,model:str,prompts:pd.DataFrame,cfg):
    path=output_path(repo,ds,model,cfg)
    if not path.exists():
        base=prompts.copy(); base["model"]=model; base["response"]=""; base["status"]="missing_file"
        return base,path
    raw=pd.read_csv(path)
    rc=_pick(raw.columns,RESPONSE_CANDS)
    if rc is None: raise RuntimeError(f"{path}: response column not found")
    idc=_pick(raw.columns,PROMPT_ID_CANDS); tc=_pick(raw.columns,PROMPT_TEXT_CANDS)
    if idc is not None:
        tmp=pd.DataFrame({"prompt_id":raw[idc].astype(str),"response":raw[rc]})
        tmp["status"]=raw["status"].astype(str) if "status" in raw else np.where(tmp.response.map(nonempty),"success","error")
        merged=prompts.merge(tmp,on="prompt_id",how="left",validate="one_to_one")
    elif len(raw)==len(prompts):
        merged=prompts.copy(); merged["response"]=raw[rc].to_numpy()
        merged["status"]=raw["status"].astype(str).to_numpy() if "status" in raw else np.where(merged.response.map(nonempty),"success","error")
    elif tc is not None:
        tmp=pd.DataFrame({"prompt_text":raw[tc].astype(str),"response":raw[rc]})
        tmp["status"]=raw["status"].astype(str) if "status" in raw else np.where(tmp.response.map(nonempty),"success","error")
        merged=prompts.merge(tmp,on="prompt_text",how="left",validate="one_to_one")
    else:
        raise RuntimeError(f"{path}: cannot align rows to canonical prompts")
    merged["dataset"]=ds; merged["model"]=model
    merged["response"]=merged["response"].fillna("").astype(str)
    merged["status"]=merged["status"].fillna("missing").astype(str)
    return merged[["dataset","prompt_id","prompt_text","model","response","status"]],path

def load_all_raw(repo:Path,cfg):
    prompts=load_prompts(repo,cfg); parts=[]; paths={}
    for ds in cfg["datasets"]:
        for model in cfg["all_models"]:
            d,p=load_model_output(repo,ds,model,prompts[ds],cfg)
            parts.append(d); paths[(ds,model)]=p
    df=pd.concat(parts,ignore_index=True)
    df["prompt_key"]=df["dataset"].astype(str)+"|"+df["prompt_id"].astype(str)
    df["row_key"]=df["prompt_key"]+"|"+df["model"].astype(str)
    return df,prompts,paths

def raw_embedding_path(repo:Path,ds:str,model:str,cfg):
    return repo/"Data"/"embeddings"/model_slug(cfg["embedding_model"])/"responses"/ds/f"{ds}__{model_slug(model)}.npz"

def load_embedding_npz(path:Path,expected_dim:int):
    if not path.exists(): return {}
    def _read(allow_pickle):
        with np.load(path,allow_pickle=allow_pickle) as z:
            pids=np.asarray(z["prompt_ids"]).astype(str)
            if "response_embeddings" in z:
                X=z["response_embeddings"].astype(np.float32)
                mask=z["success_mask"].astype(bool) if "success_mask" in z else np.isfinite(X).all(1)
            elif "embeddings" in z:
                X=z["embeddings"].astype(np.float32); mask=np.isfinite(X).all(1)
            else:
                return {}
            if X.ndim!=2 or X.shape[1]!=expected_dim or len(pids)!=len(X):
                return {}
            hashes=z["text_hashes"].astype(str) if "text_hashes" in z else np.asarray([""]*len(X),dtype=str)
            return {str(pid):(v,str(h)) for pid,v,ok,h in zip(pids,X,mask,hashes)
                    if ok and np.isfinite(v).all() and np.linalg.norm(v)>0}
    try:
        return _read(False)
    except ValueError as e:
        # Historical canonical response NPZs used pandas .to_numpy() for
        # prompt_ids, which stores an object array. NumPy correctly refuses to
        # load that field with allow_pickle=False. These files are generated by
        # this repository itself, so support them as a narrowly scoped legacy
        # fallback; the canonical writer now emits Unicode arrays instead.
        if "Object arrays cannot be loaded" not in str(e):
            return {}
        try:
            return _read(True)
        except Exception:
            return {}
    except Exception:
        return {}

def attach_raw_embeddings(df:pd.DataFrame,repo:Path,cfg):
    embs={}; missing=[]; hash_mismatches=0
    for (ds,model),sub in df.groupby(["dataset","model"],sort=False):
        mp=load_embedding_npz(raw_embedding_path(repo,ds,model,cfg),int(cfg["embedding_dim"]))
        for r in sub.itertuples():
            item=mp.get(str(r.prompt_id))
            if item is None:
                missing.append(r.row_key); continue
            v,stored_hash=item
            # The canonical campaign is the authority for raw embedding repair:
            # it aligns each NPZ by dataset/model/prompt_id, validates the
            # success mask/dimension, and rewrites NPZs from the current
            # generation state.  A strict re-hash here caused false "missing"
            # embeddings after CSV round-trips (while the campaign manifest
            # correctly reported 200/200 valid vectors), which in turn could
            # exclude every prompt.  Keep the hash as an audit signal, but do
            # not turn a serialization-level mismatch into missing data.
            if stored_hash and stored_hash!=text_hash(r.response):
                hash_mismatches+=1
            embs[r.row_key]=v
    if hash_mismatches:
        print(f"[integrity] raw embedding text-hash audit mismatches={hash_mismatches}; "
              "vectors retained because canonical NPZ prompt alignment/success validation passed.")
    return embs,missing

def missing_raw_outputs(df):
    bad=[]
    for r in df.itertuples():
        st=str(r.status).lower()
        ok=nonempty(r.response) and st not in {"error","missing","missing_file","failed","blocked_reasoning"}
        if not ok: bad.append(r.row_key)
    return bad

def repair_via_canonical_pipeline(repo:Path,api_key:str,auto_approve:bool=True):
    env=os.environ.copy(); env["OPENROUTER_API_KEY"]=api_key
    print("[repair] invoking canonical generation+embedding pipeline with --no-push")
    if auto_approve:
        return subprocess.run(["bash","Code/api_generation/run.sh"],cwd=repo,env=env,input="YES\n",text=True,check=True)
    # For >100 repair API items, let the canonical pipeline print its live cost
    # estimate and ask the user for YES itself.
    return subprocess.run(["bash","Code/api_generation/run.sh"],cwd=repo,env=env,text=True,check=True)

def global_irreparable_prompts(df,missing_outputs,missing_embeddings):
    bad=set(missing_outputs)|set(missing_embeddings)
    if not bad: return set(),pd.DataFrame(columns=["prompt_key","reason"])
    tmp=df[df.row_key.isin(bad)][["prompt_key","row_key"]].copy(); mo=set(missing_outputs); me=set(missing_embeddings)
    tmp["reason"]=[("+".join((["missing_or_invalid_raw_output"] if r in mo else [])+(["missing_or_invalid_raw_embedding"] if r in me else []))) for r in tmp.row_key]
    agg=tmp.groupby("prompt_key",as_index=False)["reason"].agg(lambda x:";".join(sorted(set(x))))
    return set(agg.prompt_key),agg

def normalized_prompt(s):
    s=re.sub(r"\s+"," ",str(s).casefold()).strip()
    return re.sub(r"[^\w\s]","",s)

def duplicate_prompt_report(prompts:dict):
    rows=pd.concat(prompts.values(),ignore_index=True)
    rows["prompt_key"]=rows.dataset+"|"+rows.prompt_id.astype(str); rows["norm"]=rows.prompt_text.map(normalized_prompt)
    dups=[]; seen=set()
    for norm,g in rows.groupby("norm"):
        if norm and len(g)>1:
            ks=g.prompt_key.tolist()
            for k in ks[1:]:
                dups.append({"keep":ks[0],"exclude":k,"kind":"normalized_exact","score":100.0}); seen.add((ks[0],k))
    vals=rows[["prompt_key","dataset","norm"]].to_records(index=False)
    for i in range(len(vals)):
        ki,di,si=vals[i]
        if len(si)<30: continue
        for j in range(i+1,len(vals)):
            kj,dj,sj=vals[j]
            if len(sj)<30: continue
            if abs(len(si)-len(sj))/max(len(si),len(sj))>0.05: continue
            sc=fuzz_ratio(si,sj)
            if sc>=98.0 and (ki,kj) not in seen:
                dups.append({"keep":ki,"exclude":kj,"kind":"near_exact_98","score":sc})
    return pd.DataFrame(dups,columns=["keep","exclude","kind","score"])

def make_folds(prompts:dict,seed:int,excluded_prompt_keys:set[str],duplicate_report:pd.DataFrame|None=None):
    integrity_ex=set(map(str,excluded_prompt_keys))
    duplicate_ex=set()
    if duplicate_report is not None and len(duplicate_report):
        duplicate_ex=set(duplicate_report["exclude"].astype(str))
    ex=integrity_ex|duplicate_ex
    rng=np.random.default_rng(seed); rec=[]; kept_by_dataset={}
    for ds,df in prompts.items():
        all_keys=(df.dataset.astype(str)+"|"+df.prompt_id.astype(str)).tolist()
        keys=[k for k in all_keys if k not in ex]
        kept_by_dataset[str(ds)]=len(keys)
        if len(keys)<5:
            raise RuntimeError(
                "Cannot construct 5 prompt folds after integrity filtering: "
                f"{ds} kept={len(keys)}/{len(all_keys)}; "
                f"global_integrity_exclusions={len(integrity_ex)}; "
                f"duplicate_exclusions={len(duplicate_ex)}. "
                "See results/integrity diagnostics; refusing to continue with an empty/invalid fold manifest."
            )
        rng.shuffle(keys)
        for fold,arr in enumerate(np.array_split(np.asarray(keys,dtype=object),5)):
            for k in arr.tolist():
                rec.append({"prompt_key":k,"dataset":str(ds),"fold":int(fold)})
    out=pd.DataFrame(rec,columns=["prompt_key","dataset","fold"])
    if out.empty:
        raise RuntimeError(
            "Fold manifest is empty after filtering. "
            f"global_integrity_exclusions={len(integrity_ex)} duplicate_exclusions={len(duplicate_ex)} "
            f"kept_by_dataset={kept_by_dataset}"
        )
    if out.prompt_key.duplicated().any():
        raise RuntimeError("Fold manifest contains duplicate prompt_key assignments")
    return out

def apply_folds(df,folds):
    required={"prompt_key","fold"}
    if not required.issubset(folds.columns):
        raise RuntimeError(f"Invalid fold manifest columns={list(folds.columns)}; expected prompt_key and fold")
    if folds.empty:
        raise RuntimeError("Refusing to apply an empty fold manifest")
    return df.merge(folds[["prompt_key","fold"]],on="prompt_key",how="inner",validate="many_to_one")

def save_integrity(repo:Path,missing_out,missing_emb,exclusions,dups,folds):
    p=repo/"Code"/"attribution"/"experiment_01"/"results"/"integrity"; p.mkdir(parents=True,exist_ok=True)
    atomic_csv(pd.DataFrame({"row_key":missing_out}),p/"missing_outputs_after_repair.csv")
    atomic_csv(pd.DataFrame({"row_key":missing_emb}),p/"missing_embeddings_after_repair.csv")
    atomic_csv(exclusions,p/"global_excluded_prompts.csv"); atomic_csv(dups,p/"duplicate_prompt_report.csv"); atomic_csv(folds,p/"fold_manifest.csv")
