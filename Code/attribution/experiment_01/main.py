from __future__ import annotations
import argparse, asyncio, json, os, shutil, time, zipfile
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

from exp1.common import load_json, atomic_csv, atomic_json, get_openrouter_key, git_commit_push, model_slug, text_hash, stable_seed
from exp1.data import (load_all_raw, attach_raw_embeddings, missing_raw_outputs, repair_via_canonical_pipeline,
    global_irreparable_prompts, duplicate_prompt_report, make_folds, apply_folds, save_integrity)
from exp1.transforms import transform_dataframe, controlled_paraphrase_view
from exp1.features import PosCache, attach_embedding_vectors, centered_embeddings
from exp1.ml import evaluate_oof
from exp1.stats import summarize_cell, paired_accuracy_delta, bh_fdr
from exp1.api import (init_cache, generate_paraphrases, load_paraphrase_df, embed_texts, vector_for_text,
    estimate_plan, priced_plan, set_semantic_status, export_paraphrase_audit, para_get,
    prepare_paraphraser_cache)

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--repo-root",required=True)
    p.add_argument("--yes-api",action="store_true",help="Skip the large Phase-3 API confirmation prompt.")
    p.add_argument("--resume-phase3",action="store_true",
                   help="Safely skip completed Phase 1/2 analyses and resume directly from the saved Phase-2 checkpoint.")
    p.add_argument("--no-push",action="store_true")
    p.add_argument("--stop-after-phase",type=int,choices=[1,2,3],default=3)
    return p.parse_args()

def safe_name(s):
    return model_slug(str(s))[:180]

def reps(cfg):
    return list(cfg["representatives"].values())

def add_raw_view(df,emb):
    x=df.copy(); x["view"]="T0"; x["text"]=x["response"].astype(str); x["label"]=x["model"].astype(str)
    return attach_embedding_vectors(x,emb)

def matched_prompt_keys(df,models,require_embedding=True):
    sub=df[df.model.isin(models)].copy()
    if "eligible" in sub: sub=sub[sub.eligible]
    if require_embedding and "_embedding" in sub: sub=sub[sub["_embedding"].map(lambda x:x is not None)]
    c=sub.groupby("prompt_key").model.nunique()
    return set(c[c==len(models)].index)

def oof_path(results,stage,task,view,feature,clf):
    d=results/"oof"/stage/safe_name(task); d.mkdir(parents=True,exist_ok=True)
    return d/f"{safe_name(view)}__{safe_name(feature)}__{safe_name(clf)}.csv.gz"

def run_cell(df,cfg,pos_cache,results,stage,task,view,feature,clf,do_perm=False):
    path=oof_path(results,stage,task,view,feature,clf)
    stat_path=Path(str(path)+".summary.json")
    expected_rows=set(df.row_key.astype(str)) if "row_key" in df.columns else set()

    pred=None
    if path.exists():
        try:
            cached_pred=pd.read_csv(path,compression="gzip")
            required={"row_key","prompt_key","label","pred"}
            cache_ok=required.issubset(cached_pred.columns)
            cache_ok=cache_ok and set(cached_pred.row_key.astype(str))==expected_rows
            if cache_ok:
                pred=cached_pred
                tuning=[]
                if stat_path.exists():
                    cached=load_json(stat_path)
                    print(f"[resume-fast] {path.relative_to(results.parent)}")
                    return pred,cached
                print(f"[resume] {path.relative_to(results.parent)} (OOF cached; computing statistics once)")
            else:
                print(f"[resume-invalid] ignoring stale/incomplete OOF cache: {path.relative_to(results.parent)}")
                path.unlink(missing_ok=True); stat_path.unlink(missing_ok=True)
        except Exception as e:
            print(f"[resume-invalid] cannot read {path.relative_to(results.parent)}: {e}; recomputing")
            path.unlink(missing_ok=True); stat_path.unlink(missing_ok=True)

    if pred is None:
        work=centered_embeddings(df) if feature=="centered_embedding" else df
        if work["_embedding"].isna().any() and feature in {"embedding","centered_embedding","combined"}:
            raise RuntimeError(f"{task}/{view}/{feature}: missing embedding after eligibility filtering")
        pred,tuning=evaluate_oof(work,feature,clf,cfg,pos_cache,task,view)
        if pred.empty or not {"row_key","prompt_key","label","pred"}.issubset(pred.columns):
            raise RuntimeError(
                f"{task}/{view}/{feature}/{clf}: OOF evaluation produced no valid predictions; "
                f"rows={len(df)} prompts={df.prompt_key.nunique()}. Refusing to cache an invalid result."
            )
        atomic_csv(pred,path,compression="gzip")
        atomic_json(path.with_suffix(".tuning.json"),tuning)

    stat=summarize_cell(pred,cfg,do_perm=do_perm,seed_offset=stable_seed(stage,task,view,feature,clf))
    out={"stage":stage,"task":task,"view":view,"feature":feature,"classifier":clf,**stat}
    atomic_json(stat_path,out)
    return pred,out

def run_matrix(df,cfg,pos_cache,results,stage,task,view,features,classifiers,perm_primary=False):
    rows=[]; total=len(features)*len(classifiers); done=0; t0=time.time()
    for clf in classifiers:
        for feature in features:
            done+=1
            if done>1:
                rate=(time.time()-t0)/(done-1); eta=rate*(total-done+1)/60
                print(f"[matrix] {done}/{total}; rough remaining {eta:.1f} min")
            do_perm=perm_primary and clf=="lr" and feature=="combined"
            _,s=run_cell(df,cfg,pos_cache,results,stage,task,view,feature,clf,do_perm)
            rows.append(s)
    return rows

def within_tasks(raw,cfg,emb,folds,excluded,results,pos_cache,stage):
    base=raw[~raw.prompt_key.isin(excluded)].copy()
    df=base if "fold" in base.columns else apply_folds(base,folds)
    df=add_raw_view(df,emb); rows=[]
    for fam in ["Llama","Qwen","Mistral","Gemma","DeepSeek"]:
        ms=[m for m in cfg["all_models"] if cfg["families"][m]==fam]
        for a,b in combinations(ms,2):
            task=f"within__{fam}__{a}__VS__{b}"
            sub=df[df.model.isin([a,b])].copy()
            good=matched_prompt_keys(sub,[a,b],True); sub=sub[sub.prompt_key.isin(good)]
            sub["label"]=sub.model.astype(str)
            print(f"\n[within] {fam}: {a} vs {b}; prompts={len(good)} rows={len(sub)}")
            rows.extend(run_matrix(sub,cfg,pos_cache,results,stage,task,"T0",
                ["behavioral","stylometric","tfidf","embedding","combined"],cfg["classifiers"],perm_primary=True))
    return rows

def save_view_data(view_df,derived_dir,view):
    p=derived_dir/"texts"; p.mkdir(parents=True,exist_ok=True)
    cols=["dataset","prompt_id","prompt_key","row_key","model","fold","view","text"]
    atomic_csv(view_df[cols],p/f"{view}.csv.gz",compression="gzip")

def embedding_map_for_view(view_df,cfg,cache_path):
    con=init_cache(cache_path); mp={}; missing=[]
    for r in view_df.itertuples():
        v=vector_for_text(con,r.text,cfg)
        if v is None: missing.append(r.row_key)
        else: mp[r.row_key]=v
    con.close(); return mp,missing

def export_embeddings(view_df,view,cfg,cache_path,derived_dir):
    mp,missing=embedding_map_for_view(view_df,cfg,cache_path)
    base=derived_dir/"embeddings"/view; base.mkdir(parents=True,exist_ok=True)
    for ds,g in view_df.groupby("dataset",sort=True):
        keys=g.row_key.astype(str).to_numpy(); vecs=[]; mask=[]
        for k in keys:
            v=mp.get(k); mask.append(v is not None)
            vecs.append(v if v is not None else np.full(int(cfg["embedding_dim"]),np.nan,dtype=np.float32))
        np.savez_compressed(base/f"{ds}.npz",row_keys=keys,embeddings=np.vstack(vecs).astype(np.float32),success_mask=np.asarray(mask,bool))
    return mp,missing

def cosine(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den>0 else -1.0

def semantic_qc_loop(headline_raw,cfg,key,cache_path,raw_emb):
    maxround=int(cfg["paraphrase_max_attempts"])
    for roundno in range(maxround):
        para=load_paraphrase_df(headline_raw,cache_path)
        if para.empty: break
        # Embed the current candidates first; every successful batch is committed immediately.
        asyncio.run(embed_texts(para.text.astype(str).tolist(),cfg,key,cache_path))
        con=init_cache(cache_path); retry=set(); checked=0
        try:
            for r in para.itertuples():
                rv=raw_emb.get(r.row_key); pv=vector_for_text(con,r.text,cfg)
                if rv is None or pv is None: retry.add((r.row_key,r.view)); continue
                sim=cosine(rv,pv); checked+=1
                rh=text_hash(headline_raw.loc[headline_raw.row_key==r.row_key,"response"].iloc[0])
                if sim>=float(cfg["paraphrase_qc"]["min_semantic_cosine"]):
                    set_semantic_status(cache_path,r.row_key,r.view,rh,"accepted_semantic",{"semantic_cosine":sim})
                else:
                    set_semantic_status(cache_path,r.row_key,r.view,rh,"needs_retry_semantic",{"semantic_cosine":sim})
                    retry.add((r.row_key,r.view))
        finally: con.close()
        print(f"[paraphrase semantic QC] round={roundno+1} checked={checked} retry={len(retry)}")
        if not retry: return
        asyncio.run(generate_paraphrases(headline_raw,cfg,key,cache_path,force_keys=retry))
    print("[paraphrase semantic QC] exhausted retry budget; remaining failures will be excluded from paraphrase comparisons.")

def paraphrase_views(headline_raw,cfg,cache_path):
    para=load_paraphrase_df(headline_raw,cache_path)
    accepted=para[para.status=="accepted_semantic"].copy()
    views={}
    for v in ["P1","P2"]:
        g=accepted[accepted.view==v].copy(); g["label"]=g.model.astype(str); views[v]=g
        star=g.copy(); star["view"]=v+"_star"; star["text"]=[controlled_paraphrase_view(t,int(cfg["edge_crop_words_each_side"])) for t in g.text]
        star=star[star.text.notna() & star.text.astype(str).str.len().gt(0)].copy(); views[v+"_star"]=star
    return views

def common_main_prompts(viewdfs,representatives):
    sets=[]
    for v in ["T0","T1","T2","T3","P1","P2"]:
        d=viewdfs[v]; sets.append(matched_prompt_keys(d,representatives,require_embedding=True))
    return set.intersection(*sets) if sets else set()

def write_paraphrase_qc_summary(audit,headline_raw,results):
    if audit is None or audit.empty:
        atomic_csv(pd.DataFrame(),results/"paraphrase_qc_by_model.csv"); return
    meta=headline_raw[["row_key","dataset","model"]].drop_duplicates()
    x=audit.merge(meta,on="row_key",how="left",validate="many_to_one")
    def field(s,key):
        try:
            d=json.loads(s) if isinstance(s,str) and s else {}
            return d.get(key,np.nan)
        except Exception:
            return np.nan
    for k in ["semantic_cosine","length_ratio","sequence_similarity","numbers_preserved"]:
        x[k]=x["qc_json"].map(lambda s,k=k:field(s,k))
    x["accepted"]=x.status.eq("accepted_semantic")
    rows=[]
    for (kind,model),g in x.groupby(["kind","model"],dropna=False):
        a=g[g.accepted]
        rows.append({
            "kind":kind,"model":model,"rows":len(g),"accepted":int(g.accepted.sum()),
            "accept_rate":float(g.accepted.mean()) if len(g) else np.nan,
            "mean_attempts":float(g.attempt.mean()) if len(g) else np.nan,
            "mean_semantic_cosine":float(pd.to_numeric(a.semantic_cosine,errors="coerce").mean()) if len(a) else np.nan,
            "mean_length_ratio":float(pd.to_numeric(a.length_ratio,errors="coerce").mean()) if len(a) else np.nan
        })
    atomic_csv(pd.DataFrame(rows),results/"paraphrase_qc_by_model.csv")

def write_view_eligibility(tv,results):
    if tv is None or tv.empty: return
    rows=[]
    for (view,model,dataset),g in tv.groupby(["view","model","dataset"],sort=True):
        rows.append({"view":view,"model":model,"dataset":dataset,"rows":len(g),
                     "eligible_rows":int(g.eligible.sum()),"eligible_rate":float(g.eligible.mean())})
    atomic_csv(pd.DataFrame(rows),results/"local_view_eligibility.csv")

def make_tables(summary_df,results):
    tabdir=results/"tables"; tabdir.mkdir(parents=True,exist_ok=True)
    h=summary_df[(summary_df.stage=="final") & (summary_df.task=="headline_8way") & (summary_df.view.isin(["T0","T1","T2","T3","P1","P2"]))]
    for clf,g in h.groupby("classifier"):
        piv=g.pivot(index="view",columns="feature",values="accuracy").reindex(["T0","T1","T2","T3","P1","P2"])
        piv.to_csv(tabdir/f"headline_accuracy_{clf}.csv")
        (piv*100).round(2).to_markdown(tabdir/f"headline_accuracy_{clf}.md")
        mf=g.pivot(index="view",columns="feature",values="macro_f1").reindex(["T0","T1","T2","T3","P1","P2"])
        mf.to_csv(tabdir/f"headline_macro_f1_{clf}.csv")
        ci=g.copy()
        ci["accuracy_ci"]=ci.apply(lambda r:f"{100*r.accuracy:.2f} [{100*r.accuracy_lo:.2f}, {100*r.accuracy_hi:.2f}]",axis=1)
        ci.pivot(index="view",columns="feature",values="accuracy_ci").reindex(["T0","T1","T2","T3","P1","P2"]).to_csv(tabdir/f"headline_accuracy_ci_{clf}.csv")
    w=summary_df[(summary_df.stage=="final") & summary_df.task.str.startswith("within__")]
    if len(w):
        for clf,g in w.groupby("classifier"):
            g.pivot_table(index="task",columns="feature",values="accuracy").to_csv(tabdir/f"within_family_raw_accuracy_{clf}.csv")

def paired_tests(results,cfg):
    rows=[]
    comparisons=[("T1","T0"),("T2","T1"),("T3","T2"),("P1","T0"),("P2","T0")]
    for clf in cfg["classifiers"]:
        for feature in cfg["feature_sets"]:
            for a,b in comparisons:
                pa=oof_path(results,"final","headline_8way",a,feature,clf); pb=oof_path(results,"final","headline_8way",b,feature,clf)
                if not pa.exists() or not pb.exists(): continue
                A=pd.read_csv(pa,compression="gzip"); B=pd.read_csv(pb,compression="gzip")
                s=paired_accuracy_delta(A,B,int(cfg["randomization_reps"]),int(cfg["seed"])+stable_seed(clf,feature,a,b))
                rows.append({"classifier":clf,"feature":feature,"A":a,"B":b,**s})
    out=pd.DataFrame(rows)
    if len(out): out["q_fdr_bh"]=bh_fdr(out.p.to_numpy())
    atomic_csv(out,results/"paired_transformation_tests.csv")
    return out

def select_paraphrase_preflight(headline,cfg):
    n=int(cfg.get("paraphrase_preflight_samples",5))
    x=headline.copy()
    x["_preflight_score"]=[
        stable_seed("gpt4o-mini-preflight",r.dataset,r.prompt_id,r.model)
        for r in x.itertuples()
    ]
    x=x.sort_values(["_preflight_score","dataset","prompt_id","model"]).reset_index(drop=True)
    chosen=[]; seen_models=set(); ds_counts={}
    for i,r in x.iterrows():
        if r["model"] in seen_models: continue
        if ds_counts.get(r["dataset"],0)>=2: continue
        chosen.append(i); seen_models.add(r["model"]); ds_counts[r["dataset"]]=ds_counts.get(r["dataset"],0)+1
        if len(chosen)>=n: break
    if len(chosen)<n:
        for i in x.index:
            if i in chosen: continue
            chosen.append(i)
            if len(chosen)>=n: break
    return x.loc[chosen].drop(columns=["_preflight_score"]).reset_index(drop=True)

def invalidate_paraphrase_dependent_outputs(derived,results):
    # Preserve Phase 1/2, but remove anything that could contain Cohere-derived
    # P1/P2 data or final matched-set predictions.
    for p in [
        derived/"texts"/"P1.csv.gz",derived/"texts"/"P2.csv.gz",
        derived/"texts"/"P1_star.csv.gz",derived/"texts"/"P2_star.csv.gz",
        derived/"paraphrases"/"accepted_paraphrases.csv.gz",
        derived/"paraphrases"/"paraphrase_audit.csv.gz",
    ]:
        p.unlink(missing_ok=True)
    for p in [
        derived/"embeddings"/"P1",derived/"embeddings"/"P2",
        derived/"embeddings"/"P1_star",derived/"embeddings"/"P2_star",
        results/"oof"/"final"/"headline_8way",
        results/"oof"/"companion"/"headline_8way",
        results/"tables",
    ]:
        if p.exists(): shutil.rmtree(p)
    for p in [
        results/"final_summary.csv",results/"paired_transformation_tests.csv",
        results/"paraphrase_qc_by_model.csv",
        results/"final_headline_eligible_prompts.csv",
        results/"final_headline_eligibility_by_dataset.csv",
        results/"final_headline_eligibility_by_view_dataset.csv",
    ]:
        p.unlink(missing_ok=True)

def show_paraphrase_preflight(preflight,cfg,cache_path,results):
    con=init_cache(cache_path); rec=[]
    try:
        print("\n================ GPT-4o-mini PARAPHRASE PREFLIGHT: 5 SAMPLES ================")
        for j,r in enumerate(preflight.itertuples(),1):
            print("\n"+"="*100)
            print(f"SAMPLE {j} | dataset={r.dataset} prompt_id={r.prompt_id} source_model={r.model}")
            print("-"*100)
            print("[ORIGINAL]")
            print(str(r.response))
            row={"sample":j,"dataset":r.dataset,"prompt_id":r.prompt_id,"model":r.model,"original":str(r.response)}
            rh=text_hash(r.response)
            for kind in ("P1","P2"):
                q=para_get(con,r.row_key,kind,rh)
                print("\n"+f"[{kind}]")
                if q is None:
                    print("<no cached result>")
                    row[f"{kind}_status"]="missing"; row[f"{kind}_text"]=""; row[f"{kind}_qc"]=""
                else:
                    print(f"status={q['status']} attempt={q['attempt']}")
                    print(f"qc={q['qc_json']}")
                    print(q["text"] if q["text"] else "<FAILED / EMPTY>")
                    row[f"{kind}_status"]=q["status"]; row[f"{kind}_text"]=q["text"] or ""; row[f"{kind}_qc"]=q["qc_json"] or ""
            rec.append(row)
        print("\n"+"="*100)
    finally:
        con.close()
    atomic_csv(pd.DataFrame(rec),results/"gpt4o_mini_paraphrase_preflight.csv")
    print(f"[preflight] saved review table to {results/'gpt4o_mini_paraphrase_preflight.csv'}")

def analysis_zip(repo,results):
    out=repo/"experiments"/"experiment_01"/"EXPERIMENT_01_ANALYSIS_ONLY.zip"
    if out.exists(): out.unlink()
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in results.rglob("*"):
            if p.is_file(): z.write(p,p.relative_to(results.parent))
        for p in [repo/"experiments"/"experiment_01"/"config.json",repo/"project_state"/"EXPERIMENT_01_RQ1_RQ2_SPEC.md"]:
            if p.exists(): z.write(p,p.relative_to(repo))
    return out

def main():
    args=parse_args(); repo=Path(args.repo_root).resolve(); exp=repo/"experiments"/"experiment_01"
    cfg=load_json(exp/"config.json"); results=exp/"results"; derived=exp/"data"; cache_path=repo/".exp1_cache"/"api.sqlite3"
    results.mkdir(parents=True,exist_ok=True); derived.mkdir(parents=True,exist_ok=True)
    pos=PosCache(repo/".exp1_cache"/"pos.sqlite3")
    summary=[]
    try:
        if args.resume_phase3:
            print("\n================ FAST RESUME: LOAD PHASE-2 CHECKPOINT ================")
            raw,prompts,_=load_all_raw(repo,cfg)
            raw_emb,miss_emb=attach_raw_embeddings(raw,repo,cfg)
            miss_out=missing_raw_outputs(raw)
            repair_requests=len(miss_out)+len(miss_emb)
            print(f"[integrity] missing/invalid raw outputs={len(miss_out)} raw embeddings={len(miss_emb)}")
            if repair_requests:
                key=get_openrouter_key()
                auto=repair_requests<=int(cfg["auto_repair_request_limit"])
                if not auto:
                    print(f"[integrity] {repair_requests} repair items exceed the automatic limit; canonical repair will request approval.")
                repair_via_canonical_pipeline(repo,key,auto_approve=auto)
                raw,prompts,_=load_all_raw(repo,cfg)
                raw_emb,miss_emb=attach_raw_embeddings(raw,repo,cfg)
                miss_out=missing_raw_outputs(raw)
                if miss_out or miss_emb:
                    raise RuntimeError(
                        f"Fast Phase-3 resume refused after repair: missing outputs={len(miss_out)} "
                        f"missing embeddings={len(miss_emb)}"
                    )

            fold_path=results/"integrity"/"fold_manifest.csv"
            summary_path=results/"phase1_phase2_summary.csv"
            if not fold_path.exists() or not summary_path.exists():
                raise RuntimeError(
                    "--resume-phase3 requires completed Phase 1/2 checkpoints: "
                    "results/integrity/fold_manifest.csv and results/phase1_phase2_summary.csv. "
                    "Run normally once through Phase 2 if either is missing."
                )
            folds=pd.read_csv(fold_path)
            if folds.empty or not {"prompt_key","dataset","fold"}.issubset(folds.columns):
                raise RuntimeError(f"Saved fold manifest is invalid: {fold_path}")
            prior_summary=pd.read_csv(summary_path)
            if prior_summary.empty:
                raise RuntimeError(f"Saved Phase 1/2 summary is empty: {summary_path}")
            summary=prior_summary.to_dict("records")

            raw=apply_folds(raw,folds)
            representatives=reps(cfg)
            headline=raw[raw.model.isin(representatives)].copy()
            hgood=matched_prompt_keys(add_raw_view(headline,raw_emb),representatives,True)
            headline=headline[headline.prompt_key.isin(hgood)].copy()
            t0=add_raw_view(headline,raw_emb)

            # Reconstruct the deterministic local views in memory. This is cheap
            # and avoids rerunning any TF-IDF/MLP/bootstrap/permutation work.
            tv=transform_dataframe(headline,int(cfg["edge_crop_words_each_side"]))
            local_views={}
            for view in ["T1","T2","T3"]:
                g=tv[(tv.view==view)&tv.eligible].copy()
                good=matched_prompt_keys(g,representatives,False)
                g=g[g.prompt_key.isin(good)].copy()
                g["label"]=g.model.astype(str)
                g["_embedding"]=[None]*len(g)
                local_views[view]=g
            print(
                f"[resume-phase3] reused {len(prior_summary)} completed Phase 1/2 result cells; "
                "skipped classifier fitting, bootstrap CIs, and permutation tests."
            )
        else:
            print("\n================ PHASE 1: RAW DATA + RAW EXPERIMENTS ================")
            raw,prompts,_=load_all_raw(repo,cfg); raw_emb,miss_emb=attach_raw_embeddings(raw,repo,cfg); miss_out=missing_raw_outputs(raw)
            repair_requests=len(miss_out)+len(miss_emb)
            print(f"[integrity] missing/invalid raw outputs={len(miss_out)} raw embeddings={len(miss_emb)} estimated repair API items={repair_requests}")
            if repair_requests:
                key=get_openrouter_key()
                auto=repair_requests<=int(cfg["auto_repair_request_limit"])
                if not auto:
                    print(f"[integrity] {repair_requests} repair API items exceed the automatic limit; the canonical repair pipeline will show a live cost estimate and ask for YES.")
                repair_via_canonical_pipeline(repo,key,auto_approve=auto)
                raw,prompts,_=load_all_raw(repo,cfg); raw_emb,miss_emb=attach_raw_embeddings(raw,repo,cfg); miss_out=missing_raw_outputs(raw)
                print(f"[integrity after repair] missing/invalid raw outputs={len(miss_out)} raw embeddings={len(miss_emb)}")
            excluded,exdf=global_irreparable_prompts(raw,miss_out,miss_emb)
            dups=duplicate_prompt_report(prompts)
            print(f"[integrity exclusions] irreparable prompt blocks={len(excluded)} duplicate/near-duplicate exclusions={len(dups)}")
            folds=make_folds(prompts,int(cfg["seed"]),excluded,dups)
            print("[folds] "+", ".join(
                f"{ds}={int(n)}" for ds,n in folds.groupby("dataset").size().sort_index().items()
            )+f"; total={folds.prompt_key.nunique()}")
            save_integrity(repo,miss_out,miss_emb,exdf,dups,folds)
            raw=apply_folds(raw,folds)
            representatives=reps(cfg)
            headline=raw[raw.model.isin(representatives)].copy()
            hgood=matched_prompt_keys(add_raw_view(headline,raw_emb),representatives,True)
            headline=headline[headline.prompt_key.isin(hgood)].copy()
            t0=add_raw_view(headline,raw_emb)
            summary.extend(run_matrix(t0,cfg,pos,results,"phase1","headline_8way","T0",cfg["feature_sets"],cfg["classifiers"],perm_primary=True))
            summary.extend(within_tasks(raw,cfg,raw_emb,folds,excluded,results,pos,"phase1"))
            atomic_csv(pd.DataFrame(summary),results/"phase1_summary.csv")
            if args.stop_after_phase==1: return

            print("\n================ PHASE 2: LOCAL TRANSFORMS + NON-EMBEDDING EXPERIMENTS ================")
            tv=transform_dataframe(headline,int(cfg["edge_crop_words_each_side"])); write_view_eligibility(tv,results); local_views={}
            for view in ["T1","T2","T3"]:
                g=tv[(tv.view==view)&tv.eligible].copy(); good=matched_prompt_keys(g,representatives,False); g=g[g.prompt_key.isin(good)].copy()
                g["label"]=g.model.astype(str); g["_embedding"]=[None]*len(g); local_views[view]=g; save_view_data(g,derived,view)
                summary.extend(run_matrix(g,cfg,pos,results,"phase2","headline_8way",view,["behavioral","stylometric","tfidf"],cfg["classifiers"],False))
            atomic_csv(pd.DataFrame(summary),results/"phase1_phase2_summary.csv")
        switch_info=prepare_paraphraser_cache(
            cache_path,cfg,derived/"paraphrases"/"archive"
        )
        atomic_json(results/"active_paraphraser.json",switch_info)
        if int(switch_info.get("archived_rows",0))>0:
            invalidate_paraphrase_dependent_outputs(derived,results)

        plan=asyncio.run(priced_plan(estimate_plan(headline,local_views,cfg,cache_path),cfg))
        atomic_json(results/"api_cost_plan.json",plan)
        para_eta=plan["paraphrase_requests"]*float(cfg["api"]["rough_paraphrase_seconds_per_request"])/max(1,int(cfg["api"]["paraphrase_concurrency"]))/60
        emb_batches=plan["embedding_requests_est"]/max(1,int(cfg["api"]["embedding_batch_size"]))
        emb_eta=emb_batches*float(cfg["api"]["rough_embedding_seconds_per_batch"])/max(1,int(cfg["api"]["embedding_concurrency"]))/60
        print("\n=== PHASE 3 OPENROUTER PLAN ===")
        print(json.dumps(plan,indent=2))
        print(f"Rough API wall-time estimate (not ML): paraphrasing ~{para_eta:.1f} min; embeddings ~{emb_eta:.1f} min")
        if args.stop_after_phase==2: return
        if not args.yes_api and input("\nType YES to generate all pending paraphrases + transformed embeddings: ").strip()!="YES":
            print("Stopped safely before Phase 3. Phase 1/2 results and local transforms remain on disk."); return
        key=get_openrouter_key()

        print("\n================ PHASE 3: PARAPHRASES + EMBEDDINGS + FINAL EXPERIMENTS ================")

        # Mandatory manual quality gate: run exactly five deterministic source
        # responses first (both P1 and P2), show them in full, and continue only
        # after an explicit YES. Preflight uses at most two local-QC attempts so
        # a rejected pilot cannot consume the full six-attempt budget.
        preflight=select_paraphrase_preflight(headline,cfg)
        pre_cfg=json.loads(json.dumps(cfg))
        pre_cfg["paraphrase_max_attempts"]=min(
            int(cfg["paraphrase_max_attempts"]),
            int(cfg.get("paraphrase_preflight_max_attempts",2))
        )
        asyncio.run(generate_paraphrases(preflight,pre_cfg,key,cache_path))
        show_paraphrase_preflight(preflight,cfg,cache_path,results)
        if input("\nType YES if the five GPT-4o-mini paraphrase samples look acceptable and continue with ALL remaining paraphrases: ").strip()!="YES":
            print("Stopped after GPT-4o-mini preflight. Cohere archive and the five GPT-4o-mini samples are safely saved.")
            return

        print("\n[preflight accepted] continuing the full GPT-4o-mini paraphrase campaign...")
        asyncio.run(generate_paraphrases(headline,cfg,key,cache_path))
        semantic_qc_loop(headline,cfg,key,cache_path,raw_emb)
        pviews=paraphrase_views(headline,cfg,cache_path)
        for _v,_g in pviews.items():
            if len(_g): save_view_data(_g,derived,_v)
        # Save accepted paraphrases immediately as inspectable canonical derived data.
        para_all=pd.concat([pviews["P1"],pviews["P2"]],ignore_index=True) if len(pviews["P1"])+len(pviews["P2"]) else pd.DataFrame()
        if len(para_all):
            (derived/"paraphrases").mkdir(parents=True,exist_ok=True)
            atomic_csv(para_all.drop(columns=["_embedding"],errors="ignore"),derived/"paraphrases"/"accepted_paraphrases.csv.gz",compression="gzip")
        audit=export_paraphrase_audit(cache_path,derived/"paraphrases"/"paraphrase_audit.csv.gz")
        write_paraphrase_qc_summary(audit,headline,results)
        all_views={"T0":t0,**local_views,**pviews}
        # Embed every transformed/paraphrased view that needs a fresh representation.
        need_text=[]
        for v in ["T1","T2","T3","P1","P2","P1_star","P2_star"]:
            need_text.extend(all_views[v].text.astype(str).tolist())
        asyncio.run(embed_texts(need_text,cfg,key,cache_path))
        derived_maps={}; derived_missing={}
        for v in ["T1","T2","T3","P1","P2","P1_star","P2_star"]:
            mp,mis=export_embeddings(all_views[v],v,cfg,cache_path,derived); derived_maps[v]=mp; derived_missing[v]=mis
            all_views[v]=attach_embedding_vectors(all_views[v],mp)
        atomic_json(results/"derived_embedding_missing_counts.json",{k:len(v) for k,v in derived_missing.items()})

        # Final headline table uses one common matched prompt set across T0-T3/P1/P2,
        # enabling paired transformation statistics with identical test blocks.
        # Export per-view eligibility before taking the strict all-view
        # intersection. If paraphrase QC attrition is source/model dependent,
        # this diagnostic shows exactly where coverage collapsed instead of
        # allowing a meaningless one-prompt classifier run.
        elig_rows=[]
        per_view={}
        for _v in ["T0","T1","T2","T3","P1","P2"]:
            _good=matched_prompt_keys(all_views[_v],representatives,require_embedding=True)
            per_view[_v]=_good
            for _ds,_n in folds[folds.prompt_key.isin(_good)].groupby("dataset").size().items():
                elig_rows.append({"view":_v,"dataset":_ds,"eligible_prompts":int(_n)})
        atomic_csv(pd.DataFrame(elig_rows),results/"final_headline_eligibility_by_view_dataset.csv")

        common=common_main_prompts(all_views,representatives)
        pd.DataFrame({"prompt_key":sorted(common)}).to_csv(results/"final_headline_eligible_prompts.csv",index=False)
        cm=folds[folds.prompt_key.isin(common)].groupby("dataset").size().rename("eligible_prompts").reset_index()
        cm["total_folded_prompts"]=cm.dataset.map(folds.groupby("dataset").size())
        cm["eligible_rate"]=cm.eligible_prompts/cm.total_folded_prompts
        atomic_csv(cm,results/"final_headline_eligibility_by_dataset.csv")
        print("[eligibility by view] "+", ".join(f"{v}={len(per_view[v])}" for v in ["T0","T1","T2","T3","P1","P2"]))
        print(f"[final matched headline] prompts={len(common)} / {folds.prompt_key.nunique()}")
        if len(common)<int(cfg["outer_folds"])*2:
            raise RuntimeError(
                "Final all-view matched prompt set collapsed below a usable size "
                f"({len(common)} prompts). This is a paraphrase-QC coverage problem, not a classifier problem. "
                "See results/final_headline_eligibility_by_view_dataset.csv and "
                "results/paraphrase_qc_by_model.csv. Refusing to run/report an invalid headline classifier."
            )
        final_rows=[]
        for v in ["T0","T1","T2","T3","P1","P2"]:
            g=all_views[v]; g=g[g.prompt_key.isin(common)].copy(); g["label"]=g.model.astype(str)
            final_rows.extend(run_matrix(g,cfg,pos,results,"final","headline_8way",v,cfg["feature_sets"],cfg["classifiers"],perm_primary=True))
        # Controlled paraphrase endpoints are companion analyses.
        for v in ["P1_star","P2_star"]:
            g=all_views[v]; good=matched_prompt_keys(g,representatives,True); g=g[g.prompt_key.isin(good)].copy(); g["label"]=g.model.astype(str)
            final_rows.extend(run_matrix(g,cfg,pos,results,"companion","headline_8way",v,cfg["feature_sets"],cfg["classifiers"],perm_primary=False))
        # Within-family RQ1 is raw-only and was already run in Phase 1. Reuse
        # those OOF results rather than duplicating the entire nested-CV campaign.
        for s in summary:
            if s.get("stage")=="phase1" and str(s.get("task","")).startswith("within__"):
                z=dict(s); z["stage"]="final"; final_rows.append(z)
        final_summary=pd.DataFrame(final_rows); atomic_csv(final_summary,results/"final_summary.csv")
        make_tables(final_summary,results); paired_tests(results,cfg)
        z=analysis_zip(repo,results)
        print(f"[artifact] {z}")
        if not args.no_push:
            git_commit_push(repo,[
                "data/generation_outputs","data/embeddings","data/campaign_meta",
                "experiments/experiment_01/data","experiments/experiment_01/results",
                "experiments/experiment_01/EXPERIMENT_01_ANALYSIS_ONLY.zip"
            ],"Add Experiment 1 repaired data, transformations, paraphrases, embeddings, and results")
        print("\nExperiment 1 complete.")
    finally:
        pos.close()

if __name__=="__main__":
    main()

