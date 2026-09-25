from __future__ import annotations
import argparse
import asyncio
import importlib.util
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD_EXP = HERE.parent / "experiment_01"
if str(OLD_EXP) not in sys.path:
    sys.path.insert(0, str(OLD_EXP))

# Reuse stable, already-tested CV/features/statistics/data-loading machinery
# without modifying Experiment 1 itself.
spec = importlib.util.spec_from_file_location("experiment01_old_main", OLD_EXP / "main.py")
old_main = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(old_main)

from exp1.common import load_json, atomic_csv, atomic_json, get_openrouter_key, git_commit_push, text_hash
from exp1.data import (
    load_all_raw,
    attach_raw_embeddings,
    missing_raw_outputs,
    repair_via_canonical_pipeline,
    global_irreparable_prompts,
    duplicate_prompt_report,
    make_folds,
    apply_folds,
)
from exp1.features import PosCache, attach_embedding_vectors
from exp1.api import init_cache, embed_texts, vector_for_text, export_paraphrase_audit

from revised_transforms import transform_dataframe_v2, controlled_paraphrase_view_v2
from revised_api import (
    seed_v2_cache_from_v1,
    estimate_missing_paraphrases,
    generate_paraphrases_no_qc,
    load_paraphrase_df_no_qc,
)


def parse_args():
    p = argparse.ArgumentParser(description="Experiment 1 v2: adaptive T1 + no paraphrase QC + LR/MLP1")
    p.add_argument("--repo-root", required=True)
    p.add_argument("--yes-api", action="store_true", help="Skip API confirmation.")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--stop-after-data", action="store_true",
                   help="Stop after revised views/paraphrases/embeddings are complete, before classifier training.")
    return p.parse_args()


def save_integrity_v2(results: Path, missing_out, missing_emb, exclusions, dups, folds):
    p = results / "integrity"
    p.mkdir(parents=True, exist_ok=True)
    atomic_csv(pd.DataFrame({"row_key": missing_out}), p / "missing_outputs_after_repair.csv")
    atomic_csv(pd.DataFrame({"row_key": missing_emb}), p / "missing_embeddings_after_repair.csv")
    atomic_csv(exclusions, p / "global_excluded_prompts.csv")
    atomic_csv(dups, p / "duplicate_prompt_report.csv")
    atomic_csv(folds, p / "fold_manifest.csv")


def save_view_data(df: pd.DataFrame, derived: Path, view: str):
    p = derived / "texts"
    p.mkdir(parents=True, exist_ok=True)
    cols = ["dataset", "prompt_id", "prompt_key", "row_key", "model", "fold", "view", "text"]
    atomic_csv(df[cols], p / f"{view}.csv.gz", compression="gzip")


def count_missing_embedding_texts(texts, cfg, cache_path: Path):
    con = init_cache(cache_path)
    missing = {}
    try:
        for t in texts:
            s = str(t)
            if vector_for_text(con, s, cfg) is None:
                missing.setdefault(text_hash(s), s)
    finally:
        con.close()
    return list(missing.values())


def export_embeddings_v2(view_df, view, cfg, cache_path, derived):
    con = init_cache(cache_path)
    mp = {}
    missing = []
    try:
        for r in view_df.itertuples():
            v = vector_for_text(con, r.text, cfg)
            if v is None:
                missing.append(r.row_key)
            else:
                mp[r.row_key] = v
    finally:
        con.close()

    base = derived / "embeddings" / view
    base.mkdir(parents=True, exist_ok=True)
    for ds, g in view_df.groupby("dataset", sort=True):
        keys = g.row_key.astype(str).to_numpy()
        vecs = []
        mask = []
        for k in keys:
            v = mp.get(k)
            mask.append(v is not None)
            vecs.append(v if v is not None else np.full(int(cfg["embedding_dim"]), np.nan, dtype=np.float32))
        np.savez_compressed(
            base / f"{ds}.npz",
            row_keys=keys,
            embeddings=np.vstack(vecs).astype(np.float32),
            success_mask=np.asarray(mask, bool),
        )
    return mp, missing


def build_paraphrase_views(headline, cfg, cache_path):
    para = load_paraphrase_df_no_qc(headline, cache_path)
    views = {}
    for v in ("P1", "P2"):
        g = para[para.view == v].copy()
        g["label"] = g.model.astype(str)
        views[v] = g

        star = g.copy()
        star["view"] = v + "_star"
        star["text"] = [controlled_paraphrase_view_v2(t, cfg) for t in g.text]
        star = star[star.text.notna() & star.text.astype(str).str.len().gt(0)].copy()
        views[v + "_star"] = star
    return views


def assert_complete_view(name, df, headline, require_embedding=False):
    expected_rows = set(headline.row_key.astype(str))
    got_rows = set(df.row_key.astype(str))
    missing = sorted(expected_rows - got_rows)
    extra = sorted(got_rows - expected_rows)
    if missing or extra:
        raise RuntimeError(
            f"{name}: expected exactly {len(expected_rows)} representative rows, got {len(got_rows)}; "
            f"missing={len(missing)} extra={len(extra)}. Refusing to silently shrink the experiment."
        )
    if df.prompt_key.nunique() != headline.prompt_key.nunique():
        raise RuntimeError(
            f"{name}: expected {headline.prompt_key.nunique()} prompt blocks, got {df.prompt_key.nunique()}."
        )
    if require_embedding and df["_embedding"].map(lambda x: x is None).any():
        raise RuntimeError(f"{name}: missing embeddings remain after API repair")


def paraphrase_generation_summary(cache_path: Path, headline: pd.DataFrame, results: Path):
    con = init_cache(cache_path)
    rows = []
    try:
        for kind in ("P1", "P2"):
            for model, g in headline.groupby("model", sort=True):
                nonempty = 0
                statuses = {}
                for r in g.itertuples():
                    q = con.execute(
                        "SELECT text,status FROM paraphrases WHERE row_key=? AND kind=? AND raw_hash=?",
                        (r.row_key, kind, text_hash(r.response)),
                    ).fetchone()
                    if q and str(q[0] or "").strip():
                        nonempty += 1
                        statuses[str(q[1])] = statuses.get(str(q[1]), 0) + 1
                rows.append({
                    "kind": kind,
                    "model": model,
                    "rows": len(g),
                    "nonempty": nonempty,
                    "coverage": nonempty / len(g) if len(g) else np.nan,
                    "statuses_json": json.dumps(statuses, sort_keys=True),
                    "quality_filter": "none",
                })
    finally:
        con.close()
    atomic_csv(pd.DataFrame(rows), results / "paraphrase_generation_coverage.csv")


def make_analysis_zip(exp: Path, results: Path):
    out = exp / "EXPERIMENT_01_V2_ANALYSIS_ONLY.zip"
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in results.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(exp))
        for name in ("config.json", "README.md", "main.py", "revised_api.py", "revised_transforms.py", "self_test.py"):
            p = exp / name
            if p.exists():
                z.write(p, p.relative_to(exp.parent.parent))
    return out


def main():
    args = parse_args()
    repo = Path(args.repo_root).resolve()
    exp = HERE
    results = exp / "results"
    derived = exp / "data"
    cache_path = repo / ".exp1_v2_cache" / "api.sqlite3"
    old_cache_path = repo / ".exp1_cache" / "api.sqlite3"
    cfg = load_json(exp / "config.json")
    results.mkdir(parents=True, exist_ok=True)
    derived.mkdir(parents=True, exist_ok=True)
    pos = PosCache(repo / ".exp1_v2_cache" / "pos.sqlite3")

    try:
        print("\n================ EXPERIMENT 1 V2: INTEGRITY ================")
        raw, prompts, _ = load_all_raw(repo, cfg)
        raw_emb, miss_emb = attach_raw_embeddings(raw, repo, cfg)
        miss_out = missing_raw_outputs(raw)
        repair_requests = len(miss_out) + len(miss_emb)
        print(f"[integrity] missing/invalid raw outputs={len(miss_out)} raw embeddings={len(miss_emb)}")
        if repair_requests:
            key = get_openrouter_key()
            auto = repair_requests <= int(cfg["auto_repair_request_limit"])
            repair_via_canonical_pipeline(repo, key, auto_approve=auto)
            raw, prompts, _ = load_all_raw(repo, cfg)
            raw_emb, miss_emb = attach_raw_embeddings(raw, repo, cfg)
            miss_out = missing_raw_outputs(raw)
            if miss_out or miss_emb:
                raise RuntimeError(f"raw repair incomplete: outputs={len(miss_out)} embeddings={len(miss_emb)}")

        excluded, exdf = global_irreparable_prompts(raw, miss_out, miss_emb)
        dups = duplicate_prompt_report(prompts)
        folds = make_folds(prompts, int(cfg["seed"]), excluded, dups)
        save_integrity_v2(results, miss_out, miss_emb, exdf, dups, folds)
        print("[folds] " + ", ".join(f"{ds}={int(n)}" for ds, n in folds.groupby("dataset").size().sort_index().items())
              + f"; total={folds.prompt_key.nunique()}")

        raw = apply_folds(raw, folds)
        representatives = old_main.reps(cfg)
        headline = raw[raw.model.isin(representatives)].copy()
        t0_full = old_main.add_raw_view(headline, raw_emb)
        hgood = old_main.matched_prompt_keys(t0_full, representatives, True)
        headline = headline[headline.prompt_key.isin(hgood)].copy()
        t0 = old_main.add_raw_view(headline, raw_emb)
        print(f"[headline raw] prompts={headline.prompt_key.nunique()} rows={len(headline)}")

        print("\n================ V2 LOCAL TRANSFORMS ================")
        tv = transform_dataframe_v2(headline, cfg)
        old_main.write_view_eligibility(tv, results)
        local_views = {}
        for view in ("T1", "T2", "T3"):
            g = tv[(tv.view == view) & tv.eligible].copy()
            good = old_main.matched_prompt_keys(g, representatives, False)
            g = g[g.prompt_key.isin(good)].copy()
            g["label"] = g.model.astype(str)
            g["_embedding"] = [None] * len(g)
            local_views[view] = g
            save_view_data(g, derived, view)
            print(f"[{view}] complete prompts={len(good)} rows={len(g)}")
            assert_complete_view(view, g, headline, require_embedding=False)

        print("\n================ V2 CACHE SEED ================")
        seed_info = seed_v2_cache_from_v1(old_cache_path, cache_path)
        atomic_json(results / "cache_seed_from_experiment_01.json", seed_info)

        para_plan = estimate_missing_paraphrases(headline, cfg, cache_path)
        known_local_texts = []
        for v in ("T1", "T2", "T3"):
            known_local_texts.extend(local_views[v].text.astype(str).tolist())
        missing_local_emb = count_missing_embedding_texts(known_local_texts, cfg, cache_path)
        plan = dict(para_plan)
        plan["known_local_transform_embedding_texts_missing"] = len(missing_local_emb)
        plan["note"] = "P1/P2 embedding misses are counted after missing paraphrases are generated; v1 content-addressed embeddings are reused when text is identical."
        atomic_json(results / "api_plan_before_generation.json", plan)
        print("\n=== V2 API PLAN (after reusing Experiment 1 cache) ===")
        print(json.dumps(plan, indent=2))

        needs_api = para_plan["total_paraphrase_api_calls"] > 0 or len(missing_local_emb) > 0
        key = None
        if needs_api:
            if not args.yes_api and input("\nType YES to generate missing no-QC paraphrases and embeddings: ").strip() != "YES":
                print("Stopped safely before new API calls.")
                return
            key = get_openrouter_key()

        if para_plan["total_paraphrase_api_calls"] > 0:
            print("\n================ V2 PARAPHRASES: NO QUALITY FILTER ================")
            asyncio.run(generate_paraphrases_no_qc(headline, cfg, key, cache_path))

        pviews = build_paraphrase_views(headline, cfg, cache_path)
        for v in ("P1", "P2", "P1_star", "P2_star"):
            assert_complete_view(v, pviews[v], headline, require_embedding=False)
            save_view_data(pviews[v], derived, v)
            print(f"[{v}] prompts={pviews[v].prompt_key.nunique()} rows={len(pviews[v])}")

        paraphrase_generation_summary(cache_path, headline, results)
        export_paraphrase_audit(cache_path, derived / "paraphrases" / "paraphrase_audit.csv.gz")
        para_all = pd.concat([pviews["P1"], pviews["P2"]], ignore_index=True)
        atomic_csv(
            para_all.drop(columns=["_embedding"], errors="ignore"),
            derived / "paraphrases" / "all_paraphrases_no_qc.csv.gz",
            compression="gzip",
        )

        all_views = {"T0": t0, **local_views, **pviews}
        need_texts = []
        for v in ("T1", "T2", "T3", "P1", "P2", "P1_star", "P2_star"):
            need_texts.extend(all_views[v].text.astype(str).tolist())
        missing_all_emb = count_missing_embedding_texts(need_texts, cfg, cache_path)
        atomic_json(results / "embedding_plan_after_paraphrase.json", {
            "unique_missing_embedding_texts": len(missing_all_emb),
            "embedding_model": cfg["embedding_model"],
        })
        print(f"[embedding v2] unique missing texts after cache reuse={len(missing_all_emb)}")
        if missing_all_emb:
            if key is None:
                if not args.yes_api and input("Type YES to request the remaining embeddings: ").strip() != "YES":
                    print("Stopped safely before embedding API calls.")
                    return
                key = get_openrouter_key()
            asyncio.run(embed_texts(need_texts, cfg, key, cache_path))

        missing_by_view = {}
        for v in ("T1", "T2", "T3", "P1", "P2", "P1_star", "P2_star"):
            mp, missing = export_embeddings_v2(all_views[v], v, cfg, cache_path, derived)
            all_views[v] = attach_embedding_vectors(all_views[v], mp)
            missing_by_view[v] = len(missing)
            if missing:
                raise RuntimeError(f"{v}: {len(missing)} embeddings still missing")
            assert_complete_view(v, all_views[v], headline, require_embedding=True)
        atomic_json(results / "derived_embedding_missing_counts.json", missing_by_view)

        if args.stop_after_data:
            print("[stop-after-data] revised data and embeddings are complete; classifiers not run.")
            return

        print("\n================ V2 CLASSIFIER CAMPAIGN: LR + MLP1 ================")
        final_rows = []
        for v in ("T0", "T1", "T2", "T3", "P1", "P2"):
            g = all_views[v].copy()
            g["label"] = g.model.astype(str)
            final_rows.extend(old_main.run_matrix(
                g, cfg, pos, results, "final", "headline_8way", v,
                cfg["feature_sets"], cfg["classifiers"], perm_primary=True,
            ))

        for v in ("P1_star", "P2_star"):
            g = all_views[v].copy()
            g["label"] = g.model.astype(str)
            final_rows.extend(old_main.run_matrix(
                g, cfg, pos, results, "companion", "headline_8way", v,
                cfg["feature_sets"], cfg["classifiers"], perm_primary=False,
            ))

        # RQ1b is unchanged scientifically, but v2 stores its LR/MLP1 results
        # separately and contains no MLP2 output at all.
        final_rows.extend(old_main.within_tasks(
            raw, cfg, raw_emb, folds, excluded, results, pos, "final"
        ))

        final_summary = pd.DataFrame(final_rows)
        atomic_csv(final_summary, results / "final_summary.csv")
        old_main.make_tables(final_summary, results)
        old_main.paired_tests(results, cfg)

        # Explicitly document that every headline view uses the same prompt set.
        coverage = []
        for v in ("T0", "T1", "T2", "T3", "P1", "P2", "P1_star", "P2_star"):
            g = all_views[v]
            coverage.append({"view": v, "rows": len(g), "prompts": g.prompt_key.nunique()})
        atomic_csv(pd.DataFrame(coverage), results / "headline_view_coverage.csv")

        z = make_analysis_zip(exp, results)
        print(f"[artifact] {z}")
        if not args.no_push:
            git_commit_push(
                repo,
                ["experiments/experiment_01_v2"],
                "Add revised Experiment 1 v2 data, no-QC paraphrases, embeddings, and results",
            )
        print("\nExperiment 1 v2 complete.")
    finally:
        pos.close()


if __name__ == "__main__":
    main()
