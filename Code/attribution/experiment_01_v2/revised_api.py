from __future__ import annotations
import asyncio
import json
import sqlite3
from pathlib import Path

import aiohttp
import pandas as pd
from tqdm import tqdm

from exp1.common import text_hash
from exp1.transforms import selected_sentence_indices, apply_sentence_rewrites
from exp1.api import (
    init_cache,
    para_get,
    para_put,
    _chat_one,
    _extract_json,
    partial_prompt,
    full_prompt,
    approx_tokens,
)


def seed_v2_cache_from_v1(v1_cache: Path, v2_cache: Path):
    """Copy reusable content-addressed embeddings and any non-empty GPT-4o-mini
    paraphrase from Experiment 1 into the isolated v2 cache.

    The original cache is read only. Old acceptance/rejection labels are not
    carried forward: every non-empty paraphrase is usable in v2 because v2 has
    no paraphrase quality filter. Rows whose old run ended with empty text are
    simply regenerated.
    """
    v1_cache = Path(v1_cache)
    if not v1_cache.exists():
        return {"seeded_embeddings": 0, "seeded_paraphrases": 0}

    dst = init_cache(v2_cache)
    seeded_e = seeded_p = 0
    try:
        src = sqlite3.connect(f"file:{v1_cache}?mode=ro", uri=True)
        try:
            before = int(dst.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])
            for h, dim, vec, updated in src.execute(
                "SELECT hash,dim,vector,updated FROM embeddings"
            ):
                dst.execute(
                    "INSERT OR IGNORE INTO embeddings(hash,dim,vector,updated) VALUES (?,?,?,?)",
                    (h, dim, vec, updated),
                )
            after = int(dst.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])
            seeded_e = after - before

            rows = src.execute(
                """SELECT row_key,kind,raw_hash,text,attempt,selected_json,qc_json,api_json,updated
                   FROM paraphrases
                   WHERE kind IN ('P1','P2') AND text IS NOT NULL AND TRIM(text)<>''"""
            ).fetchall()
            for row_key, kind, raw_hash, text, attempt, selected_json, qc_json, api_json, updated in rows:
                exists = dst.execute(
                    "SELECT 1 FROM paraphrases WHERE row_key=? AND kind=? AND raw_hash=? AND text IS NOT NULL AND TRIM(text)<>''",
                    (row_key, kind, raw_hash),
                ).fetchone()
                if exists:
                    continue
                dst.execute(
                    """INSERT OR REPLACE INTO paraphrases
                       (row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,updated)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        row_key, kind, raw_hash, text, "accepted_no_qc", int(attempt),
                        selected_json,
                        json.dumps({"quality_filter": "none", "seeded_from_experiment_01": True}),
                        api_json, updated,
                    ),
                )
                seeded_p += 1
            dst.commit()
        finally:
            src.close()
    finally:
        dst.close()

    print(f"[v2 seed] copied embeddings={seeded_e:,} non-empty paraphrases={seeded_p:,} from Experiment 1")
    return {"seeded_embeddings": seeded_e, "seeded_paraphrases": seeded_p}


def estimate_missing_paraphrases(raw_df: pd.DataFrame, cfg: dict, cache_path: Path):
    con = init_cache(cache_path)
    p1_rows = p1_calls = p2_calls = in_tok = out_tok = 0
    try:
        for r in raw_df.itertuples():
            rh = text_hash(r.response)
            q1 = para_get(con, r.row_key, "P1", rh)
            if not (q1 and str(q1.get("text") or "").strip()):
                idx, spans = selected_sentence_indices(
                    r.response, int(cfg["seed"]), r.dataset, r.prompt_id, r.model,
                    float(cfg["p1_fraction"]),
                )
                p1_rows += 1
                for i in idx:
                    p = partial_prompt(r.response, [i], spans, "")
                    p1_calls += 1
                    in_tok += approx_tokens(p)
                    out_tok += max(8, approx_tokens(spans[i][2]))

            q2 = para_get(con, r.row_key, "P2", rh)
            if not (q2 and str(q2.get("text") or "").strip()):
                p = full_prompt(r.response, "")
                p2_calls += 1
                in_tok += approx_tokens(p)
                out_tok += max(16, approx_tokens(r.response))
    finally:
        con.close()

    prompt_price = float(cfg["api"]["fallback_prompt_price_per_token"])
    completion_price = float(cfg["api"]["fallback_completion_price_per_token"])
    return {
        "missing_p1_rows": p1_rows,
        "p1_api_calls": p1_calls,
        "p2_api_calls": p2_calls,
        "total_paraphrase_api_calls": p1_calls + p2_calls,
        "estimated_input_tokens": in_tok,
        "estimated_output_tokens": out_tok,
        "estimated_paraphrase_usd_fallback": in_tok * prompt_price + out_tok * completion_price,
    }


async def generate_paraphrases_no_qc(raw_df: pd.DataFrame, cfg: dict, key: str, cache_path: Path):
    """Fill every P1/P2 row without semantic/length/number/similarity QC.

    Only generation integrity is enforced: HTTP success, non-empty completion,
    and for P1 a parseable target-index JSON response. These are retried because
    they are transport/format failures, not quality filtering.
    """
    con = init_cache(cache_path)
    jobs = []
    for r in raw_df.itertuples():
        rh = text_hash(r.response)
        for kind in ("P1", "P2"):
            q = para_get(con, r.row_key, kind, rh)
            if q and str(q.get("text") or "").strip():
                continue
            jobs.append({
                "row_key": r.row_key, "kind": kind, "raw_hash": rh,
                "dataset": r.dataset, "prompt_id": r.prompt_id,
                "model": r.model, "raw": r.response,
            })
    if not jobs:
        con.close()
        print("[paraphrase v2] all P1/P2 rows already have non-empty text")
        return

    sem = asyncio.Semaphore(int(cfg["api"]["paraphrase_concurrency"]))
    max_attempts = int(cfg.get("paraphrase_generation_integrity_attempts", 6))

    async def one_target(session, j, target_i, spans):
        last = ""
        for attempt in range(1, max_attempts + 1):
            feedback = "" if attempt == 1 else "Return exactly the requested JSON object for this target index."
            prompt = partial_prompt(j["raw"], [target_i], spans, feedback)
            async with sem:
                ok, content, data = await _chat_one(session, key, cfg["paraphrase_model"], prompt, cfg)
            if not ok:
                last = str(data.get("error", "request failed"))
                continue
            try:
                obj = _extract_json(content)
                got = {int(x["index"]): str(x["text"]) for x in obj.get("rewrites", [])}
                if set(got) != {target_i} or not got[target_i].strip():
                    raise ValueError(f"expected target {target_i}, got {sorted(got)}")
                return got[target_i], attempt, data
            except Exception as e:
                last = f"P1 format failure: {e}"
        raise RuntimeError(last or f"P1 target {target_i} failed generation integrity")

    async def work(session, j):
        try:
            if j["kind"] == "P1":
                idx, spans = selected_sentence_indices(
                    j["raw"], int(cfg["seed"]), j["dataset"], j["prompt_id"], j["model"],
                    float(cfg["p1_fraction"]),
                )
                if not idx:
                    return {**j, "ok": True, "text": str(j["raw"]), "attempt": 0,
                            "selected": {"indices": [], "reason": "no_eligible_prose_sentences"},
                            "api": {"mode": "no_eligible_prose_noop", "targets": 0}}
                got = {}
                attempts = []
                for target_i in idx:
                    text, att, _ = await one_target(session, j, target_i, spans)
                    got[target_i] = text
                    attempts.append(att)
                final = apply_sentence_rewrites(j["raw"], spans, idx, got)
                return {**j, "ok": True, "text": final, "attempt": max(attempts),
                        "selected": {"indices": idx},
                        "api": {"mode": "per_sentence_independent_no_qc", "targets": len(idx)}}

            last = ""
            for attempt in range(1, max_attempts + 1):
                prompt = full_prompt(j["raw"], "")
                async with sem:
                    ok, content, data = await _chat_one(session, key, cfg["paraphrase_model"], prompt, cfg)
                if ok and str(content).strip():
                    return {**j, "ok": True, "text": str(content).strip(), "attempt": attempt,
                            "selected": None, "api": data}
                last = str(data.get("error", "empty completion"))
            raise RuntimeError(last or "P2 failed generation integrity")
        except Exception as e:
            return {**j, "ok": False, "text": "", "attempt": max_attempts,
                    "selected": None, "api": {"error": str(e)}}

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None),
        connector=aiohttp.TCPConnector(limit=int(cfg["api"]["paraphrase_concurrency"]) * 2),
        trust_env=True,
    ) as session:
        tasks = [asyncio.create_task(work(session, j)) for j in jobs]
        bar = tqdm(total=len(tasks), desc="Paraphrasing v2 (no QC)", unit="row-view")
        okn = err = 0
        try:
            for fut in asyncio.as_completed(tasks):
                x = await fut
                status = "accepted_no_qc" if x["ok"] else "failed_generation"
                para_put(
                    con, x["row_key"], x["kind"], x["raw_hash"], x["text"],
                    status, x["attempt"], x["selected"],
                    {"quality_filter": "none"}, x["api"],
                )
                okn += int(x["ok"])
                err += int(not x["ok"])
                bar.update(1)
                bar.set_postfix(ok=okn, err=err)
        finally:
            bar.close()
            con.close()


def load_paraphrase_df_no_qc(raw_df: pd.DataFrame, cache_path: Path):
    con = init_cache(cache_path)
    rows = []
    try:
        for r in raw_df.itertuples():
            rh = text_hash(r.response)
            for kind in ("P1", "P2"):
                q = para_get(con, r.row_key, kind, rh)
                if q and str(q.get("text") or "").strip():
                    rows.append({
                        "row_key": r.row_key,
                        "dataset": r.dataset,
                        "prompt_id": r.prompt_id,
                        "prompt_key": r.prompt_key,
                        "model": r.model,
                        "fold": r.fold,
                        "view": kind,
                        "text": str(q["text"]),
                        "status": "accepted_no_qc",
                        "attempt": int(q.get("attempt") or 0),
                        "selected_json": q.get("selected_json"),
                    })
    finally:
        con.close()
    return pd.DataFrame(rows)
