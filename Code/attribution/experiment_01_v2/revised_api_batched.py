from __future__ import annotations

import asyncio
import json
import random
import sqlite3
from pathlib import Path

import aiohttp
import pandas as pd
from tqdm import tqdm

from exp1.common import text_hash, now_iso
from exp1.transforms import selected_sentence_indices, apply_sentence_rewrites
from exp1.api import (
    init_cache,
    para_get,
    para_put,
    _chat_one,
    _extract_json,
    full_prompt,
    approx_tokens,
)

P1_PROTOCOL_VERSION = "p1_multi_target_single_call_v1"


def _ensure_protocol_tables(con):
    con.execute("""CREATE TABLE IF NOT EXISTS experiment_meta(
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated TEXT NOT NULL
    )""")
    con.execute("""CREATE TABLE IF NOT EXISTS p1_protocol_archive(
        archive_id INTEGER PRIMARY KEY AUTOINCREMENT,
        row_key TEXT NOT NULL,
        kind TEXT NOT NULL,
        raw_hash TEXT NOT NULL,
        text TEXT,
        status TEXT NOT NULL,
        attempt INTEGER NOT NULL,
        selected_json TEXT,
        qc_json TEXT,
        api_json TEXT,
        original_updated TEXT,
        archived_at TEXT NOT NULL,
        source_protocol TEXT NOT NULL,
        reason TEXT NOT NULL
    )""")
    con.execute("""CREATE TABLE IF NOT EXISTS p1_target_protocol_archive(
        archive_id INTEGER PRIMARY KEY AUTOINCREMENT,
        row_key TEXT NOT NULL,
        raw_hash TEXT NOT NULL,
        target_i INTEGER NOT NULL,
        text TEXT NOT NULL,
        original_updated TEXT NOT NULL,
        archived_at TEXT NOT NULL,
        source_protocol TEXT NOT NULL,
        reason TEXT NOT NULL
    )""")
    con.commit()


def prepare_batched_p1_protocol(cache_path: Path):
    """One-time migration to a homogeneous one-call-per-row P1 protocol.

    All active P1 artifacts from the earlier per-sentence packaging are archived
    before removal from the active cache. Any partial per-target checkpoints are
    archived as well. The migration marker makes the operation idempotent, so a
    resumed run never clears newly generated batched P1 rows.
    """
    con = init_cache(cache_path)
    _ensure_protocol_tables(con)
    try:
        row = con.execute(
            "SELECT value FROM experiment_meta WHERE key='v2_p1_protocol_version'"
        ).fetchone()
        current = str(row[0]) if row else ""
        if current == P1_PROTOCOL_VERSION:
            return {"migrated": False, "active_protocol": current, "archived_p1_rows": 0,
                    "archived_target_rows": 0}

        old_protocol = current or "per_sentence_independent_legacy_v2"
        ts = now_iso()

        p1_rows = con.execute(
            """SELECT row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,updated
               FROM paraphrases WHERE kind='P1'"""
        ).fetchall()
        for r in p1_rows:
            con.execute(
                """INSERT INTO p1_protocol_archive
                   (row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,
                    original_updated,archived_at,source_protocol,reason)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (*r, ts, old_protocol, "switch_to_homogeneous_multi_target_single_call"),
            )

        target_rows = []
        try:
            target_rows = con.execute(
                "SELECT row_key,raw_hash,target_i,text,updated FROM p1_target_cache"
            ).fetchall()
        except sqlite3.OperationalError:
            target_rows = []
        for r in target_rows:
            con.execute(
                """INSERT INTO p1_target_protocol_archive
                   (row_key,raw_hash,target_i,text,original_updated,archived_at,source_protocol,reason)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (*r, ts, old_protocol, "switch_to_homogeneous_multi_target_single_call"),
            )

        con.execute("DELETE FROM paraphrases WHERE kind='P1'")
        try:
            con.execute("DELETE FROM p1_target_cache")
        except sqlite3.OperationalError:
            pass
        con.execute(
            """INSERT OR REPLACE INTO experiment_meta(key,value,updated)
               VALUES ('v2_p1_protocol_version',?,?)""",
            (P1_PROTOCOL_VERSION, now_iso()),
        )
        con.commit()
        info = {
            "migrated": True,
            "previous_protocol": old_protocol,
            "active_protocol": P1_PROTOCOL_VERSION,
            "archived_p1_rows": len(p1_rows),
            "archived_target_rows": len(target_rows),
        }
        print("[P1 protocol migration] " + json.dumps(info, sort_keys=True))
        return info
    finally:
        con.close()


def seed_v2_cache_from_v1_batched(v1_cache: Path, v2_cache: Path):
    """Seed reusable embeddings and P2 only; never re-import legacy P1.

    P1 is regenerated for every headline row under one homogeneous multi-target
    request protocol. The original Experiment-1 cache remains read-only and thus
    retains every old P1 artifact.
    """
    migration = prepare_batched_p1_protocol(v2_cache)
    v1_cache = Path(v1_cache)
    if not v1_cache.exists():
        return {**migration, "seeded_embeddings": 0, "seeded_p2": 0, "seeded_p1": 0}

    dst = init_cache(v2_cache)
    seeded_e = seeded_p2 = 0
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
                   WHERE kind='P2' AND text IS NOT NULL AND TRIM(text)<>''"""
            ).fetchall()
            for row_key, kind, raw_hash, text, attempt, selected_json, qc_json, api_json, updated in rows:
                exists = dst.execute(
                    """SELECT 1 FROM paraphrases
                       WHERE row_key=? AND kind='P2' AND raw_hash=?
                         AND text IS NOT NULL AND TRIM(text)<>''""",
                    (row_key, raw_hash),
                ).fetchone()
                if exists:
                    continue
                dst.execute(
                    """INSERT OR REPLACE INTO paraphrases
                       (row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,updated)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        row_key, "P2", raw_hash, text, "accepted_no_qc", int(attempt),
                        selected_json,
                        json.dumps({"quality_filter": "none", "seeded_from_experiment_01": True}),
                        api_json, updated,
                    ),
                )
                seeded_p2 += 1
            dst.commit()
        finally:
            src.close()
    finally:
        dst.close()

    print(
        f"[v2 batched seed] copied embeddings={seeded_e:,} P2={seeded_p2:,}; "
        "legacy P1 intentionally not imported"
    )
    return {**migration, "seeded_embeddings": seeded_e, "seeded_p2": seeded_p2, "seeded_p1": 0}


def multi_target_prompt(text, indices, spans, feedback=""):
    targets = []
    for i in indices:
        sent = str(spans[i][2])
        targets.append({
            "index": int(i),
            "sentence": sent,
            "approx_words": max(1, len(sent.split())),
        })

    requested = [int(i) for i in indices]
    schema_example = {
        "rewrites": [
            {"index": int(i), "text": "replacement sentence"}
            for i in requested[:2]
        ]
    }
    return """You are performing controlled partial editing for a scientific experiment.
The full passage is provided for context. Rewrite ONLY the target sentences listed below.
For EACH supplied target, substantially change its wording and syntax while preserving its meaning,
facts, entities, numbers, qualifications, references, tone, and approximately the same sentence length.
Do not rewrite or return any non-target sentence.
Return valid JSON only with one rewrite object for every requested target index and no extra indices.
Preserve the supplied target indices exactly. Do not use Markdown fences.
Requested indices: """ + json.dumps(requested) + "\nJSON shape example: " + json.dumps(schema_example) + (
        ("\nAdditional correction: " + feedback + "\n") if feedback else "\n"
    ) + "\nFULL PASSAGE:\n" + str(text) + "\n\nTARGETS:\n" + json.dumps(targets, ensure_ascii=False)


def _parse_all_rewrites(content, expected_indices):
    obj = _extract_json(content)
    rewrites = obj.get("rewrites", [])
    if not isinstance(rewrites, list):
        raise ValueError("rewrites is not a list")

    got = {}
    for x in rewrites:
        if not isinstance(x, dict):
            raise ValueError("rewrite entry is not an object")
        i = int(x["index"])
        txt = str(x.get("text", "")).strip()
        if not txt:
            raise ValueError(f"empty rewrite for target {i}")
        if i in got:
            raise ValueError(f"duplicate rewrite for target {i}")
        got[i] = txt

    expected = set(int(i) for i in expected_indices)
    if set(got) != expected:
        raise ValueError(f"expected targets {sorted(expected)}, got {sorted(got)}")
    return got


def estimate_missing_paraphrases_batched(raw_df: pd.DataFrame, cfg: dict, cache_path: Path):
    """Cost plan for one API call per missing P1 row, not per sentence."""
    con = init_cache(cache_path)
    p1_rows = p1_calls = p2_calls = in_tok = out_tok = 0
    p1_noop_rows = 0
    try:
        for r in raw_df.itertuples():
            rh = text_hash(r.response)
            q1 = para_get(con, r.row_key, "P1", rh)
            if not (q1 and str(q1.get("text") or "").strip()):
                p1_rows += 1
                idx, spans = selected_sentence_indices(
                    r.response, int(cfg["seed"]), r.dataset, r.prompt_id, r.model,
                    float(cfg["p1_fraction"]),
                )
                if idx:
                    p = multi_target_prompt(r.response, idx, spans, "")
                    p1_calls += 1
                    in_tok += approx_tokens(p)
                    out_tok += min(
                        int(cfg["paraphrase_max_tokens"]),
                        max(16, sum(approx_tokens(spans[i][2]) for i in idx) + 16 * len(idx)),
                    )
                else:
                    p1_noop_rows += 1

            q2 = para_get(con, r.row_key, "P2", rh)
            if not (q2 and str(q2.get("text") or "").strip()):
                p = full_prompt(r.response, "")
                p2_calls += 1
                in_tok += approx_tokens(p)
                out_tok += min(
                    int(cfg["paraphrase_max_tokens"]),
                    max(16, approx_tokens(r.response)),
                )
    finally:
        con.close()

    prompt_price = float(cfg["api"]["fallback_prompt_price_per_token"])
    completion_price = float(cfg["api"]["fallback_completion_price_per_token"])
    return {
        "p1_protocol": P1_PROTOCOL_VERSION,
        "missing_p1_rows": p1_rows,
        "p1_no_api_noop_rows": p1_noop_rows,
        "p1_api_calls": p1_calls,
        "p2_api_calls": p2_calls,
        "total_paraphrase_api_calls": p1_calls + p2_calls,
        "estimated_input_tokens": in_tok,
        "estimated_output_tokens": out_tok,
        "estimated_paraphrase_usd_fallback": in_tok * prompt_price + out_tok * completion_price,
        "note": "P1 uses exactly one API request per row containing all predetermined target sentences.",
    }


async def generate_paraphrases_batched(raw_df: pd.DataFrame, cfg: dict, key: str, cache_path: Path):
    """Generate homogeneous P1 with one multi-target call per row; P2 unchanged.

    There is no semantic/length/similarity QC. Generation-integrity failures are
    retried. A successful P1 response must contain exactly one non-empty rewrite
    for every predetermined target index. Final unusable returned content is kept
    in terminal failure metadata when no further retry remains.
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
                "row_key": r.row_key,
                "kind": kind,
                "raw_hash": rh,
                "dataset": r.dataset,
                "prompt_id": r.prompt_id,
                "model": r.model,
                "raw": str(r.response),
            })

    if not jobs:
        con.close()
        print("[paraphrase batched] all P1/P2 rows already have non-empty text")
        return

    configured = int(cfg["api"]["paraphrase_concurrency"])
    effective = min(configured, int(cfg.get("paraphrase_retry_concurrency", 4)))
    sem = asyncio.Semaphore(effective)
    max_attempts = int(cfg.get("paraphrase_generation_integrity_attempts", 6))
    cap = int(cfg["paraphrase_max_tokens"])
    print(
        f"[paraphrase batched] pending row-views={len(jobs)} "
        f"effective_concurrency={effective} max_tokens={cap} "
        f"P1_protocol={P1_PROTOCOL_VERSION}"
    )

    async def call_one(session, prompt):
        async with sem:
            return await _chat_one(session, key, cfg["paraphrase_model"], prompt, cfg)

    async def work(session, j):
        if j["kind"] == "P1":
            idx, spans = selected_sentence_indices(
                j["raw"], int(cfg["seed"]), j["dataset"], j["prompt_id"], j["model"],
                float(cfg["p1_fraction"]),
            )
            if not idx:
                return {
                    **j,
                    "ok": True,
                    "text": j["raw"],
                    "attempt": 0,
                    "selected": {"indices": [], "reason": "no_eligible_prose_sentences"},
                    "api": {"mode": "no_eligible_prose_noop", "targets": 0,
                            "p1_protocol": P1_PROTOCOL_VERSION},
                }

            last = ""
            final_content = ""
            final_api = None
            for attempt in range(1, max_attempts + 1):
                feedback = "" if attempt == 1 else (
                    "The previous response was malformed. Return exactly one non-empty rewrite "
                    "for every requested target index, preserving those indices exactly."
                )
                prompt = multi_target_prompt(j["raw"], idx, spans, feedback)
                ok, content, data = await call_one(session, prompt)
                final_content = str(content or "")
                final_api = data
                if not ok:
                    last = str((data or {}).get("error", "request failed"))
                    if "HTTP 402" in last and "in-flight" in last.lower():
                        await asyncio.sleep(min(30.0, 4.0 * attempt) + random.random())
                    continue
                try:
                    got = _parse_all_rewrites(final_content, idx)
                    final = apply_sentence_rewrites(j["raw"], spans, idx, got)
                    return {
                        **j,
                        "ok": True,
                        "text": final,
                        "attempt": attempt,
                        "selected": {"indices": idx},
                        "api": {
                            "mode": "multi_target_single_call_no_qc",
                            "targets": len(idx),
                            "p1_protocol": P1_PROTOCOL_VERSION,
                            "response": data,
                        },
                    }
                except Exception as e:
                    last = f"P1 format failure: {e}"

            meta = {
                "error": last,
                "p1_protocol": P1_PROTOCOL_VERSION,
                "final_api": final_api,
            }
            if final_content.strip():
                meta["final_unusable_content"] = final_content
            return {
                **j,
                "ok": False,
                "text": "",
                "attempt": max_attempts,
                "selected": {"indices": idx},
                "api": meta,
            }

        # P2 remains the same full-text paraphrase transformation, now capped at
        # the common 2048-token ceiling and using temperature=0 from config.
        last = ""
        final_content = ""
        final_api = None
        for attempt in range(1, max_attempts + 1):
            ok, content, data = await call_one(session, full_prompt(j["raw"], ""))
            final_content = str(content or "")
            final_api = data
            if ok and final_content.strip():
                return {
                    **j,
                    "ok": True,
                    "text": final_content.strip(),
                    "attempt": attempt,
                    "selected": None,
                    "api": data,
                }
            last = str((data or {}).get("error", "empty completion"))
            if "HTTP 402" in last and "in-flight" in last.lower():
                await asyncio.sleep(min(30.0, 4.0 * attempt) + random.random())

        meta = {"error": last, "final_api": final_api}
        if final_content.strip():
            meta["final_unusable_content"] = final_content
        return {
            **j,
            "ok": False,
            "text": "",
            "attempt": max_attempts,
            "selected": None,
            "api": meta,
        }

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None),
        connector=aiohttp.TCPConnector(limit=effective * 2),
        trust_env=True,
    ) as session:
        tasks = [asyncio.create_task(work(session, j)) for j in jobs]
        bar = tqdm(total=len(tasks), desc="Paraphrasing v2 batched", unit="row-view")
        okn = err = p1_ok = p2_ok = 0
        try:
            for fut in asyncio.as_completed(tasks):
                x = await fut
                status = "accepted_no_qc" if x["ok"] else "failed_generation"
                # Save each completed row immediately. Successful rows are never
                # regenerated on resume. Retried failed attempts need not be kept;
                # terminal returned content is preserved in api_json above.
                para_put(
                    con,
                    x["row_key"],
                    x["kind"],
                    x["raw_hash"],
                    x["text"],
                    status,
                    x["attempt"],
                    x["selected"],
                    {"quality_filter": "none"},
                    x["api"],
                )
                okn += int(x["ok"])
                err += int(not x["ok"])
                p1_ok += int(x["ok"] and x["kind"] == "P1")
                p2_ok += int(x["ok"] and x["kind"] == "P2")
                bar.update(1)
                bar.set_postfix(ok=okn, err=err, p1=p1_ok, p2=p2_ok)
        finally:
            bar.close()
            con.close()
