from __future__ import annotations
import asyncio
import json
import random
from pathlib import Path

import aiohttp
import tiktoken
from tqdm import tqdm

from exp1.common import text_hash, now_iso
from exp1.transforms import selected_sentence_indices, apply_sentence_rewrites
from exp1.api import (
    init_cache, para_get, para_put, _chat_one, _extract_json,
    partial_prompt, full_prompt, approx_tokens,
)

_TOKEN_ENC = None


def _token_count(text):
    global _TOKEN_ENC
    if _TOKEN_ENC is None:
        try:
            _TOKEN_ENC = tiktoken.encoding_for_model("gpt-4o-mini")
        except Exception:
            _TOKEN_ENC = tiktoken.get_encoding("o200k_base")
    return len(_TOKEN_ENC.encode(str(text)))


def _ensure_target_cache(con):
    con.execute("""CREATE TABLE IF NOT EXISTS p1_target_cache(
        row_key TEXT NOT NULL,
        raw_hash TEXT NOT NULL,
        target_i INTEGER NOT NULL,
        text TEXT NOT NULL,
        updated TEXT NOT NULL,
        PRIMARY KEY(row_key,raw_hash,target_i)
    )""")
    con.execute("""CREATE TABLE IF NOT EXISTS p1_target_token_cap_archive(
        archive_id INTEGER PRIMARY KEY AUTOINCREMENT,
        row_key TEXT NOT NULL,
        raw_hash TEXT NOT NULL,
        target_i INTEGER NOT NULL,
        text TEXT NOT NULL,
        original_updated TEXT NOT NULL,
        archived_at TEXT NOT NULL,
        measured_tokens INTEGER NOT NULL,
        reason TEXT NOT NULL
    )""")
    con.commit()


def _target_get(con,row_key,raw_hash,target_i,cap_tokens):
    row=con.execute(
        "SELECT text,updated FROM p1_target_cache WHERE row_key=? AND raw_hash=? AND target_i=?",
        (str(row_key),str(raw_hash),int(target_i)),
    ).fetchone()
    if not row or not str(row[0] or "").strip():
        return None

    text=str(row[0])
    n=_token_count(text)
    if n<=int(cap_tokens):
        return text

    # This target was generated during an earlier run whose global ceiling could
    # exceed 2048. Preserve the paid target before removing it from active reuse.
    con.execute(
        """INSERT INTO p1_target_token_cap_archive
           (row_key,raw_hash,target_i,text,original_updated,archived_at,measured_tokens,reason)
           VALUES (?,?,?,?,?,?,?,?)""",
        (str(row_key),str(raw_hash),int(target_i),text,str(row[1]),now_iso(),int(n),
         "cached_P1_target_content_over_2048"),
    )
    con.execute(
        "DELETE FROM p1_target_cache WHERE row_key=? AND raw_hash=? AND target_i=?",
        (str(row_key),str(raw_hash),int(target_i)),
    )
    con.commit()
    print(
        f"[2048 cap audit] archived over-cap cached P1 target "
        f"row={row_key} target={target_i} tokens={n}; regenerating"
    )
    return None


def _target_put(con,row_key,raw_hash,target_i,text):
    con.execute(
        """INSERT OR REPLACE INTO p1_target_cache(row_key,raw_hash,target_i,text,updated)
           VALUES (?,?,?,?,?)""",
        (str(row_key),str(raw_hash),int(target_i),str(text),now_iso()),
    )
    con.commit()


async def generate_paraphrases_no_qc_resilient(raw_df, cfg: dict, key: str, cache_path: Path):
    """Resume only missing/empty P1/P2 rows, preserving paid useful work.

    The resume path is intentionally conservative about OpenRouter credit
    reservation. P1 calls use a per-sentence max-token ceiling bounded by the
    global 2048-token ceiling, and retry concurrency defaults to 4. This greatly
    reduces temporary HTTP 402 failures caused by many expensive in-flight
    reservations.

    Every successfully parsed P1 target sentence is checkpointed immediately in
    p1_target_cache. If the process is interrupted before the whole P1 row is
    reconstructed, those already-paid target rewrites are reused on the next run.
    A cached target whose own text exceeds 2048 tokens is archived and regenerated
    rather than reused, so partial checkpoints cannot bypass the final token cap.
    Existing complete non-empty P1/P2 rows are otherwise never regenerated.
    """
    con = init_cache(cache_path)
    _ensure_target_cache(con)

    jobs = []
    total_units = 0
    for r in raw_df.itertuples():
        rh = text_hash(r.response)
        for kind in ("P1", "P2"):
            q = para_get(con, r.row_key, kind, rh)
            if q and str(q.get("text") or "").strip():
                continue
            j={
                "row_key": r.row_key,
                "kind": kind,
                "raw_hash": rh,
                "dataset": r.dataset,
                "prompt_id": r.prompt_id,
                "model": r.model,
                "raw": r.response,
            }
            if kind=="P1":
                idx,spans=selected_sentence_indices(
                    r.response,int(cfg["seed"]),r.dataset,r.prompt_id,r.model,
                    float(cfg["p1_fraction"]),
                )
                j["idx"]=idx; j["spans"]=spans
                total_units += max(1,len(idx))
            else:
                total_units += 1
            jobs.append(j)

    if not jobs:
        con.close()
        print("[paraphrase v2 resilient] all P1/P2 rows already have non-empty text")
        return

    configured=int(cfg["api"]["paraphrase_concurrency"])
    effective=min(configured,int(cfg.get("paraphrase_retry_concurrency",4)))
    sem=asyncio.Semaphore(effective)
    max_attempts=int(cfg.get("paraphrase_generation_integrity_attempts",6))
    cap_tokens=int(cfg["paraphrase_max_tokens"])
    print(
        f"[paraphrase v2 resilient] pending row-views={len(jobs)} "
        f"target-work-units={total_units} effective_concurrency={effective} "
        f"max_tokens={cap_tokens}"
    )

    # This bar advances for each P1 target sentence (or one P2 row), so long P1
    # rows no longer make the terminal appear frozen at 0/N row-views.
    unit_bar=tqdm(total=total_units,desc="Paraphrase target work",unit="target")

    async def call_one(session,prompt,call_cfg):
        async with sem:
            return await _chat_one(session,key,call_cfg["paraphrase_model"],prompt,call_cfg)

    async def one_target(session,j,target_i,spans):
        cached=_target_get(
            con,j["row_key"],j["raw_hash"],target_i,cap_tokens
        )
        if cached is not None:
            unit_bar.update(1)
            return cached,0,{"mode":"p1_target_cache_reuse"}

        target_text=str(spans[target_i][2])
        # P1 returns only one rewritten sentence. Keep reservation proportional,
        # but never permit a per-target request above the experiment-wide cap.
        dynamic_max=max(128,3*approx_tokens(target_text)+64)
        dynamic_max=min(cap_tokens,int(dynamic_max))
        call_cfg=dict(cfg)
        call_cfg["paraphrase_max_tokens"]=dynamic_max

        last=""; final_content=""; final_api=None
        try:
            for attempt in range(1,max_attempts+1):
                feedback="" if attempt==1 else (
                    f"Return exactly one rewrite for target index {target_i}. "
                    "Use the supplied target index, not the example index."
                )
                prompt=partial_prompt(j["raw"],[target_i],spans,feedback)
                ok,content,data=await call_one(session,prompt,call_cfg)
                final_content=str(content or "")
                final_api=data
                if not ok:
                    last=str((data or {}).get("error","request failed"))
                    if "HTTP 402" in last and "in-flight" in last.lower():
                        await asyncio.sleep(min(30.0,4.0*attempt)+random.random())
                    continue

                try:
                    obj=_extract_json(content)
                    rewrites=obj.get("rewrites",[])
                    nonempty=[x for x in rewrites if str(x.get("text","")).strip()]
                    if len(nonempty)==1:
                        text=str(nonempty[0]["text"])
                        _target_put(con,j["row_key"],j["raw_hash"],target_i,text)
                        return text,attempt,data
                    got={
                        int(x["index"]):str(x["text"])
                        for x in rewrites if str(x.get("text","")).strip()
                    }
                    if target_i in got:
                        text=got[target_i]
                        _target_put(con,j["row_key"],j["raw_hash"],target_i,text)
                        return text,attempt,data
                    raise ValueError(f"expected target {target_i}, got {sorted(got)}")
                except Exception as e:
                    last=f"P1 format failure: {e}"
        finally:
            unit_bar.update(1)

        meta=dict(final_api or {})
        if final_content.strip():
            meta["final_unusable_content"]=final_content
        raise RuntimeError(json.dumps({"error":last,"api":meta},ensure_ascii=False))

    async def work(session,j):
        try:
            if j["kind"]=="P1":
                idx=j["idx"]; spans=j["spans"]
                if not idx:
                    unit_bar.update(1)
                    return {
                        **j,"ok":True,"text":str(j["raw"]),"attempt":0,
                        "selected":{"indices":[],"reason":"no_eligible_prose_sentences"},
                        "api":{"mode":"no_eligible_prose_noop","targets":0},
                    }
                got={}; attempts=[]
                for target_i in idx:
                    text,att,_=await one_target(session,j,target_i,spans)
                    got[target_i]=text; attempts.append(att)
                final=apply_sentence_rewrites(j["raw"],spans,idx,got)
                return {
                    **j,"ok":True,"text":final,"attempt":max(attempts),
                    "selected":{"indices":idx},
                    "api":{"mode":"per_sentence_independent_no_qc_resilient","targets":len(idx)},
                }

            last=""; final_api=None; final_content=""
            try:
                for attempt in range(1,max_attempts+1):
                    ok,content,data=await call_one(session,full_prompt(j["raw"],""),cfg)
                    final_api=data; final_content=str(content or "")
                    if ok and final_content.strip():
                        return {
                            **j,"ok":True,"text":final_content.strip(),"attempt":attempt,
                            "selected":None,"api":data,
                        }
                    last=str((data or {}).get("error","empty completion"))
                    if "HTTP 402" in last and "in-flight" in last.lower():
                        await asyncio.sleep(min(30.0,4.0*attempt)+random.random())
            finally:
                unit_bar.update(1)
            meta={"error":last,"final_api":final_api}
            if final_content.strip(): meta["final_unusable_content"]=final_content
            return {**j,"ok":False,"text":"","attempt":max_attempts,"selected":None,"api":meta}
        except Exception as e:
            return {
                **j,"ok":False,"text":"","attempt":max_attempts,
                "selected":None,"api":{"error":str(e)},
            }

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None),
        connector=aiohttp.TCPConnector(limit=effective*2),
        trust_env=True,
    ) as session:
        tasks=[asyncio.create_task(work(session,j)) for j in jobs]
        row_bar=tqdm(total=len(tasks),desc="Paraphrasing v2 resilient",unit="row-view")
        okn=err=0
        try:
            for fut in asyncio.as_completed(tasks):
                x=await fut
                status="accepted_no_qc" if x["ok"] else "failed_generation"
                para_put(
                    con,x["row_key"],x["kind"],x["raw_hash"],x["text"],
                    status,x["attempt"],x["selected"],
                    {"quality_filter":"none"},x["api"],
                )
                okn+=int(x["ok"]); err+=int(not x["ok"])
                row_bar.update(1); row_bar.set_postfix(ok=okn,err=err)
        finally:
            row_bar.close(); unit_bar.close(); con.close()
