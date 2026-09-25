from __future__ import annotations
import json
from pathlib import Path

import pandas as pd
import tiktoken

from exp1.api import init_cache
from exp1.common import now_iso, atomic_csv, text_hash

_ENC = None


def _enc():
    global _ENC
    if _ENC is None:
        try:
            _ENC = tiktoken.encoding_for_model("gpt-4o-mini")
        except Exception:
            _ENC = tiktoken.get_encoding("o200k_base")
    return _ENC


def token_count(text: str) -> int:
    return len(_enc().encode(str(text)))


def _json(v):
    if v is None:
        return None
    if isinstance(v, (dict, list)):
        return v
    try:
        return json.loads(str(v))
    except Exception:
        return None


def _completion_tokens(api_json):
    """Return authoritative completion_tokens when OpenRouter usage was saved."""
    obj = _json(api_json)
    if not isinstance(obj, dict):
        return None

    usage = obj.get("usage")
    if isinstance(usage, dict):
        for k in ("completion_tokens", "completionTokens"):
            if k in usage:
                try:
                    return int(usage[k])
                except Exception:
                    pass

    # Some terminal metadata nests the original API object.
    for k in ("final_api", "api", "response"):
        sub = obj.get(k)
        if isinstance(sub, dict):
            x = _completion_tokens(sub)
            if x is not None:
                return x
    return None


def _ensure_archive(con):
    con.execute("""CREATE TABLE IF NOT EXISTS paraphrases_token_cap_archive(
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
        reason TEXT NOT NULL,
        measured_tokens INTEGER,
        measurement TEXT NOT NULL
    )""")
    con.commit()


def _archive_and_queue(con, row, reason: str, measured_tokens: int, measurement: str):
    (row_key, kind, raw_hash, text, status, attempt,
     selected_json, qc_json, api_json, updated) = row

    exists = con.execute(
        """SELECT 1 FROM paraphrases_token_cap_archive
           WHERE row_key=? AND kind=? AND raw_hash=? AND original_updated=? AND reason=? LIMIT 1""",
        (row_key, kind, raw_hash, updated, reason),
    ).fetchone()
    if not exists:
        con.execute(
            """INSERT INTO paraphrases_token_cap_archive
               (row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,
                original_updated,archived_at,reason,measured_tokens,measurement)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (row_key, kind, raw_hash, text, status, int(attempt), selected_json, qc_json,
             api_json, updated, now_iso(), reason, int(measured_tokens), measurement),
        )

    # Preserve the paid old artifact above, then blank only its active slot so
    # the normal missing-only generator replaces it under the 2048-token cap.
    con.execute(
        """UPDATE paraphrases
           SET text='', status='needs_regen_token_cap_2048', updated=?
           WHERE row_key=? AND kind=? AND raw_hash=?""",
        (now_iso(), row_key, kind, raw_hash),
    )
    con.commit()


def audit_and_queue_over_cap(headline: pd.DataFrame, cfg: dict, cache_path: Path, results: Path):
    """Audit reusable P2 artifacts against the v2 2048-token ceiling.

    P1 no longer needs a legacy-length audit because every P1 row is regenerated
    from scratch under the homogeneous one-call-per-response protocol with
    max_tokens=2048. Only P2 is reused from Experiment 1, so only P2 needs to be
    checked here.

    `max_tokens=4096` in the old config is not itself grounds for regeneration:
    an old P2 is compatible if its actual completion stayed <=2048. Prefer saved
    OpenRouter usage metadata; fall back to local GPT-4o tokenization of the
    returned text when historical usage metadata is unavailable.
    """
    cap = int(cfg["paraphrase_max_tokens"])
    if cap != 2048:
        raise RuntimeError(f"token-cap audit expects paraphrase_max_tokens=2048, got {cap}")

    valid = {
        (str(r.row_key), text_hash(r.response))
        for r in headline.itertuples()
    }

    con = init_cache(cache_path)
    _ensure_archive(con)
    audit = []
    queued = 0
    exact = 0
    fallback = 0
    try:
        rows = con.execute(
            """SELECT row_key,kind,raw_hash,text,status,attempt,selected_json,qc_json,api_json,updated
               FROM paraphrases
               WHERE kind='P2' AND text IS NOT NULL AND TRIM(text)<>''"""
        ).fetchall()

        for row in rows:
            row_key, kind, raw_hash, text, status, attempt, selected_json, qc_json, api_json, updated = row
            if (str(row_key), str(raw_hash)) not in valid:
                continue

            saved = _completion_tokens(api_json)
            if saved is not None:
                measured = int(saved)
                measurement = "openrouter_usage_completion_tokens"
                exact += 1
            else:
                measured = token_count(text)
                measurement = "local_gpt4o_token_count_fallback"
                fallback += 1

            over = measured > cap
            audit.append({
                "row_key": row_key,
                "kind": "P2",
                "measured_tokens": measured,
                "measurement": measurement,
                "over_cap": over,
                "action": "queue_regeneration" if over else "keep",
            })
            if over:
                _archive_and_queue(
                    con, row, "P2_completion_over_2048", measured, measurement
                )
                queued += 1
    finally:
        con.close()

    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    atomic_csv(pd.DataFrame(audit), results / "paraphrase_2048_token_cap_audit.csv")
    summary = {
        "cap_tokens": cap,
        "scope": "reusable_P2_only; all P1 is regenerated under the 2048-capped batched protocol",
        "p2_rows_audited": len(audit),
        "queued_for_regeneration": queued,
        "p2_exact_usage_rows": exact,
        "p2_local_fallback_rows": fallback,
        "policy": "keep old 4096-capped P2 if actual completion stayed <=2048; regenerate only actual over-cap P2",
    }
    (results / "paraphrase_2048_token_cap_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("[2048 cap audit] " + json.dumps(summary, sort_keys=True))
    return summary
