from __future__ import annotations

import asyncio
import getpass
import json
import os
import random
import re
from pathlib import Path

import aiohttp
import numpy as np
from tqdm import tqdm

from exp1.api import (
    RETRYABLE,
    _prepare_embed,
    embedding_get,
    embedding_put,
    init_cache,
)
from exp1.common import now_iso

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_PARAPHRASE_MODEL = "openai/gpt-4o-mini-2024-07-18"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"


def get_openrouter_key() -> str:
    """Return the OpenRouter key without ever writing it to disk."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    key = getpass.getpass("OpenRouter API key (hidden): ").strip()
    if not key:
        raise RuntimeError(
            "OpenRouter API key is required. Export OPENROUTER_API_KEY or enter it at the hidden prompt."
        )
    os.environ["OPENROUTER_API_KEY"] = key
    return key


def _base_url(cfg: dict) -> str:
    return str(cfg.get("openrouter_base_url", DEFAULT_BASE_URL)).rstrip("/")


def _paraphrase_model(cfg: dict) -> str:
    return str(cfg.get("openrouter_paraphrase_model", DEFAULT_PARAPHRASE_MODEL))


def _embedding_model(cfg: dict) -> str:
    return str(cfg.get("openrouter_embedding_model", DEFAULT_EMBEDDING_MODEL))


def _is_p1_prompt(prompt: str) -> bool:
    s = str(prompt)
    return (
        "controlled partial editing for a scientific experiment" in s
        and "TARGETS:" in s
        and "Requested indices:" in s
    )


def _requested_indices(prompt: str):
    """Read the deterministic P1 target list embedded in the frozen prompt."""
    m = re.search(r"Requested indices:\s*(\[[^\n]*\])", str(prompt))
    if not m:
        return None
    try:
        vals = json.loads(m.group(1))
        vals = [int(x) for x in vals]
        return vals if vals else None
    except Exception:
        return None


def _p1_response_format(prompt: str):
    """Strict schema requiring exactly one rewrite for every requested target.

    We use an object keyed by target index rather than an array because JSON
    Schema can require every named property exactly once. This fixes the small
    tail where JSON mode produced syntactically valid objects that nevertheless
    omitted one or more requested targets.
    """
    indices = _requested_indices(prompt)
    if not indices:
        return {"type": "json_object"}, False
    keys = [str(i) for i in indices]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "p1_rewrites",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "rewrites": {
                        "type": "object",
                        "properties": {k: {"type": "string"} for k in keys},
                        "required": keys,
                        "additionalProperties": False,
                    }
                },
                "required": ["rewrites"],
                "additionalProperties": False,
            },
        },
    }, True


def _retry_seconds(response: aiohttp.ClientResponse, attempt: int) -> float:
    for name in ("Retry-After", "retry-after", "x-ratelimit-reset-requests"):
        raw = response.headers.get(name)
        if raw:
            try:
                return max(0.25, min(float(raw), 120.0)) + random.random()
            except Exception:
                pass
    return min(2 ** max(0, attempt - 1), 30) + random.random()


async def chat_one_openrouter(session, key: str, _legacy_model: str, prompt: str, cfg: dict):
    """OpenAI-compatible GPT-4o-mini call through OpenRouter."""
    model = _paraphrase_model(cfg)
    url = _base_url(cfg) + "/chat/completions"
    is_p1 = _is_p1_prompt(prompt)
    response_format = None
    strict_schema = False
    if is_p1:
        response_format, strict_schema = _p1_response_format(prompt)

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(cfg["paraphrase_temperature"]),
        "top_p": float(cfg["paraphrase_top_p"]),
        "max_tokens": int(cfg["paraphrase_max_tokens"]),
    }
    if response_format is not None:
        payload["response_format"] = response_format

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    last = ""
    max_retries = int(cfg["api"].get("openrouter_transport_retries", cfg["api"]["max_retries"]))
    request_timeout = int(cfg["api"].get("openrouter_timeout_seconds", cfg["api"]["timeout_seconds"]))
    for attempt in range(1, max_retries + 1):
        wait = None
        try:
            async with session.post(
                url,
                headers=headers,
                json=payload,
                timeout=request_timeout,
            ) as r:
                txt = await r.text()
                try:
                    data = json.loads(txt)
                except Exception:
                    data = {"raw": txt}

                if r.status == 200:
                    choice = (data.get("choices") or [{}])[0] or {}
                    msg = choice.get("message", {}) or {}
                    content = str(msg.get("content") or "")
                    if content.strip():
                        if isinstance(data, dict):
                            data["_fingerprint_api_provider"] = "openrouter"
                            data["_fingerprint_api_base"] = _base_url(cfg)
                            data["_fingerprint_requested_model"] = model
                            data["_fingerprint_p1_structured_output"] = bool(strict_schema)
                            data["_fingerprint_finish_reason"] = choice.get("finish_reason")
                        return True, content, data
                    last = "empty completion"
                else:
                    last = f"HTTP {r.status}: {str(data)[:800]}"
                    print(f"\n[OpenRouter paraphrase attempt failed] {last}")
                    if r.status not in RETRYABLE:
                        break
                    wait = _retry_seconds(r, attempt)
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            print(f"\n[OpenRouter paraphrase attempt failed] {last}")

        if attempt < max_retries:
            await asyncio.sleep(wait if wait is not None else min(2 ** (attempt - 1), 30) + random.random())

    return False, "", {
        "error": last,
        "_fingerprint_api_provider": "openrouter",
        "_fingerprint_api_base": _base_url(cfg),
        "_fingerprint_requested_model": model,
        "_fingerprint_p1_structured_output": bool(strict_schema),
    }


def _ensure_embedding_provenance(con):
    con.execute(
        """CREATE TABLE IF NOT EXISTS embedding_provenance(
            hash TEXT PRIMARY KEY,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            api_base TEXT NOT NULL,
            updated TEXT NOT NULL
        )"""
    )
    con.commit()


def _put_openrouter_embedding(con, h: str, v, cfg: dict):
    a = np.asarray(v, dtype=np.float32)
    expected_dim = int(cfg.get("embedding_dim", 1536))
    if a.ndim != 1 or len(a) != expected_dim:
        raise RuntimeError(f"embedding dimension mismatch for {h[:12]}: got {a.shape}, expected ({expected_dim},)")
    if not np.isfinite(a).all() or float(np.linalg.norm(a)) <= 0:
        raise RuntimeError(f"invalid embedding vector for {h[:12]}")
    embedding_put(con, h, a)
    con.execute(
        """INSERT OR REPLACE INTO embedding_provenance(hash,provider,model,api_base,updated)
           VALUES (?,?,?,?,?)""",
        (h, "openrouter", _embedding_model(cfg), _base_url(cfg), now_iso()),
    )


async def embed_texts_openrouter(texts, cfg: dict, key: str, cache_path: Path):
    """Fill only missing content-addressed embeddings through OpenRouter."""
    con = init_cache(cache_path)
    _ensure_embedding_provenance(con)
    unique = {}
    for t in texts:
        sent, h, n = _prepare_embed(t, cfg)
        if embedding_get(con, h) is None:
            unique.setdefault(h, (sent, n))
    pending = [(h, *v) for h, v in unique.items()]
    if not pending:
        con.close()
        print("[embedding OpenRouter] all requested texts already cached")
        return

    bs = int(cfg["api"]["embedding_batch_size"])
    batches = [pending[i:i + bs] for i in range(0, len(pending), bs)]
    concurrency = int(cfg["api"]["embedding_concurrency"])
    sem = asyncio.Semaphore(concurrency)
    url = _base_url(cfg) + "/embeddings"
    model = _embedding_model(cfg)
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    print(
        f"[embedding OpenRouter] missing={len(pending)} batches={len(batches)} "
        f"batch_size={bs} concurrency={concurrency} model={model}"
    )

    async def one(session, idx, batch):
        payload = {
            "model": model,
            "input": [x[1] for x in batch],
            "encoding_format": "float",
        }
        last = ""
        max_retries = int(cfg["api"]["max_retries"])
        for attempt in range(1, max_retries + 1):
            wait = None
            try:
                async with sem:
                    async with session.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=int(cfg["api"]["timeout_seconds"]),
                    ) as r:
                        txt = await r.text()
                        try:
                            data = json.loads(txt)
                        except Exception:
                            data = {"raw": txt}
                        if r.status == 200:
                            items = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
                            if len(items) != len(batch):
                                raise RuntimeError(
                                    f"expected {len(batch)} vectors got {len(items)}"
                                )
                            vecs = [x["embedding"] for x in items]
                            expected_dim = int(cfg.get("embedding_dim", 1536))
                            for v in vecs:
                                if len(v) != expected_dim:
                                    raise RuntimeError(
                                        f"OpenRouter returned embedding dimension {len(v)}; expected {expected_dim}"
                                    )
                            return idx, batch, True, vecs, ""
                        last = f"HTTP {r.status}: {str(data)[:800]}"
                        if r.status not in RETRYABLE:
                            break
                        wait = _retry_seconds(r, attempt)
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
            if attempt < max_retries:
                await asyncio.sleep(wait if wait is not None else min(2 ** (attempt - 1), 30) + random.random())
        return idx, batch, False, None, last

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None),
        connector=aiohttp.TCPConnector(limit=max(2, concurrency * 2)),
        trust_env=True,
    ) as session:
        tasks = [asyncio.create_task(one(session, i, b)) for i, b in enumerate(batches)]
        bar = tqdm(total=len(pending), desc="Embedding OpenRouter", unit="text")
        okn = err = 0
        try:
            for fut in asyncio.as_completed(tasks):
                _, batch, ok, vecs, error = await fut
                if ok:
                    for item, v in zip(batch, vecs):
                        _put_openrouter_embedding(con, item[0], v, cfg)
                    con.commit()
                    okn += len(batch)
                else:
                    for item in batch:
                        _, _, ok1, vv, er = await one(session, -1, [item])
                        if ok1:
                            _put_openrouter_embedding(con, item[0], vv[0], cfg)
                            con.commit()
                            okn += 1
                        else:
                            err += 1
                            print(f"\n[embedding OpenRouter error] {item[0][:12]} {er}")
                bar.update(len(batch))
                bar.set_postfix(ok=okn, err=err)
        finally:
            bar.close()
            con.close()

    if err:
        raise RuntimeError(f"OpenRouter embedding phase finished with {err} unrepaired missing embeddings")
