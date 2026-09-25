#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CONFIG_PATH = HERE / "config.json"
OUTPUT_ROOT = REPO_ROOT / "Data" / "teacher_student_outputs"
LOG_ROOT = HERE / "logs"
ZIP_ROOT = HERE / "result_zips"

BASE_WRAPPER = (
    "Below is an instruction. Write a helpful response that appropriately completes the request.\n\n"
    "### Instruction:\n{prompt}\n\n### Response:\n"
)

STRING_COLUMNS = [
    "response",
    "model_id",
    "distillation_family",
    "distillation_role",
    "generation_status",
    "generation_error",
    "generated_at_utc",
]


class FatalCudaAssert(RuntimeError):
    """CUDA device-side asserts poison the process; a fresh process is required."""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_name(model_id: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in model_id.replace("/", "__"))


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def append_csv_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text())


def auth_kwargs() -> dict[str, str]:
    token = os.environ.get("HF_TOKEN")
    return {"token": token} if token else {}


def gpu_summary() -> str:
    if not torch.cuda.is_available():
        return "CUDA unavailable"
    p = torch.cuda.get_device_properties(0)
    return (
        f"GPU={p.name}; cc={p.major}.{p.minor}; VRAM={p.total_memory / 2**30:.1f}GiB; "
        f"torch={torch.__version__}; cuda={torch.version.cuda}"
    )


def preflight_access(ids: list[str]) -> bool:
    print("\n=== Hugging Face access preflight ===")
    ok = True
    for mid in ids:
        try:
            hf_hub_download(repo_id=mid, filename="config.json", **auth_kwargs())
            print("OK  ", mid)
        except Exception as exc:
            ok = False
            print("FAIL", mid, ":", type(exc).__name__, exc)
    return ok


def read_dataset(name: str, spec: dict[str, Any]) -> pd.DataFrame:
    path = REPO_ROOT / spec["path"]
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    prompt_col = spec["prompt_column"]
    if prompt_col not in df.columns:
        raise KeyError(f"{name}: {prompt_col} missing")
    if len(df) != 200:
        raise ValueError(f"{name}: expected 200 prompts, got {len(df)}")
    if df[prompt_col].fillna("").astype(str).str.strip().eq("").any():
        raise ValueError(f"{name}: blank prompt")
    return df


@dataclass
class Loaded:
    model: Any
    tokenizer: Any
    device: torch.device


def load_model(spec: dict[str, Any]) -> Loaded:
    mid = spec["id"]
    tok = AutoTokenizer.from_pretrained(mid, use_fast=True, **auth_kwargs())
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    common: dict[str, Any] = {
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        **auth_kwargs(),
    }

    if spec.get("quantization") == "8bit":
        common["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        common["dtype"] = torch.float32 if spec.get("family") == "gemma2_distillation" else torch.float16
    else:
        common["dtype"] = torch.float16

    try:
        model = AutoModelForCausalLM.from_pretrained(mid, attn_implementation="sdpa", **common)
    except Exception as first:
        print(f"[loader] SDPA failed for {mid}; retrying eager: {first!r}")
        model = AutoModelForCausalLM.from_pretrained(mid, attn_implementation="eager", **common)

    model.eval()
    device = next(model.parameters()).device
    dm = getattr(model, "hf_device_map", None)
    print(f"Loaded {mid}; first_device={device}; device_map={dm}; model_dtype={getattr(model, 'dtype', 'unknown')}")
    if dm and any(str(v).lower() in {"cpu", "disk"} for v in dm.values()):
        print("WARNING: CPU/disk offload detected; generation can be slow.")
    return Loaded(model, tok, device)


def render_prompt(tok: Any, prompt: str, mode: str) -> str:
    if mode == "base_instruction_wrapper":
        return BASE_WRAPPER.format(prompt=prompt)
    if mode == "chat_template":
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    raise ValueError(mode)


def is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in text or "cuda oom" in text


def is_fatal_cuda_assert(exc: BaseException) -> bool:
    text = str(exc).lower()
    needles = (
        "device-side assert",
        "cuda_error_assert",
        "cuda error: device-side assert",
        "probability tensor contains either",
        "sticky error detected",
        "returning 710",
    )
    return any(x in text for x in needles)


def batch_seed(base: int, mid: str, ds: str, rows: list[int]) -> int:
    payload = f"{base}|{mid}|{ds}|" + ",".join(map(str, rows))
    return int(hashlib.sha256(payload.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def generate_batch(ld: Loaded, rendered: list[str], cfg: dict[str, Any], seed: int):
    tok, model = ld.tokenizer, ld.model
    x = tok(rendered, return_tensors="pt", padding=True, truncation=True, max_length=4096)
    x = {k: v.to(ld.device) for k, v in x.items()}
    input_width = x["input_ids"].shape[1]

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **x,
            do_sample=True,
            temperature=float(cfg["temperature"]),
            top_p=float(cfg["top_p"]),
            max_new_tokens=int(cfg["max_new_tokens"]),
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    responses, token_counts = [], []
    for seq in out:
        ids = seq[input_width:]
        token_counts.append(int(ids.numel()))
        responses.append(tok.decode(ids, skip_special_tokens=True).strip())
    return responses, token_counts, elapsed


def init_output(src: pd.DataFrame, ms: dict[str, Any]) -> pd.DataFrame:
    out = src.copy()
    defaults = {
        "response": "",
        "model_id": ms["id"],
        "distillation_family": ms["family"],
        "distillation_role": ms["role"],
        "generation_status": "pending",
        "generation_error": "",
        "generation_seed": pd.NA,
        "completion_tokens": pd.NA,
        "elapsed_seconds": pd.NA,
        "generated_at_utc": "",
    }
    for col, value in defaults.items():
        if col not in out.columns:
            out[col] = value
    for col in STRING_COLUMNS:
        out[col] = out[col].astype("object")
    return out


def load_or_init(src: pd.DataFrame, ds: str, ms: dict[str, Any]):
    path = OUTPUT_ROOT / ds / f'{ds}__{safe_name(ms["id"])}.csv'
    if path.exists():
        out = pd.read_csv(path, encoding="utf-8-sig")
        if len(out) != len(src):
            raise ValueError(f"row mismatch: {path}")
        template = init_output(src, ms)
        for col in template.columns:
            if col not in out.columns:
                out[col] = template[col]
        for col in STRING_COLUMNS:
            out[col] = out[col].astype("object")
        return out, path
    return init_output(src, ms), path


def complete(value: Any) -> bool:
    return pd.notna(value) and str(value).strip() != ""


def process_dataset(ld: Loaded, ms: dict[str, Any], ds: str, src: pd.DataFrame, cfg: dict[str, Any]) -> None:
    prompt_col = cfg["datasets"][ds]["prompt_column"]
    out, path = load_or_init(src, ds, ms)
    pending = [i for i in range(len(out)) if not complete(out.at[i, "response"])]
    if not pending:
        print(f'[{ms["id"]}] {ds}: complete')
        return

    bs = min(max(1, int(ms.get("max_batch", 1))), len(pending))
    bar = tqdm(total=len(pending), desc=f'{ms["id"].split("/")[-1]} {ds}', unit="resp")
    pos = 0

    while pos < len(pending):
        rows = pending[pos : pos + bs]
        prompts = [str(src.at[i, prompt_col]) for i in rows]
        rendered = [render_prompt(ld.tokenizer, q, ms["prompt_mode"]) for q in prompts]
        seed = batch_seed(int(cfg["base_seed"]), ms["id"], ds, rows)

        try:
            responses, ntoks, elapsed = generate_batch(ld, rendered, cfg, seed)
            per = elapsed / max(1, len(rows))
            for i, response, n in zip(rows, responses, ntoks):
                if not response:
                    raise RuntimeError(f"blank response row {i}")
                out.at[i, "response"] = response
                out.at[i, "model_id"] = ms["id"]
                out.at[i, "distillation_family"] = ms["family"]
                out.at[i, "distillation_role"] = ms["role"]
                out.at[i, "generation_status"] = "success"
                out.at[i, "generation_error"] = ""
                out.at[i, "generation_seed"] = seed
                out.at[i, "completion_tokens"] = n
                out.at[i, "elapsed_seconds"] = per
                out.at[i, "generated_at_utc"] = now_iso()

            atomic_write_csv(out, path)
            append_csv_row(
                LOG_ROOT / "batch_runtime.csv",
                {
                    "timestamp_utc": now_iso(),
                    "model_id": ms["id"],
                    "dataset": ds,
                    "batch_size": len(rows),
                    "elapsed_seconds": elapsed,
                    "completion_tokens": sum(ntoks),
                    "effective_tokens_per_second": sum(ntoks) / max(elapsed, 1e-9),
                    "status": "success",
                    "error": "",
                },
            )
            pos += len(rows)
            bar.update(len(rows))
            bar.set_postfix(bs=bs, tok_s=f"{sum(ntoks) / max(elapsed, 1e-9):.1f}")

        except Exception as exc:
            if is_fatal_cuda_assert(exc):
                atomic_write_csv(out, path)
                append_csv_row(
                    LOG_ROOT / "generation_failures.csv",
                    {
                        "timestamp_utc": now_iso(),
                        "model_id": ms["id"],
                        "dataset": ds,
                        "row_index": ",".join(map(str, rows)),
                        "error": repr(exc)[:4000],
                        "fatal_cuda_assert": True,
                    },
                )
                bar.close()
                raise FatalCudaAssert(
                    f"CUDA device-side assert while generating {ms['id']} {ds} rows {rows}; "
                    "the CUDA context is poisoned and this process must restart."
                ) from exc

            if is_oom(exc) and bs > 1:
                new_bs = max(1, bs // 2)
                append_csv_row(
                    LOG_ROOT / "batch_runtime.csv",
                    {
                        "timestamp_utc": now_iso(),
                        "model_id": ms["id"],
                        "dataset": ds,
                        "batch_size": bs,
                        "elapsed_seconds": "",
                        "completion_tokens": "",
                        "effective_tokens_per_second": "",
                        "status": "oom_reduce",
                        "error": repr(exc)[:1000],
                    },
                )
                print(f'\n[OOM] {ms["id"]} {ds}: {bs}->{new_bs}')
                bs = new_bs
                torch.cuda.empty_cache()
                continue

            if bs > 1:
                print(f'\n[batch failure] {ms["id"]} {ds} bs={bs}: {exc!r}; ->1')
                bs = 1
                continue

            i = rows[0]
            out.at[i, "generation_status"] = "failed"
            out.at[i, "generation_error"] = f"{type(exc).__name__}: {exc}"[:2000]
            atomic_write_csv(out, path)
            append_csv_row(
                LOG_ROOT / "generation_failures.csv",
                {
                    "timestamp_utc": now_iso(),
                    "model_id": ms["id"],
                    "dataset": ds,
                    "row_index": i,
                    "error": repr(exc)[:4000],
                    "fatal_cuda_assert": False,
                },
            )
            pos += 1
            bar.update(1)

    bar.close()


def summary(cfg: dict[str, Any]):
    rows = []
    all_complete = True
    for ms in cfg["models"]:
        rec = {"model_id": ms["id"], "family": ms["family"], "role": ms["role"]}
        total = 0
        for ds in cfg["datasets"]:
            path = OUTPUT_ROOT / ds / f'{ds}__{safe_name(ms["id"])}.csv'
            n = 0
            if path.exists():
                x = pd.read_csv(path)
                if "response" in x:
                    n = int(x["response"].fillna("").astype(str).str.strip().ne("").sum())
            rec[ds] = n
            total += n
        rec["total"] = total
        rec["expected"] = 800
        rec["status"] = "COMPLETE" if total == 800 else ("NO_OUTPUT" if total == 0 else "PARTIAL")
        all_complete &= total == 800
        rows.append(rec)
    return pd.DataFrame(rows), all_complete


def make_zip(cfg: dict[str, Any]) -> Path:
    ZIP_ROOT.mkdir(parents=True, exist_ok=True)
    s, complete_all = summary(cfg)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    s.to_csv(LOG_ROOT / "completion_summary.csv", index=False)
    label = "COMPLETE" if complete_all else "PARTIAL"
    out = ZIP_ROOT / f"DISTILLATION_D1_D4_OUTPUTS_{label}.zip"
    tmp = out.with_suffix(".zip.tmp")
    if tmp.exists():
        tmp.unlink()

    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root in [OUTPUT_ROOT, LOG_ROOT]:
            if root.exists():
                for p in root.rglob("*"):
                    if p.is_file():
                        zf.write(p, p.relative_to(REPO_ROOT))
        for p in [CONFIG_PATH, HERE / "README.md"]:
            if p.exists():
                zf.write(p, p.relative_to(HERE))

    with zipfile.ZipFile(tmp) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"ZIP integrity failure: {bad}")
    os.replace(tmp, out)
    shutil.copy2(out, ZIP_ROOT / "DISTILLATION_D1_D4_OUTPUTS_LATEST.zip")
    print("\nResults ZIP:", out)
    return out


def print_summary(cfg: dict[str, Any]) -> bool:
    s, complete_all = summary(cfg)
    print("\n=== Completion summary ===")
    print(s.to_string(index=False))
    if not complete_all:
        print("\nSome outputs are missing. Re-run; completed rows are skipped.")
    return complete_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--datasets", nargs="*", choices=["D1", "D2", "D3", "D4"])
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    models = [m for m in cfg["models"] if args.models is None or m["id"] in set(args.models)]
    datasets = list(cfg["datasets"]) if args.datasets is None else args.datasets

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    print(gpu_summary())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    if not args.skip_preflight:
        ok = preflight_access([m["id"] for m in models])
        if args.preflight_only:
            sys.exit(0 if ok else 2)
        if not ok:
            print("WARNING: some access checks failed; model failures will be logged.")

    data = {d: read_dataset(d, cfg["datasets"][d]) for d in datasets}

    for ms in models:
        print(f'\n=== Loading {ms["id"]} ===')
        loaded = None
        fatal_cuda = False
        try:
            loaded = load_model(ms)
            for ds in datasets:
                process_dataset(loaded, ms, ds, data[ds], cfg)
        except FatalCudaAssert as exc:
            fatal_cuda = True
            with (LOG_ROOT / "model_load_failures.log").open("a") as f:
                f.write(f'\n[{now_iso()}] {ms["id"]} FATAL_CUDA_ASSERT\n{traceback.format_exc()}\n')
            print("\nFATAL CUDA ASSERT:", exc)
            print("Saved responses are intact. This Python process must be restarted before any more CUDA work.")
        except Exception as exc:
            with (LOG_ROOT / "model_load_failures.log").open("a") as f:
                f.write(f'\n[{now_iso()}] {ms["id"]}\n{traceback.format_exc()}\n')
            print("MODEL FAILED:", ms["id"], type(exc).__name__, exc)
        finally:
            if not fatal_cuda:
                if loaded is not None:
                    del loaded
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except Exception as cleanup_exc:
                    print("CUDA cleanup warning:", repr(cleanup_exc))

        if fatal_cuda:
            make_zip(cfg)
            print_summary(cfg)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(86)

    make_zip(cfg)
    print_summary(cfg)


if __name__ == "__main__":
    main()
