from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm

from common import (
    adapter_dir_name,
    append_jsonl,
    apply_chat_template,
    ensure_dir,
    get_hf_token,
    get_model_directions,
    is_qwen3,
    load_config,
    load_eval_prompts,
    load_fp16_base,
    read_jsonl,
    set_lora_strength,
    stable_seed,
    task_key,
    word_count,
    write_json,
)


def render_chat(tokenizer, prompt: str, model_id: str) -> str:
    return apply_chat_template(
        tokenizer,
        [{"role": "user", "content": prompt}],
        model_id,
        add_generation_prompt=True,
        tokenize=False,
    )


def nonempty_thinking(raw_text: str) -> bool:
    m = re.search(r"<think>(.*?)(?:</think>|$)", str(raw_text), flags=re.I | re.S)
    return bool(m and m.group(1).strip())


def sanity_check_scaling(model, tok, prompt: str, model_id: str) -> dict:
    rendered = render_chat(tok, prompt, model_id)
    enc = tok(rendered, return_tensors="pt").to("cuda")
    with torch.no_grad():
        with model.disable_adapter():
            base = model(**enc, use_cache=False).logits[:, -1, :].float()
        set_lora_strength(model, 0.0)
        zero = model(**enc, use_cache=False).logits[:, -1, :].float()
        set_lora_strength(model, 1.0)
        one = model(**enc, use_cache=False).logits[:, -1, :].float()
    zero_diff = float((base - zero).abs().max().item())
    one_diff = float((base - one).abs().max().item())
    if zero_diff > 2e-4:
        raise RuntimeError(f"LoRA strength=0 sanity check failed: max logit diff={zero_diff}")
    if one_diff <= 1e-7:
        raise RuntimeError("LoRA strength=1 appears identical to base; adapter may not be loaded/trained")
    return {
        "strength0_vs_disabled_max_logit_diff": zero_diff,
        "strength1_vs_base_max_logit_diff": one_diff,
    }


def generate_batch(model, tok, model_id: str, prompts, gen_cfg, seed: int):
    texts = [render_chat(tok, p, model_id) for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=False).to("cuda")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        out = model.generate(
            **enc,
            do_sample=True,
            temperature=float(gen_cfg["temperature"]),
            top_p=float(gen_cfg["top_p"]),
            max_new_tokens=int(gen_cfg["max_new_tokens"]),
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            use_cache=True,
        )
    gen = out[:, enc["input_ids"].shape[1]:]
    raw = tok.batch_decode(gen, skip_special_tokens=False)
    clean = tok.batch_decode(gen, skip_special_tokens=True)
    if is_qwen3(model_id):
        for r in raw:
            if nonempty_thinking(r):
                raise RuntimeError("Qwen3 emitted non-empty <think> content despite enable_thinking=False")
    return [str(x).strip() for x in clean]


def generate_batch_oom_safe(model, tok, model_id: str, prompts, gen_cfg, seed: int):
    """Generate a batch, halving only on CUDA OOM.

    The configured batch size is a throughput setting, not a scientific
    generation parameter. Successful prior rows remain valid and are reused.
    """
    try:
        return generate_batch(model, tok, model_id, prompts, gen_cfg, seed)
    except torch.OutOfMemoryError:
        if len(prompts) <= 1:
            raise
        torch.cuda.empty_cache()
        mid = len(prompts) // 2
        print(f"[OOM fallback] batch {len(prompts)} -> {mid}+{len(prompts)-mid}", flush=True)
        left = generate_batch_oom_safe(model, tok, model_id, prompts[:mid], gen_cfg, seed)
        right_seed = stable_seed("oom_split", seed, mid, base=seed)
        right = generate_batch_oom_safe(model, tok, model_id, prompts[mid:], gen_cfg, right_seed)
        return left + right


def recover_exported_successes(root: Path, ckpt_path: Path, cfg) -> int:
    """Recover already-exported reasoning-only rows into the resumable checkpoint.

    This is useful if CSVs survived but the JSONL checkpoint was moved or
    partially lost. Only GSM8K/MATH rows with the frozen generation settings
    are accepted; legacy summarization/dialogue files are ignored.
    """
    out_root = root.parents[1] / "Data" / "lora_controlled_outputs"
    if not out_root.exists():
        return 0

    existing = {r.get("task_id") for r in read_jsonl(ckpt_path)}
    gen_cfg = cfg["generation"]
    active_families = set(cfg["models"])
    active_datasets = {"gsm8k", "math"}
    copied = 0

    for path in sorted(out_root.glob("D*/*.csv")):
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        required = {
            "family", "adaptation_dataset", "adapter_strength", "dataset",
            "__prompt_id", "response", "temperature", "top_p", "max_new_tokens"
        }
        if not required.issubset(df.columns):
            continue
        for _, row in df.iterrows():
            family = str(row["family"])
            adaptation_dataset = str(row["adaptation_dataset"])
            if family not in active_families or adaptation_dataset not in active_datasets:
                continue
            response = str(row.get("response", "")).strip()
            if not response or response.lower() == "nan":
                continue
            try:
                if float(row["temperature"]) != float(gen_cfg["temperature"]):
                    continue
                if float(row["top_p"]) != float(gen_cfg["top_p"]):
                    continue
                if int(row["max_new_tokens"]) != int(gen_cfg["max_new_tokens"]):
                    continue
                strength = float(row["adapter_strength"])
                rep = int(row.get("replicate", 1))
            except Exception:
                continue

            ds = str(row["dataset"])
            pid = str(row["__prompt_id"])
            tid = task_key(family, adaptation_dataset, strength, ds, pid, rep)
            if tid in existing:
                continue

            rec = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
            rec.update({
                "task_id": tid,
                "status": "ok",
                "direction": adaptation_dataset,
                "adaptation_task": "reasoning",
                "adaptation_dataset": adaptation_dataset,
                "recovered_from_export_csv": True,
            })
            append_jsonl(ckpt_path, rec)
            existing.add(tid)
            copied += 1

    if copied:
        print(f"[reuse] recovered {copied:,} successes from exported reasoning-only CSVs")
    return copied


def expected_trajectory_ids(family, adaptation_dataset, evals, strengths, reps):
    ids = []
    for ds, df in evals.items():
        for strength in strengths:
            for rep in range(1, reps + 1):
                ids.extend(
                    task_key(family, adaptation_dataset, strength, ds, str(pid), rep)
                    for pid in df["__prompt_id"].astype(str)
                )
    return ids


def materialize_math_base_reuse(ckpt_path, latest, successful, family, evals, reps):
    """Create MATH s=0 records from the identical GSM8K/base-model samples."""
    copied = 0
    for ds, df in evals.items():
        for rep in range(1, reps + 1):
            for _, row in df.iterrows():
                pid = str(row["__prompt_id"])
                dst_tid = task_key(family, "math", 0.0, ds, pid, rep)
                if dst_tid in successful:
                    continue
                src_tid = task_key(family, "gsm8k", 0.0, ds, pid, rep)
                src = latest.get(src_tid)
                if not src or src.get("status") != "ok" or not str(src.get("response", "")).strip():
                    continue
                rec = dict(src)
                rec.update({
                    "task_id": dst_tid,
                    "direction": "math",
                    "adaptation_task": "reasoning",
                    "adaptation_dataset": "math",
                    "reused_base_from": "gsm8k",
                })
                append_jsonl(ckpt_path, rec)
                latest[dst_tid] = rec
                successful.add(dst_tid)
                copied += 1
    if copied:
        print(f"[reuse] materialized {copied:,} MATH strength=0 rows from GSM8K/base samples")
    return copied


def migrate_old_gsm8k_successes(run_dir: Path, ckpt_path: Path, cfg) -> int:
    """Reuse any valid GSM8K generations produced before the reasoning-only revision.

    Old summarization/dialogue records are never copied into the new checkpoint.
    """
    old_path = run_dir / "raw" / "generations.jsonl"
    if not old_path.exists():
        return 0
    existing = {r.get("task_id") for r in read_jsonl(ckpt_path)}
    gen_cfg = cfg["generation"]
    copied = 0
    allowed_families = set(cfg["models"])
    for r in read_jsonl(old_path):
        if r.get("status") != "ok" or not str(r.get("response", "")).strip():
            continue
        if r.get("direction") != "reasoning":
            continue
        if r.get("family") not in allowed_families:
            continue
        if float(r.get("temperature", -1)) != float(gen_cfg["temperature"]):
            continue
        if float(r.get("top_p", -1)) != float(gen_cfg["top_p"]):
            continue
        if int(r.get("max_new_tokens", -1)) != int(gen_cfg["max_new_tokens"]):
            continue
        family = str(r["family"])
        strength = float(r["adapter_strength"])
        ds = str(r["dataset"])
        pid = str(r["__prompt_id"])
        rep = int(r.get("replicate", 1))
        tid = task_key(family, "gsm8k", strength, ds, pid, rep)
        if tid in existing:
            continue
        nr = dict(r)
        nr.update({
            "task_id": tid,
            "direction": "gsm8k",
            "adaptation_task": "reasoning",
            "adaptation_dataset": "gsm8k",
            "reused_from_legacy_reasoning_checkpoint": True,
        })
        append_jsonl(ckpt_path, nr)
        existing.add(tid)
        copied += 1
    if copied:
        print(f"[reuse] migrated {copied:,} prior GSM8K generation successes")
    return copied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config()
    run_dir = ensure_dir(args.run_dir)
    ckpt_path = run_dir / "raw" / cfg["output"]["checkpoint_file"]
    migrate_old_gsm8k_successes(run_dir, ckpt_path, cfg)
    recover_exported_successes(root, ckpt_path, cfg)

    latest = {r.get("task_id"): r for r in read_jsonl(ckpt_path)}
    successful = {
        k for k, r in latest.items()
        if k and r.get("status") == "ok" and str(r.get("response", "")).strip()
    }

    evals = load_eval_prompts(root, cfg)
    token = get_hf_token()
    gen_cfg = cfg["generation"]
    strengths = [float(x) for x in cfg["adapter_strengths"]]
    batch_size = int(gen_cfg["batch_size"])
    trajectories = get_model_directions(cfg)
    reps = int(gen_cfg["replicates"])

    total_planned = sum(
        len(df) * len(strengths) * reps
        for _, _, _ in trajectories
        for df in evals.values()
    )
    print(f"Planned reasoning-only output records: {total_planned:,}; existing successes: {len(successful):,}")
    print("Active adaptation datasets: GSM8K + MATH only")
    print("Generation settings:", {k: gen_cfg[k] for k in ["temperature", "top_p", "max_new_tokens", "replicates", "batch_size"]})
    print("Sampling policy: stochastic draws are not treated as paired across LoRA variants")

    # MATH at strength 0 is exactly the unadapted base model, so populate those
    # rows from the already-generated GSM8K/base samples before deciding whether
    # any trajectory needs a model load.
    for family in cfg["models"]:
        materialize_math_base_reuse(ckpt_path, latest, successful, family, evals, reps)

    sanity_path = run_dir / "reasoning_only_v2_scaling_sanity.json"
    if sanity_path.exists():
        try:
            with open(sanity_path, "r", encoding="utf-8") as f:
                sanity_all = json.load(f)
        except Exception:
            sanity_all = {}
    else:
        sanity_all = {}

    for family, model_id, adaptation_dataset in trajectories:
        expected_ids = expected_trajectory_ids(
            family, adaptation_dataset, evals, strengths, reps
        )
        missing_ids = [tid for tid in expected_ids if tid not in successful]
        if not missing_ids:
            print(
                f"[skip complete trajectory] {family}/{adaptation_dataset}: "
                f"{len(expected_ids):,}/{len(expected_ids):,} rows already cached"
            )
            continue
        print(
            f"[resume trajectory] {family}/{adaptation_dataset}: "
            f"{len(expected_ids)-len(missing_ids):,}/{len(expected_ids):,} cached; "
            f"{len(missing_ids):,} missing"
        )
        dirname = adapter_dir_name(cfg, adaptation_dataset)
        adapter_dir = run_dir / "adapters" / family / dirname
        if not (adapter_dir / "adapter_config.json").exists():
            raise RuntimeError(f"Missing adapter: {adapter_dir}")

        print(f"\n=== Loading {family}/{adaptation_dataset}: {model_id} ===")
        base, tok = load_fp16_base(model_id, token=token, training=False)
        tok.padding_side = "left"
        model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
        model.eval()

        first_prompt = next(iter(evals.values())).iloc[0]["__prompt_text"]
        sanity = sanity_check_scaling(model, tok, first_prompt, model_id)
        sanity_all[f"{family}/{adaptation_dataset}"] = sanity
        print("Scaling sanity:", sanity)

        for strength in strengths:
            set_lora_strength(model, strength)
            print(f"-- {adaptation_dataset} strength={strength:g}")
            for ds, df0 in evals.items():
                df = df0.sort_values("__prompt_id").reset_index(drop=True)
                for rep in range(1, reps + 1):
                    for b0 in tqdm(range(0, len(df), batch_size), desc=f"{ds}/{adaptation_dataset}/s{strength:g}"):
                        chunk = df.iloc[b0:b0 + batch_size]
                        keys = [
                            task_key(family, adaptation_dataset, strength, ds, pid, rep)
                            for pid in chunk["__prompt_id"]
                        ]

                        # The base model is common to both reasoning datasets.
                        # For MATH s=0, reuse the already-generated GSM8K s=0
                        # sample rather than spending another identical forward pass.
                        if adaptation_dataset == "math" and strength == 0.0:
                            for (_, row), tid in zip(chunk.iterrows(), keys):
                                if tid in successful:
                                    continue
                                base_tid = task_key(family, "gsm8k", 0.0, ds, str(row["__prompt_id"]), rep)
                                src = latest.get(base_tid)
                                if src and src.get("status") == "ok" and str(src.get("response", "")).strip():
                                    rec = dict(src)
                                    rec.update({
                                        "task_id": tid,
                                        "direction": "math",
                                        "adaptation_task": "reasoning",
                                        "adaptation_dataset": "math",
                                        "reused_base_from": "gsm8k",
                                    })
                                    append_jsonl(ckpt_path, rec)
                                    latest[tid] = rec
                                    successful.add(tid)

                        if all(k in successful for k in keys):
                            continue

                        seed = stable_seed("gen", family, ds, rep, b0, base=cfg["seed"])
                        try:
                            outputs = generate_batch_oom_safe(
                                model, tok, model_id,
                                chunk["__prompt_text"].tolist(),
                                gen_cfg, seed,
                            )
                            for (_, row), tid, text in zip(chunk.iterrows(), keys, outputs):
                                if tid in successful:
                                    continue
                                rec = {
                                    "task_id": tid,
                                    "status": "ok" if text else "failed",
                                    "family": family,
                                    "base_model_id": model_id,
                                    "direction": adaptation_dataset,
                                    "adaptation_task": "reasoning",
                                    "adaptation_dataset": adaptation_dataset,
                                    "adapter_strength": strength,
                                    "dataset": ds,
                                    "__prompt_id": str(row["__prompt_id"]),
                                    "__prompt_text": str(row["__prompt_text"]),
                                    "task_category": row.get("task_category", ""),
                                    "replicate": rep,
                                    "seed": seed,
                                    "response": text,
                                    "word_count": word_count(text),
                                    "temperature": gen_cfg["temperature"],
                                    "top_p": gen_cfg["top_p"],
                                    "max_new_tokens": gen_cfg["max_new_tokens"],
                                    "qwen_thinking_disabled": bool(is_qwen3(model_id)),
                                }
                                append_jsonl(ckpt_path, rec)
                                latest[tid] = rec
                                if rec["status"] == "ok":
                                    successful.add(tid)
                        except Exception as e:
                            for (_, row), tid in zip(chunk.iterrows(), keys):
                                if tid in successful:
                                    continue
                                rec = {
                                    "task_id": tid,
                                    "status": "failed",
                                    "family": family,
                                    "base_model_id": model_id,
                                    "direction": adaptation_dataset,
                                    "adaptation_task": "reasoning",
                                    "adaptation_dataset": adaptation_dataset,
                                    "adapter_strength": strength,
                                    "dataset": ds,
                                    "__prompt_id": str(row["__prompt_id"]),
                                    "replicate": rep,
                                    "error": repr(e),
                                }
                                append_jsonl(ckpt_path, rec)
                                latest[tid] = rec
                            print("Generation batch failed:", repr(e))
                            torch.cuda.empty_cache()

        del model, base, tok
        gc.collect()
        torch.cuda.empty_cache()

    write_json(run_dir / "reasoning_only_v2_scaling_sanity.json", sanity_all)
    latest = {r.get("task_id"): r for r in read_jsonl(ckpt_path)}
    ok = [
        r for r in latest.values()
        if r.get("status") == "ok" and str(r.get("response", "")).strip()
    ]
    final_df = pd.DataFrame(ok)
    final_path = run_dir / cfg["output"]["summary_file"]
    final_df.to_csv(final_path, index=False)
    missing = total_planned - len(ok)
    print(f"Generation status: {len(ok):,}/{total_planned:,} successful; missing={missing:,}")
    if missing:
        raise SystemExit(2)

    base0 = final_df[final_df["adapter_strength"].astype(float) == 0.0]
    nunique = base0.groupby(["family", "dataset", "__prompt_id", "replicate"])["response"].nunique()
    bad = nunique[nunique != 1]
    if len(bad):
        raise RuntimeError(f"strength=0 baseline differs between GSM8K/MATH paths for {len(bad)} prompt blocks")
    print("strength=0 cross-dataset identity check: PASS")


if __name__ == "__main__":
    main()
