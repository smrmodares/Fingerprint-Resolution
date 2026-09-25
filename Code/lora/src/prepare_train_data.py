from __future__ import annotations

import argparse
import json
import os
import sys
from datasets import load_dataset
from tqdm import tqdm

from common import ensure_dir, load_config, load_eval_prompts, normalize_ws, project_root, stable_seed, train_data_file

MATH_CONFIGS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


def norm_key(s: str) -> str:
    return normalize_ws(s).lower()


def gsm8k_rows(seed: int):
    ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=7473)
    for ex in ds:
        q = normalize_ws(ex.get("question", ""))
        a = str(ex.get("answer", "")).strip()
        if len(q) >= 20 and len(a) >= 10:
            yield {
                "prompt": q,
                "response": a,
                "source_dataset": "openai/gsm8k",
                "adaptation_dataset": "gsm8k",
            }


def math_rows(seed: int):
    # Round-robin across all seven MATH subject configurations so the LoRA
    # update is not dominated by one mathematical subdomain.
    streams = []
    for i, name in enumerate(MATH_CONFIGS):
        ds = load_dataset("EleutherAI/hendrycks_math", name, split="train", streaming=True)
        ds = ds.shuffle(seed=seed + 101 * i, buffer_size=2000)
        streams.append((name, iter(ds)))

    active = list(streams)
    while active:
        nxt = []
        for name, it in active:
            try:
                ex = next(it)
            except StopIteration:
                continue
            q = normalize_ws(ex.get("problem", ""))
            a = str(ex.get("solution", "")).strip()
            if len(q) >= 20 and len(a) >= 10:
                yield {
                    "prompt": q,
                    "response": a,
                    "source_dataset": "EleutherAI/hendrycks_math",
                    "source_config": name,
                    "adaptation_dataset": "math",
                }
            nxt.append((name, it))
        active = nxt


GENERATORS = {"gsm8k": gsm8k_rows, "math": math_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()

    root = project_root()
    cfg = load_config()
    run_dir = ensure_dir(args.run_dir)
    out_dir = ensure_dir(run_dir / "train_data")

    evals = load_eval_prompts(root, cfg)
    eval_keys = {norm_key(x) for df in evals.values() for x in df["__prompt_text"].astype(str)}

    target = int(cfg["training"]["max_examples_per_direction"])
    raw_target = target * 2

    # Only these two reasoning datasets are active. Old summarization/dialogue
    # caches may remain on disk but are deliberately ignored.
    for adaptation_dataset in ["gsm8k", "math"]:
        genfn = GENERATORS[adaptation_dataset]
        out_path = out_dir / train_data_file(cfg, adaptation_dataset)
        if out_path.exists():
            with open(out_path, "r", encoding="utf-8") as f:
                existing = sum(1 for _ in f)
            if existing >= target:
                print(f"[reuse] {adaptation_dataset}: {existing} cached rows -> {out_path}")
                continue

        rows, seen = [], set()
        seed = stable_seed("train_data", adaptation_dataset, base=cfg["seed"])
        print(f"Preparing {adaptation_dataset} reasoning subset...")
        for ex in tqdm(genfn(seed), total=raw_target):
            key = norm_key(ex["prompt"])
            if key in eval_keys or key in seen:
                continue
            seen.add(key)
            rows.append(ex)
            if len(rows) >= raw_target:
                break
        if len(rows) < target:
            raise RuntimeError(f"Only {len(rows)} usable {adaptation_dataset} rows; need {target}")

        with open(out_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(f"Saved {len(rows)} candidates -> {out_path}")

    print("Reasoning training-data preparation complete.")


if __name__ == "__main__":
    main()
    # Work around the server's datasets/PyArrow finalizer crash after successful
    # streaming. All JSONL files are already closed and fsynced here.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
