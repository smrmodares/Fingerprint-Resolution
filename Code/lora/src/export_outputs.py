from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

from common import ensure_dir, load_config, project_root, read_jsonl, variant_slug, write_json


def atomic_csv(df: pd.DataFrame, path: Path):
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, quoting=csv.QUOTE_ALL, quotechar='"', doublequote=True, escapechar='\\', lineterminator='\n')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()

    cfg = load_config()
    run_dir = Path(args.run_dir)
    ckpt = run_dir / "raw" / cfg["output"]["checkpoint_file"]
    latest = {r.get("task_id"): r for r in read_jsonl(ckpt)}
    rows = [r for r in latest.values() if r.get("status") == "ok" and str(r.get("response", "")).strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No successful reasoning-only generation rows to export")

    active = {"gsm8k", "math"}
    df = df[df["adaptation_dataset"].isin(active)].copy()
    expected = int(cfg["evaluation"]["expected_rows_per_dataset"])
    reps = int(cfg["generation"]["replicates"])
    out_root = ensure_dir(project_root().parents[1] / "Data" / "lora_controlled_outputs")
    audit = []

    group_cols = ["dataset", "family", "base_model_id", "adaptation_dataset", "adapter_strength", "replicate"]
    for keys, g in df.groupby(group_cols, dropna=False):
        ds, family, model_id, adaptation_dataset, strength, rep = keys
        g = g.sort_values("__prompt_id").copy()
        if len(g) != expected:
            raise RuntimeError(f"Incomplete export group {keys}: {len(g)} != {expected}")
        if g["__prompt_id"].astype(str).duplicated().any():
            raise RuntimeError(f"Duplicate prompt ids in group {keys}")
        slug = variant_slug(family, model_id, adaptation_dataset, float(strength))
        if reps > 1:
            slug += f"__rep{int(rep)}"
        out = out_root / str(ds) / f"{ds}__{slug}.csv"
        cols = [
            "__prompt_id", "__prompt_text", "dataset", "task_category", "response",
            "family", "base_model_id", "adaptation_task", "adaptation_dataset",
            "adapter_strength", "replicate", "seed", "word_count", "temperature",
            "top_p", "max_new_tokens", "qwen_thinking_disabled", "reused_base_from",
            "reused_from_legacy_reasoning_checkpoint",
        ]
        for c in cols:
            if c not in g:
                g[c] = ""
        atomic_csv(g[cols], out)
        audit.append({
            "dataset": ds,
            "family": family,
            "base_model_id": model_id,
            "adaptation_dataset": adaptation_dataset,
            "adapter_strength": float(strength),
            "replicate": int(rep),
            "rows": len(g),
            "file": str(out.relative_to(project_root())),
        })

    audit_df = pd.DataFrame(audit).sort_values(group_cols[:-1] + ["replicate"])
    atomic_csv(audit_df, out_root / "generation_audit.csv")
    write_json(out_root / "generation_config_snapshot.json", cfg)
    print(audit_df.to_string(index=False))
    print(f"\nExported {len(audit_df)} complete reasoning-only D1-D4 variant files under {out_root}")


if __name__ == "__main__":
    main()
