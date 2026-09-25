from __future__ import annotations
import importlib.util
import json
import os
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OLD_EXP = HERE.parent / "experiment_01"
for p in (OLD_EXP, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Load the v2 main module explicitly by path so it cannot be confused with
# experiments/experiment_01/main.py on PYTHONPATH.
spec = importlib.util.spec_from_file_location("experiment01_v2_main", HERE / "main.py")
v2_main = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(v2_main)

import revised_ml as revised_ml_module
from revised_ml import (
    backend_summary,
    run_matrix_fast,
    make_tables_fast,
    paired_point_deltas,
)
from revised_combined import (
    COMBINED_PROTOCOL,
    COMBINED_BLOCKS,
    install_combined_patch,
)
import revised_api_batched as batched_api
from revised_api_batched import (
    P1_PROTOCOL_VERSION,
    seed_v2_cache_from_v1_batched,
    estimate_missing_paraphrases_batched,
    generate_paraphrases_batched,
)
from revised_provider_openrouter import (
    DEFAULT_BASE_URL as OPENROUTER_BASE_URL,
    DEFAULT_PARAPHRASE_MODEL as OPENROUTER_PARAPHRASE_MODEL,
    DEFAULT_EMBEDDING_MODEL as OPENROUTER_EMBEDDING_MODEL,
    get_openrouter_key,
    chat_one_openrouter,
    embed_texts_openrouter,
)
from token_cap_audit import audit_and_queue_over_cap


COMBINED_ONLY = str(os.environ.get("EXP1_V2_COMBINED_ONLY", "0")).strip().lower() in {
    "1", "true", "yes", "on"
}

# Install the corrected block-balanced Combined representation. The patch also
# versions Combined OOF caches so old dimension-imbalanced Combined outputs are
# archived rather than silently reused.
install_combined_patch(revised_ml_module)

# P1 v2 is scientifically homogeneous in intervention/protocol: every non-noop
# P1 row uses exactly one request containing all predetermined target sentences.
# Existing successful rows are retained on resume. Missing GPT-4o-mini and
# text-embedding-3-small calls are routed through OpenRouter.

_orig_load_json = v2_main.load_json


def _load_json_fast(path):
    cfg = _orig_load_json(path)

    # Final Experiment 1 v2 statistics policy: ordinary five-fold OOF point
    # estimates only. Bootstrap confidence intervals and permutation/randomization
    # tests are not part of the main run. They can be computed later from saved
    # OOF predictions if a reviewer or paper revision makes them useful.
    if int(cfg.get("outer_folds", 5)) != 5:
        raise RuntimeError("Experiment 1 v2 is frozen to exactly five outer folds")
    cfg["statistics_policy"] = "five_fold_point_estimates_only"
    cfg["bootstrap_reps"] = 0
    cfg["randomization_reps"] = 0
    cfg["compute_confidence_intervals"] = False
    cfg["compute_randomization_tests"] = False
    cfg["formal_statistics_optional_future"] = True
    cfg["mlp1_backend"] = "torch_cuda_if_available"

    # LR implementation policy. Local/sparse channels keep the already-computed
    # sklearn/SAGA protocol. The expensive embedding-bearing channels use an
    # equivalent multinomial L2 logistic-regression objective on CUDA. Any valid
    # CPU OOF files for those channels are archived before GPU replacement.
    cfg["lr_gpu_features"] = ["embedding", "centered_embedding", "combined"]
    cfg["lr_gpu_backend"] = "torch_cuda_lbfgs"
    cfg["archive_prior_cpu_embedding_lr"] = True

    # Corrected Combined representation. Each standalone deployable family is
    # fit on the train fold exactly as before and then independently row-L2
    # normalized before concatenation, preventing the large standardized
    # embedding block from dominating merely through dimensionality.
    cfg["combined_feature_protocol"] = COMBINED_PROTOCOL
    cfg["combined_feature_blocks"] = list(COMBINED_BLOCKS)
    cfg["combined_block_normalization"] = (
        "independent row-L2 normalization after train-fold-native preprocessing"
    )

    cfg["api_provider"] = "openrouter"
    cfg["openrouter_base_url"] = OPENROUTER_BASE_URL
    cfg["openrouter_paraphrase_model"] = OPENROUTER_PARAPHRASE_MODEL
    cfg["openrouter_embedding_model"] = OPENROUTER_EMBEDDING_MODEL
    cfg["paraphrase_retry_concurrency"] = 4
    return cfg


v2_main.load_json = _load_json_fast
v2_main.seed_v2_cache_from_v1 = seed_v2_cache_from_v1_batched
v2_main.generate_paraphrases_no_qc = generate_paraphrases_batched


def _strict_multi_target_prompt(text, indices, spans, feedback=""):
    """Same P1 intervention, simpler exact-key JSON envelope for tail repair."""
    targets = []
    for i in indices:
        sent = str(spans[i][2])
        targets.append({
            "index": int(i),
            "sentence": sent,
            "approx_words": max(1, len(sent.split())),
        })

    requested = [int(i) for i in indices]
    example = {"rewrites": {str(i): "replacement sentence" for i in requested[:2]}}
    return """You are performing controlled partial editing for a scientific experiment.
The full passage is provided for context. Rewrite ONLY the target sentences listed below.
For EACH supplied target, substantially change its wording and syntax while preserving its meaning,
facts, entities, numbers, qualifications, references, tone, and approximately the same sentence length.
Do not rewrite or return any non-target sentence.
Return JSON only. The top-level object must contain one field named \"rewrites\".
\"rewrites\" must be an object keyed by the decimal target-index strings listed below.
Every requested index must appear exactly once, no requested index may be omitted, and no extra key is allowed.
Each value must be the non-empty replacement sentence for that target. Do not use Markdown fences.
Requested indices: """ + json.dumps(requested) + "\nJSON shape example: " + json.dumps(example) + (
        ("\nAdditional correction: " + feedback + "\n") if feedback else "\n"
    ) + "\nFULL PASSAGE:\n" + str(text) + "\n\nTARGETS:\n" + json.dumps(targets, ensure_ascii=False)


def _parse_all_rewrites_strict_compatible(content, expected_indices):
    """Accept both legacy list envelopes and new exact-key object envelopes."""
    obj = batched_api._extract_json(content)
    rewrites = obj.get("rewrites", {})
    got = {}

    if isinstance(rewrites, dict):
        for k, value in rewrites.items():
            i = int(k)
            txt = str(value).strip()
            if not txt:
                raise ValueError(f"empty rewrite for target {i}")
            if i in got:
                raise ValueError(f"duplicate rewrite for target {i}")
            got[i] = txt
    elif isinstance(rewrites, list):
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
    else:
        raise ValueError("rewrites is neither an object nor a list")

    expected = set(int(i) for i in expected_indices)
    if set(got) != expected:
        raise ValueError(f"expected targets {sorted(expected)}, got {sorted(got)}")
    return got


# Successful earlier P1 rows remain untouched. Only still-missing rows use this
# stricter serialization envelope; the selected sentences and one-call-per-row
# intervention are unchanged.
batched_api.multi_target_prompt = _strict_multi_target_prompt
batched_api._parse_all_rewrites = _parse_all_rewrites_strict_compatible


async def _chat_one_openrouter_tail_safe(session, key, model, prompt, cfg):
    """One transport attempt per generation-integrity attempt."""
    call_cfg = dict(cfg)
    api_cfg = dict(cfg["api"])
    api_cfg["max_retries"] = 1
    api_cfg["timeout_seconds"] = min(int(api_cfg.get("timeout_seconds", 300)), 90)
    call_cfg["api"] = api_cfg
    ok, content, data = await chat_one_openrouter(session, key, model, prompt, call_cfg)
    if not ok:
        err = str((data or {}).get("error", "request failed"))
        print(f"[OpenRouter paraphrase attempt failed] {err[:500]}", flush=True)
    return ok, content, data


# The outer P1/P2 generator owns the frozen generation-integrity retry budget.
batched_api._chat_one = _chat_one_openrouter_tail_safe
v2_main.get_openrouter_key = get_openrouter_key
v2_main.embed_texts = embed_texts_openrouter


def _unexpected_raw_repair(*_args, **_kwargs):
    raise RuntimeError(
        "Canonical raw repair was unexpectedly requested after the Experiment 1 v2 "
        "OpenRouter transport switch. Raw data were previously complete. Restore/repair "
        "the canonical raw data separately; this runner routes only remaining "
        "GPT-4o-mini paraphrase and text-embedding-3-small calls through OpenRouter."
    )


v2_main.repair_via_canonical_pipeline = _unexpected_raw_repair


def _estimate_missing_with_cap_audit(headline, cfg, cache_path):
    audit_and_queue_over_cap(headline, cfg, cache_path, HERE / "results")
    return estimate_missing_paraphrases_batched(headline, cfg, cache_path)


v2_main.estimate_missing_paraphrases = _estimate_missing_with_cap_audit


def _run_matrix_compat(df, cfg, pos_cache, results, stage, task, view,
                       features, classifiers, perm_primary=False, **kwargs):
    # perm_primary is intentionally ignored in Experiment 1 v2: the main
    # campaign is five-fold OOF point estimates only.
    selected_features = ["combined"] if COMBINED_ONLY else features
    return run_matrix_fast(
        df, cfg, pos_cache, results, stage, task, view, selected_features, classifiers
    )


v2_main.old_main.run_matrix = _run_matrix_compat
v2_main.old_main.paired_tests = paired_point_deltas

# In combined-only mode, main.py receives only the newly computed Combined
# summary rows. Preserve every previous non-Combined row in final_summary.csv
# and regenerate tables from the merged full summary rather than overwriting
# the experiment with a partial summary.
_orig_atomic_csv = v2_main.atomic_csv


def _atomic_csv_preserve_noncombined(df, path, *args, **kwargs):
    p = Path(path)
    out_df = df
    if COMBINED_ONLY and p.name == "final_summary.csv" and p.exists():
        old = pd.read_csv(p)
        if "feature" in old.columns:
            old = old[old["feature"].astype(str) != "combined"].copy()
            out_df = pd.concat([old, df], ignore_index=True, sort=False)
            print(
                f"[combined-only] merged {len(df)} new Combined summary rows with "
                f"{len(old)} preserved non-Combined rows",
                flush=True,
            )
    return _orig_atomic_csv(out_df, p, *args, **kwargs)


v2_main.atomic_csv = _atomic_csv_preserve_noncombined


def _make_tables_compat(summary_df, results):
    if COMBINED_ONLY:
        full = Path(results) / "final_summary.csv"
        if not full.exists():
            raise RuntimeError("combined-only mode expected an existing merged final_summary.csv")
        summary_df = pd.read_csv(full)
    return make_tables_fast(summary_df, results)


v2_main.old_main.make_tables = _make_tables_compat

_orig_zip = v2_main.make_analysis_zip


def _zip_with_fast_code(exp, results):
    out = _orig_zip(exp, results)
    with zipfile.ZipFile(out, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in (
            "main_fast.py", "revised_ml.py", "revised_combined.py",
            "revised_api_batched.py", "revised_provider_openrouter.py",
            "token_cap_audit.py", "FAST_RUNTIME_PROTOCOL.json", "run_combined_only.sh"
        ):
            p = exp / name
            if p.exists():
                z.write(p, p.relative_to(exp.parent.parent))
    return out


v2_main.make_analysis_zip = _zip_with_fast_code


def main():
    protocol = {
        "statistics_policy": "five_fold_point_estimates_only",
        "outer_folds": 5,
        "point_estimates_only": True,
        "bootstrap_confidence_intervals": False,
        "permutation_randomization_tests": False,
        "formal_statistics_in_main_run": False,
        "formal_statistics_optional_future_from_saved_oof": True,
        "paired_output": "point deltas only",
        "combined_only_mode": COMBINED_ONLY,
        "combined_feature_protocol": COMBINED_PROTOCOL,
        "combined_feature_blocks": list(COMBINED_BLOCKS),
        "combined_block_normalization": (
            "independent row-L2 normalization after train-fold-native preprocessing"
        ),
        "combined_centered_embedding_excluded": True,
        "combined_prior_unbalanced_oof_archived": True,
        "lr_backend_by_feature": {
            "behavioral": "sklearn_saga_cpu",
            "stylometric": "sklearn_saga_cpu",
            "tfidf": "sklearn_saga_cpu",
            "embedding": "torch_cuda_lbfgs",
            "centered_embedding": "torch_cuda_lbfgs",
            "combined": "torch_cuda_lbfgs"
        },
        "gpu_lr_C_grid": [0.01, 0.1, 1.0, 10.0],
        "gpu_lr_outer_folds": 5,
        "gpu_lr_inner_split": "same prompt-grouped inner split as CPU LR",
        "gpu_lr_selection_metric": "macro_f1",
        "gpu_lr_regularization": "L2 with sklearn-compatible C scaling",
        "prior_cpu_embedding_lr_archived_before_replacement": True,
        "api_provider_for_remaining_paid_calls": "openrouter",
        "api_base_url": OPENROUTER_BASE_URL,
        "api_key_environment_variable": "OPENROUTER_API_KEY",
        "paraphrase_model": OPENROUTER_PARAPHRASE_MODEL,
        "paraphrase_temperature": 0,
        "paraphrase_top_p": 1,
        "paraphrase_max_tokens": 2048,
        "p1_provider_response_format": "strict json_schema with exact target-index keys",
        "p1_exact_index_validation_after_json_parse": True,
        "p1_tail_serialization_repair_only": True,
        "paraphrase_http_timeout_seconds": 90,
        "paraphrase_transport_retries_per_integrity_attempt": 1,
        "paraphrase_generation_integrity_attempts": 6,
        "embedding_model": OPENROUTER_EMBEDDING_MODEL,
        "embedding_dim": 1536,
        "existing_successful_api_outputs_reused": True,
        "provider_switch_does_not_clear_cache": True,
        "p1_protocol": P1_PROTOCOL_VERSION,
        "p1_api_packaging": "one request per row containing all selected target sentences",
        "legacy_p1_reuse": False,
        "p2_reuse": True,
        "cached_paraphrase_2048_consistency_audit": True,
        "paraphrase_retry_concurrency": 4,
        "retry_after_headers_honored": True,
        **backend_summary(),
        "note": (
            "Experiment 1 v2 uses five-fold OOF point estimates. Combined now uses a corrected "
            "block-balanced fusion: behavioral, stylometric, TF-IDF, and raw-embedding standalone "
            "representations are fit on each training fold, independently row-L2 normalized, then "
            "concatenated. This prevents the high-dimensional standardized embedding block from "
            "dominating by scale alone. Old Combined OOF/tuning artifacts are archived before "
            "replacement. EXP1_V2_COMBINED_ONLY=1 reruns only Combined cells while preserving all "
            "other final-summary rows and tables."
        ),
    }
    (HERE / "FAST_RUNTIME_PROTOCOL.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    print("\n=== EXPERIMENT 1 V2 FAST RUNTIME ===")
    print(json.dumps(protocol, indent=2))
    if COMBINED_ONLY:
        print("\n[combined-only] Only Combined classifier cells will be evaluated/replaced.", flush=True)
    v2_main.main()


if __name__ == "__main__":
    main()
