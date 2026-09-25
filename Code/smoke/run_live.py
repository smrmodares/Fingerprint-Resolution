"""One request / one epoch / one response per hardware-dependent component.

Run on the CUDA server from the repository root. Writes only under an
ignored smoke run directory; publication data and experiment config are read-only.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import getpass
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROMPT_PATH = ROOT / "Data/prompts/D1.csv"


def imported(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def first_prompt():
    import pandas as pd
    src = pd.read_csv(PROMPT_PATH)
    assert len(src) == 200 and str(src.loc[0, "__prompt_text"]).strip()
    return src.loc[0, ["__prompt_id", "__prompt_text", "dataset"]].to_dict()


def lora_smoke_example_count(training):
    """One epoch with one optimizer update after the first warmup step."""
    examples = (2 * int(training["gradient_accumulation_steps"])
                * int(training["per_device_train_batch_size"]))
    warmup_steps = math.ceil(float(training["warmup_ratio"]) * 2)
    if warmup_steps != 1:
        raise ValueError("LoRA smoke requires one warmup and one updating step")
    return examples


def api_generation(run_dir, row):
    import pandas as pd
    api = imported("smoke_campaign", ROOT / "Code/api_generation/run_campaign.py")
    key = os.environ.get("OPENROUTER_API_KEY", "").strip() or getpass.getpass(
        "OpenRouter API key for one paid generation (hidden): ").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY required for the live API smoke check")
    model = "openai/gpt-4.1"  # A canonical model in Code/api_generation/config.json.

    async def one():
        meta = await api.fetch_metadata(key)
        api.validate_slugs([model], meta)
        policy = api.reasoning_policy(model, meta[model])
        if policy["capable"]:
            raise RuntimeError("Selected model requires a reasoning provider preflight; "
                               "the one-request smoke check stopped before generation")
        prompts = pd.DataFrame([row])
        path = run_dir / "api_generation.csv"
        states = {("D1", model): {"path": path,
                                   "df": api.blank_output_df(prompts, "D1", model)}}
        jobs = api.build_jobs(states)
        assert len(jobs) == 1
        summary = await api.generate_all(key, states, jobs, {model: policy})
        saved = pd.read_csv(path)
        assert summary["new_success"] == 1 and saved.loc[0, "status"] == "success"
        assert str(saved.loc[0, "response"]).strip()
        return {"model": model, "requests": 1, "response_file": str(path),
                "cost_usd": summary["reported_cost_usd"]}

    return asyncio.run(one())


def lora_one_epoch_and_generation(run_dir, row):
    import torch
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for LoRA smoke check")
    source = ROOT / "Code/lora/src"
    sys.path.insert(0, str(source))
    import common
    import train_adapters
    import generate_d1_d4

    cfg = common.load_config()
    assert float(cfg["training"]["num_train_epochs"]) == 1.0
    assert (cfg["generation"]["temperature"], cfg["generation"]["top_p"],
            cfg["generation"]["max_new_tokens"]) == (1.0, 0.9, 2048)
    family = "qwen"
    model_id = cfg["models"][family]["model_id"]
    dataset = "gsm8k"
    sample_cfg = json.loads(json.dumps(cfg))
    # Keep the frozen optimizer and schedule. A single optimizer step uses
    # learning rate zero when warmup_ratio > 0, so train through a second step.
    train_examples = lora_smoke_example_count(cfg["training"])
    sample_cfg["training"]["max_examples_per_direction"] = train_examples
    work = run_dir / "lora"
    samples = []
    for i in range(train_examples):
        start, removed = 20 + i, 2 + i % 5
        remain = start - removed
        samples.append({
            "prompt": f"A box has {start} pencils. {removed} are removed. How many remain? Explain.",
            "response": f"Begin with {start} pencils and take away {removed}. "
                        f"Subtracting {removed} from {start} leaves {remain} pencils. "
                        f"Therefore the box contains {remain} pencils after the removal."
        })
    data_file = work / "train_data" / common.train_data_file(sample_cfg, dataset)
    data_file.parent.mkdir(parents=True, exist_ok=True)
    data_file.write_text("".join(json.dumps(sample) + "\n" for sample in samples),
                         encoding="utf-8")
    train_adapters.train_one(family, model_id, dataset, work, sample_cfg)
    adapter = work / "adapters" / family / common.adapter_dir_name(cfg, dataset)
    assert train_adapters.adapter_weights_exist(adapter)
    metrics_path = adapter / "adapter_metrics.json"
    metrics = json.loads(metrics_path.read_text())
    if not float(metrics["delta_fro_norm_strength1"]) > 0:
        raise RuntimeError(f"LoRA adapter has zero learned delta after one epoch; "
                           f"inspect training loss and norms in {metrics_path}")

    base, tok = common.load_fp16_base(model_id, token=common.get_hf_token(), training=False)
    tok.padding_side = "left"
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    model.eval()
    try:
        sanity = generate_d1_d4.sanity_check_scaling(model, tok, samples[0]["prompt"], model_id)
    except Exception as exc:
        raise RuntimeError(f"{exc}; adapter metrics: {metrics_path}") from exc
    common.set_lora_strength(model, 1.0)
    output = generate_d1_d4.generate_batch_oom_safe(
        model, tok, model_id, [row["__prompt_text"]], cfg["generation"],
        common.stable_seed("smoke", base=cfg["seed"]))
    assert len(output) == 1 and output[0].strip()
    path = work / "one_generation.json"
    path.write_text(json.dumps({"model": model_id, "adapter_strength": 1.0,
                                "response": output[0], "scaling_sanity": sanity}, indent=2))
    del model, base, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {"model": model_id, "epoch": 1, "train_examples": train_examples,
            "adapter_dir": str(adapter), "adapter_metrics": str(metrics_path),
            "response_file": str(path)}


def teacher_student_one_generation(run_dir, row):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for teacher-student smoke check")
    ts = imported("smoke_teacher_student",
                  ROOT / "Code/teacher_student/generate_distillation_outputs.py")
    cfg = ts.load_config()
    assert (cfg["temperature"], cfg["top_p"], cfg["max_new_tokens"]) == (1.0, 0.9, 2048)
    spec = next(m for m in cfg["models"] if m["id"] == "google/gemma-2-2b-it")
    loaded = ts.load_model(spec)
    prompt = ts.render_prompt(loaded.tokenizer, row["__prompt_text"], spec["prompt_mode"])
    responses, token_counts, elapsed = ts.generate_batch(
        loaded, [prompt], cfg, ts.batch_seed(cfg["base_seed"], spec["id"], "D1", [0]))
    assert len(responses) == 1 and responses[0].strip()
    path = run_dir / "teacher_student_generation.json"
    path.write_text(json.dumps({"model": spec["id"], "response": responses[0],
                                "completion_tokens": token_counts[0],
                                "elapsed_seconds": elapsed}, indent=2))
    del loaded
    gc.collect()
    torch.cuda.empty_cache()
    return {"model": spec["id"], "responses": 1, "response_file": str(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["all", "offline", "api", "lora", "teacher"],
                        default="all")
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "runs" / time.strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    phases = (["offline", "lora", "teacher", "api"] if args.phase == "all"
              else [args.phase])
    row = first_prompt()
    report = {}
    for phase in phases:
        print(f"\n=== Smoke: {phase} ===", flush=True)
        started = time.monotonic()
        try:
            if phase == "offline":
                cp = subprocess.run([sys.executable, str(HERE / "test_offline.py")],
                                    cwd=ROOT, check=True)
                result = {"exit_code": cp.returncode}
            elif phase == "api":
                result = api_generation(args.output_dir, row)
            elif phase == "lora":
                result = lora_one_epoch_and_generation(args.output_dir, row)
            else:
                result = teacher_student_one_generation(args.output_dir, row)
            report[phase] = {"status": "PASS", "seconds": round(time.monotonic()-started, 2),
                             **result}
        except Exception as exc:
            report[phase] = {"status": "FAIL", "seconds": round(time.monotonic()-started, 2),
                             "error": f"{type(exc).__name__}: {exc}"}
            print(f"FAIL {phase}: {exc}", file=sys.stderr, flush=True)
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2))
        print(f"{phase}: {report[phase]['status']}", flush=True)
    print(f"\nReport: {args.output_dir / 'report.json'}")
    return 0 if all(x["status"] == "PASS" for x in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
