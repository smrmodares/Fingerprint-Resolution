from __future__ import annotations

import sys

from common import get_hf_token, load_config, load_eval_prompts, project_root


def main():
    import torch
    import transformers, peft, datasets
    from huggingface_hub import hf_hub_download

    cfg = load_config()
    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("PEFT:", peft.__version__)
    print("Datasets:", datasets.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA unavailable")
    print("GPU:", torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    print(f"GPU memory: {props.total_memory / 1024**3:.1f} GiB")
    if props.total_memory < 35 * 1024**3:
        print("WARNING: tuned for a 48GB RTX8000-class GPU")

    evals = load_eval_prompts(project_root(), cfg)
    print("D1-D4 prompt rows:", {k: len(v) for k, v in evals.items()})

    assert set(cfg["reasoning_sources"]) == {"gsm8k", "math"}
    for family, spec in cfg["models"].items():
        assert spec["adaptation_datasets"] == ["gsm8k", "math"]

    token = get_hf_token()
    for family, spec in cfg["models"].items():
        mid = spec["model_id"]
        print(f"Checking model access: {family} -> {mid}")
        try:
            hf_hub_download(mid, "config.json", token=token)
        except Exception as e:
            hint = " Accept the Meta license and set HF_TOKEN." if family == "llama" else ""
            raise SystemExit(f"Model access failed for {mid}.{hint} Original error: {e!r}")

    g = cfg["generation"]
    assert g["temperature"] == 1.0
    assert g["top_p"] == 0.9
    assert g["max_new_tokens"] == 2048
    assert g["system_prompt"] is None
    print("Adaptation sources verified: GSM8K + MATH only")
    print("Generation policy verified: temp=1.0 top_p=0.9 max_new_tokens=2048 no added system prompt")
    print("Preflight PASS")


if __name__ == "__main__":
    main()
