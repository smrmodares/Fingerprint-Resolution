from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    path = Path(path) if path else project_root() / "config" / "experiment.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def stable_seed(*parts: Any, base: int = 20260812) -> int:
    text = "||".join(map(str, (base,) + parts))
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def word_count(text: str) -> int:
    return len(normalize_ws(text).split())


def is_qwen3(model_id: str) -> bool:
    return "qwen3" in str(model_id).lower()


def apply_chat_template(tokenizer, messages, model_id: str, *, add_generation_prompt: bool, tokenize: bool, **kwargs):
    extra = dict(kwargs)
    if is_qwen3(model_id):
        extra["enable_thinking"] = False
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=add_generation_prompt,
        tokenize=tokenize,
        **extra,
    )


def load_eval_prompts(root: Path, cfg: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    out = {}
    expected = int(cfg["evaluation"]["expected_rows_per_dataset"])
    for ds in cfg["evaluation"]["datasets"]:
        p = root.parents[1] / "Data" / "prompts" / f"{ds}.csv"
        if not p.exists():
            raise FileNotFoundError(p)
        df = pd.read_csv(p)
        need = {"__prompt_id", "__prompt_text", "dataset"}
        missing = need - set(df.columns)
        if missing:
            raise ValueError(f"{p} missing columns {sorted(missing)}")
        if len(df) != expected:
            raise ValueError(f"{p}: expected {expected} rows, got {len(df)}")
        df = df.copy()
        df["__prompt_id"] = df["__prompt_id"].astype(str)
        df["__prompt_text"] = df["__prompt_text"].fillna("").astype(str)
        if df["__prompt_id"].duplicated().any():
            raise ValueError(f"{p}: duplicate prompt ids")
        if df["__prompt_text"].str.strip().eq("").any():
            raise ValueError(f"{p}: blank prompts")
        if set(df["dataset"].astype(str)) != {ds}:
            raise ValueError(f"{p}: dataset column is not consistently {ds}")
        out[ds] = df
    return out


def source_spec(cfg: Dict[str, Any], adaptation_dataset: str) -> Dict[str, Any]:
    if adaptation_dataset not in cfg["reasoning_sources"]:
        raise KeyError(f"Unknown adaptation dataset: {adaptation_dataset}")
    return cfg["reasoning_sources"][adaptation_dataset]


def adapter_dir_name(cfg: Dict[str, Any], adaptation_dataset: str) -> str:
    return str(source_spec(cfg, adaptation_dataset)["adapter_dir_name"])


def train_data_file(cfg: Dict[str, Any], adaptation_dataset: str) -> str:
    return str(source_spec(cfg, adaptation_dataset)["train_data_file"])


def get_model_directions(cfg: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    rows = []
    for family, spec in cfg["models"].items():
        for adaptation_dataset in spec["adaptation_datasets"]:
            rows.append((family, spec["model_id"], adaptation_dataset))
    return rows


def load_fp16_base(model_id: str, token: str | None = None, training: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, token=token, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right" if training else "left"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        token=token,
    ).to("cuda")
    return model, tok


def get_hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def set_lora_strength(model, strength: float, adapter_name: str = "default") -> None:
    from peft.tuners.lora.layer import LoraLayer

    touched = 0
    for module in model.modules():
        if not isinstance(module, LoraLayer):
            continue
        if adapter_name not in module.scaling:
            continue
        if not hasattr(module, "_fingerprint_original_scaling"):
            module._fingerprint_original_scaling = {}
        if adapter_name not in module._fingerprint_original_scaling:
            module._fingerprint_original_scaling[adapter_name] = float(module.scaling[adapter_name])
        base_scale = module._fingerprint_original_scaling[adapter_name]
        module.scaling[adapter_name] = base_scale * float(strength)
        touched += 1
    if touched == 0:
        raise RuntimeError("No active LoRA layers found while setting adapter strength")


def lora_norms(model, adapter_name: str = "default") -> Dict[str, float]:
    from peft.tuners.lora.layer import LoraLayer

    delta_sq = 0.0
    base_sq = 0.0
    n_layers = 0
    for module in model.modules():
        if not isinstance(module, LoraLayer) or adapter_name not in module.lora_A:
            continue
        A = module.lora_A[adapter_name].weight.detach().float()
        B = module.lora_B[adapter_name].weight.detach().float()
        s = float(module.scaling[adapter_name])
        ga = A @ A.T
        gb = B.T @ B
        delta_sq += (s * s) * float((ga * gb).sum().item())
        base_w = module.get_base_layer().weight.detach().float()
        base_sq += float((base_w * base_w).sum().item())
        n_layers += 1
    dn = math.sqrt(delta_sq)
    bn = math.sqrt(base_sq)
    return {
        "delta_fro_norm_strength1": dn,
        "target_base_fro_norm": bn,
        "relative_delta_norm_strength1": dn / max(bn, 1e-12),
        "n_lora_layers": n_layers,
    }


def append_jsonl(path: str | Path, record: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: str | Path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def task_key(*parts: Any) -> str:
    return hashlib.sha256("||".join(map(str, parts)).encode("utf-8")).hexdigest()[:24]


def strength_slug(x: float) -> str:
    return f"{float(x):.2f}".replace(".", "p")


def variant_slug(family: str, model_id: str, adaptation_dataset: str, strength: float) -> str:
    mid = model_id.split("/")[-1].lower().replace(".", "p").replace("-", "_")
    return f"{family}_{mid}__{adaptation_dataset}__s{strength_slug(strength)}"
