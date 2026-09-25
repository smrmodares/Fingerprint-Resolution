from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

from common import (
    adapter_dir_name,
    apply_chat_template,
    ensure_dir,
    get_hf_token,
    get_model_directions,
    load_config,
    load_fp16_base,
    lora_norms,
    seed_everything,
    stable_seed,
    train_data_file,
    write_json,
)


class ChatSFTDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, model_id: str, max_length: int, max_examples: int):
        raw = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw.append(json.loads(line))

        self.rows = []
        for ex in raw:
            prompt_messages = [{"role": "user", "content": ex["prompt"]}]
            full_messages = prompt_messages + [{"role": "assistant", "content": ex["response"]}]
            prompt_ids = apply_chat_template(tokenizer, prompt_messages, model_id, add_generation_prompt=True, tokenize=True)
            full_ids = apply_chat_template(tokenizer, full_messages, model_id, add_generation_prompt=False, tokenize=True)
            full_ids = full_ids[:max_length]
            prompt_len = min(len(prompt_ids), len(full_ids))
            labels = [-100] * prompt_len + full_ids[prompt_len:]
            if sum(x != -100 for x in labels) < 12:
                continue
            self.rows.append({"input_ids": full_ids, "labels": labels})
            if len(self.rows) >= max_examples:
                break

        if len(self.rows) < max_examples * 0.8:
            raise RuntimeError(f"Only {len(self.rows)} tokenized examples survived; target={max_examples}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class SFTCollator:
    def __init__(self, tokenizer):
        self.tok = tokenizer

    def __call__(self, batch):
        ids = [torch.tensor(x["input_ids"], dtype=torch.long) for x in batch]
        labels = [torch.tensor(x["labels"], dtype=torch.long) for x in batch]
        lengths = [len(x) for x in ids]
        input_ids = pad_sequence(ids, batch_first=True, padding_value=self.tok.pad_token_id)
        labels = pad_sequence(labels, batch_first=True, padding_value=-100)
        attention_mask = torch.zeros_like(input_ids, dtype=torch.long)
        for i, n in enumerate(lengths):
            attention_mask[i, :n] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def adapter_weights_exist(adapter_dir: Path) -> bool:
    return (adapter_dir / "adapter_config.json").exists() and (
        (adapter_dir / "adapter_model.safetensors").exists()
        or (adapter_dir / "adapter_model.bin").exists()
    )


def train_one(family: str, model_id: str, adaptation_dataset: str, run_dir: Path, cfg):
    dirname = adapter_dir_name(cfg, adaptation_dataset)
    adapter_dir = run_dir / "adapters" / family / dirname
    metrics_path = adapter_dir / "adapter_metrics.json"

    # Crucial reuse rule: GSM8K maps to the legacy `reasoning/` adapter path.
    # If the previous run finished that adapter, use it exactly as-is.
    if adapter_weights_exist(adapter_dir):
        print(f"[reuse existing adapter] {family}/{adaptation_dataset} -> {adapter_dir}")
        return

    ensure_dir(adapter_dir)
    seed = stable_seed("train", family, adaptation_dataset, base=cfg["seed"])
    seed_everything(seed)
    token = get_hf_token()
    print(f"\n=== Training {family}/{adaptation_dataset}: {model_id} ===")

    model, tok = load_fp16_base(model_id, token=token, training=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    tr = cfg["training"]
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(tr["lora_r"]),
        lora_alpha=int(tr["lora_alpha"]),
        lora_dropout=float(tr["lora_dropout"]),
        target_modules=tr["target_modules"],
        bias="none",
        inference_mode=False,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    data_path = run_dir / "train_data" / train_data_file(cfg, adaptation_dataset)
    ds = ChatSFTDataset(
        data_path,
        tok,
        model_id,
        int(tr["max_seq_length"]),
        int(tr["max_examples_per_direction"]),
    )
    print("Tokenized training examples:", len(ds))

    args = TrainingArguments(
        output_dir=str(adapter_dir / "trainer_tmp"),
        per_device_train_batch_size=int(tr["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(tr["gradient_accumulation_steps"]),
        num_train_epochs=float(tr["num_train_epochs"]),
        learning_rate=float(tr["learning_rate"]),
        warmup_ratio=float(tr["warmup_ratio"]),
        weight_decay=float(tr["weight_decay"]),
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        seed=seed,
        data_seed=seed,
    )

    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=SFTCollator(tok))
    t0 = time.time()
    result = trainer.train()
    elapsed = time.time() - t0

    model.eval()
    norms = lora_norms(model)
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tok.save_pretrained(adapter_dir / "tokenizer_snapshot")
    write_json(metrics_path, {
        "family": family,
        "model_id": model_id,
        "adaptation_task": "reasoning",
        "adaptation_dataset": adaptation_dataset,
        "seed": seed,
        "train_examples": len(ds),
        "train_seconds": elapsed,
        "train_loss": float(result.training_loss),
        **norms,
        "lora_r": tr["lora_r"],
        "lora_alpha": tr["lora_alpha"],
        "lora_dropout": tr["lora_dropout"],
        "target_modules": tr["target_modules"],
    })
    print("Adapter complete:", adapter_dir)

    del trainer, model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    cfg = load_config()
    run_dir = ensure_dir(args.run_dir)
    for family, model_id, adaptation_dataset in get_model_directions(cfg):
        train_one(family, model_id, adaptation_dataset, run_dir, cfg)


if __name__ == "__main__":
    main()
