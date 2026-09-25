# LoRA controlled experiment

`config/experiment.json` contains the original Hugging Face model tags, GSM8K/MATH adaptation datasets, training and LoRA settings, evaluation datasets, adapter strengths and generation settings. The code loops over both model families and both adaptation datasets, trains the adapters, then generates every configured strength for D1–D4. Completed training and generation checkpoints are reused when re-run.

```bash
python -m pip install -r Code/lora/requirements.txt
bash Code/lora/run_all.sh
```

For separate stages see [`fine_tuning/`](fine_tuning/README.md) and [`generation/`](generation/README.md). Set `RUN_DIR` to point both stages at the same checkpoint directory. Canonical prompt CSVs are read from `Data/prompts/`. The final outputs are written to `Data/lora_controlled_outputs/D1` … `D4`; run artifacts and adapters stay under `Code/lora/runs/` by default. GPU memory and access to the specified Hugging Face models/datasets are required.
