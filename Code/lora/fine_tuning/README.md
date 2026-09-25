# LoRA adapter training

From the repository root, install this folder's `requirements.txt`, then run `bash Code/lora/fine_tuning/run.sh`. It performs the source preflight, prepares the GSM8K and MATH training subsets, and trains both configured models back to back. All model, training and LoRA parameters are in `../config/experiment.json`. The adapters are saved in the shared `RUN_DIR` (default `Code/lora/runs/lora_d1_d4_v1`). Generation uses these same adapters.
