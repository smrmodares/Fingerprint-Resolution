# LoRA generation

Install `requirements.txt`, use the same `RUN_DIR` as adapter training, then run `bash Code/lora/generation/run.sh` from the repository root. The source generator loads each base model/adapter combination and sweeps the strengths in `../config/experiment.json` across D1–D4, then exports separate response CSVs to `Data/lora_controlled_outputs/D1` … `D4`. Generation uses temperature **1**, top-p **0.9** and maximum new tokens **2048** from the shared config. Re-running resumes completed records.
