# Teacher/student local generations

The source generator and `config.json` specify six Hugging Face model IDs in three teacher/student relationships, D1–D4 prompt paths, tokenizer/prompt modes, memory settings, and temperature **1**, top-p **0.9**, maximum new tokens **2048**. Existing successful records are resumed.

```bash
python -m pip install -r Code/teacher_student/requirements.txt
python Code/teacher_student/generate_distillation_outputs.py
```

The inputs are `Data/prompts/D1.csv` … `D4.csv`, each with `__prompt_text`; outputs are one CSV per model/dataset under `Data/teacher_student_outputs/D1` … `D4`. A CUDA GPU and access to the listed Hugging Face models are required. Use `--preflight-only` to check model access, or `--models`/`--datasets` to resume a subset.
