# Fingerprint Resolution

Code and experiment layout accompanying the ICLR submission. The classification protocol here is the source project's **Experiment 1 v2**. Its saved five-fold estimates are in [`Results/`](Results/README.md). The earlier Experiment 1 implementation appears only as the imported `exp1` feature and cross-validation library used by v2.

## Layout

| Location | Contents |
| --- | --- |
| `Data/prompts/D1.csv` … `D4.csv` | Canonical prompt lists (`__prompt_id`, `__prompt_text`, `dataset`) |
| `Data/generation_outputs/D1` … `D4` | The 16 canonical model tags plus three completed within-family extension models |
| `Data/teacher_student_outputs/D1` … `D4` | Six local teacher/student models |
| `Data/lora_controlled_outputs/D1` … `D4` | Llama and Qwen, GSM8K and MATH adapters, strengths 0, .05, .10, .20, .40, .60, .80, 1 |
| `Code/api_generation` | OpenRouter generation campaign and config |
| `Code/attribution` | v2 transformations, feature extraction, five-fold LR/MLP and eight-view tables |
| `Code/lora` | Continuous adapter preparation/training and generation |
| `Code/teacher_student` | Local model generation |
| `Results` | Existing Experiment 1 v2 aggregate results |

The four prompt lists, original 216 generated-output CSVs, canonical raw embedding files, and 12 additional within-family output CSVs with their response embeddings are copied byte-for-byte from the source project. Their Git blob hashes were checked after transfer. See [`Data/within_family_extension/`](Data/within_family_extension/README.md) for the three added models, separate prompt-embedding copies, and the all-pending Gemini Pro records. Model-generated text may itself contain contact details or key-shaped strings; those strings are part of the unmodified outputs.

## Protocol

Generation uses temperature **1**, top-p **0.9**, maximum new tokens **2048** across the API, LoRA and local teacher/student generators. V2 controlled paraphrasing has its own frozen settings in `Code/attribution/experiment_01_v2/config.json`. All eight views are `T0`, `T1`, `T2`, `T3`, `P1`, `P2`, `P1_star`, `P2_star`. The six feature sets are behavioral, stylometric, lexical (`tfidf`), embedding, centered embedding, and combined. LR and one-hidden-layer MLP use five prompt-grouped outer folds.

Each code directory contains its own usage notes and requirements. API keys are read from `OPENROUTER_API_KEY` or a hidden prompt; no credentials are committed. Local model runs require model access and a CUDA GPU. The aggregate tables can be regenerated without model downloads or API calls:

```bash
python Code/attribution/make_tables.py
```

## Provenance and limitations

The source project contains additional experiments not part of this package. The results here were computed by the v2 code in that project. Moving the historical paraphrase/embedding transport to OpenRouter preserves the transformation, feature and classifier procedures, but any newly requested paid responses can differ from the historical provider's cached responses. The original five-fold aggregate tables are preserved in `Results/`; the historical transformed-text and paraphrase cache is not part of this package.
