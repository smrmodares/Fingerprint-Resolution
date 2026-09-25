# Attribution and transformations

The v2 protocol is in `experiment_01_v2/config.json`; this is the authoritative Experiment 1 version. `experiment_01/exp1/` and its `main.py` are imported implementation dependencies, not a competing experiment. The OpenRouter transport in `revised_provider_openrouter.py` accepts `OPENROUTER_API_KEY` or prompts securely for it.

Install dependencies and run the original eight-way v2 pipeline from the repository root:

```bash
python -m pip install -r Code/attribution/requirements.txt
python Code/attribution/experiment_01_v2/main_fast.py --repo-root . --yes-api --no-push
python Code/attribution/make_tables.py \
  --summary Code/attribution/experiment_01_v2/results/final_summary.csv \
  --out Code/attribution/experiment_01_v2/results/tables
```

The classifier imports the existing `exp1` prompt alignment, feature extraction and prompt-grouped five-fold cross-validation. Its v2 configuration freezes the representatives, LR C search, MLP dimensions/training, lexical vectorizer, combined block normalization and eight view definitions. `T1` adaptively crops both ends of a response; `T2` removes formatting from T1; `T3` performs stronger surface scrubbing after T2. `P1` partially paraphrases selected sentences in one controlled OpenRouter request per response; `P2` paraphrases the entire response. `P1_star` and `P2_star` additionally apply the v2 severe surface view to their corresponding paraphrases. The files in `transformations/` expose each view by name; the controlled paraphrase calls and validation remain in `revised_api_batched.py`.

Inputs are `Data/prompts`, `Data/generation_outputs`, and `Data/embeddings`. The loader aligns outputs by dataset/model/prompt ID and requires raw embedding NPZs for embedding-bearing features. Generated local views, paraphrases, embeddings, fold manifest, out-of-fold predictions and tables are written under `experiment_01_v2/`. Fresh paraphrase/embedding calls incur OpenRouter charges and may not reproduce the exact cached historical response text. `--stop-after-data` generates views before classifier fitting. Do not use the old v1 `main.py` as the publication runner.

The default config lists all 16 source model outputs and selects eight family representatives for the headline task. Its `all_models` and `representatives` fields are the exact source tags; for a targeted comparison, set those fields to the desired available model tags and run the same classifier machinery. The historical within-family analyses in the default run require the full 16-model inventory.
