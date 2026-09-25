# Publication-code smoke checks

Run from the repository root. These checks do not modify the publication data,
saved experiment configuration, or Results tables.

## Local checks (no GPU or API key)

```bash
python -m pip install -r Code/attribution/requirements.txt
python Code/smoke/test_offline.py
```

This uses a mocked **single OpenRouter generation** to verify request settings,
response validation and the CSV checkpoint. It exercises the P1 and P2
OpenRouter request shapes, T0–T3 and the severe paraphrase view. It builds all
six feature matrices and runs the actual LR and MLP1 code on a synthetic
eight-class, five-fold sample. Test-only classifier fitting uses one MLP epoch
and one entry from the *existing* LR grid. It also checks the saved-results
table generator separately:

```bash
python Code/attribution/make_tables.py --summary Results/final_summary.csv \
  --out Code/smoke/runs/table_check
```

The POS matrix check uses a local stub; for a full publication run, install the
spaCy English model (`python -m spacy download en_core_web_sm`). The mock API
response and synthetic embeddings verify plumbing, not external service or
embedding quality.

## Live one-item checks on the CUDA server

```bash
python -m pip install -r Code/api_generation/requirements.txt
python -m pip install -r Code/attribution/requirements.txt
python -m pip install -r Code/lora/requirements.txt
python -m pip install -r Code/teacher_student/requirements.txt
python Code/smoke/run_live.py --phase all
```

Set `OPENROUTER_API_KEY` in the shell, or enter it at the hidden prompt. A
Hugging Face token may be needed for the selected models (`HF_TOKEN`). The
four phases run independently and record PASS/FAIL in
`Code/smoke/runs/<timestamp>/report.json`:

| Phase | Live work |
| --- | --- |
| `offline` | The mock and five-fold checks above. |
| `lora` | One Qwen3-8B adapter, 32 short synthetic training examples (two gradient-accumulation steps; the first uses zero learning rate during warmup), **one epoch**, then one adapter generation and scaling sanity check. |
| `teacher` | One Gemma-2-2B student generation through the original local generator. |
| `api` | One GPT-4.1 generation through the original campaign's request and CSV checkpoint functions, with original temperature 1, top-p .9 and max tokens 2048. |

Run a phase separately with `--phase offline`, `lora`, `teacher`, or `api`.
The LoRA training and both local generations use the source project's model
identifiers and training/generation settings. Only the **number of examples**
is reduced for the smoke run. The first optimizer step has zero learning rate because of the frozen warmup schedule; the second updates the adapter. The LoRA phase records the adapter's training
loss and weight-change norms in `adapter_metrics.json`; a zero learned delta
fails before the model is reloaded. The API phase issues one paid completion request
after a metadata lookup, and reports its returned cost. If it fails, subsequent
phases still report independently. Outputs remain under ignored `runs/`; no
production CSVs or experiment results are overwritten. The full eight-view
campaign, all 16 models and all datasets remain a separate reproduction run.
