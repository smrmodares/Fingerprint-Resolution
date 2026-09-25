# Within-family extension data

These files come from `experiments/experiment_06_within_family_extension/data/` in the source Fingerprint repository. The 34 source files were copied without changing their bytes; `source_sha_manifest.csv` records the source and destination paths, byte counts, and matching Git blob hashes.

The following completed model outputs are in `Data/generation_outputs/D1` through `D4`, with response embeddings in `Data/embeddings/openai_text-embedding-3-small/responses/D1` through `D4`:

| Family | Added model | Comparison in the extension |
| --- | --- | --- |
| Anthropic | `anthropic/claude-sonnet-4` | Claude Haiku 4.5 |
| Gemini | `google/gemini-2.5-flash-lite` | Gemini 2.5 Flash |
| OpenAI | `openai/gpt-4.1-mini` | GPT-4.1 |

Each added model has 200 successful generations and 200 response embeddings in each of D1–D4, according to the source experiment's generation audit and embedding manifest. The original 16-model headline configuration and its saved results are unchanged.

Four `google/gemini-2.5-pro` CSVs were present in the source data but contain pending rows with empty responses. They are retained under `incomplete_generation_outputs/` to preserve the source files and must not be treated as usable model outputs.

The extension's four prompt-embedding NPZs are retained under `prompt_embeddings/` because their Git blobs differ from the already published prompt-embedding NPZs. The existing canonical prompt embeddings were not replaced. `embedding_manifest.csv` and `embedding_config.json` are exact copies from the extension; paths in the original manifest refer to its former source directory. The relocated response embeddings live under the shared `Data/embeddings/` paths listed in `source_sha_manifest.csv`.
