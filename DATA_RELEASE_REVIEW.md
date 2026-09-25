# Dataset release review

The destination currently contains code and aggregate v2 results. The source dataset inventory for the requested release is:

| Collection | D1–D4 files | Approximate CSV bytes |
| --- | ---: | ---: |
| Canonical API generations | 64 | 41.8 MB |
| Teacher/student generations | 24 | 21.3 MB |
| Controlled LoRA generations | 128 | 68.8 MB |
| Canonical prompt lists | 4 | 0.17 MB |

The 216 response CSVs were scanned before transfer. They contain 277 email-address occurrences (71 distinct strings across the combined outputs) and three key-shaped strings; the D4 prompt list also includes one email address. These patterns may be fictional examples or generated text, but publishing the original bytes would expose them. A redacted copy would change model output text and break exact alignment with the saved embeddings and original attribution estimates. The source output CSVs and prompt files therefore remain in the authoritative private repository for review, with no claim that the current checkout can rerun the original results.

The code and aggregate result files were scanned for the specified names, provider references, email addresses, and common secret-token patterns. They passed those checks. Before releasing the datasets, inspect the contact/key candidates and choose an exact-byte release with explicit authorization or a documented redaction plus recomputed embeddings/results. The same review applies to the binary raw embedding files needed for an exact rerun.
