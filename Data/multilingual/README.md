# Multilingual generation data

This directory contains the Persian (`fa`) and Chinese (`zh`) CSVs from
`smrmodares/Fingerprint/multilingual experiment/data`:

| Source | Destination | Files |
| --- | --- | ---: |
| `generation_outputs/` | `generation_outputs/` | 64 CSVs (8 models × D1–D4 × 2 languages) |
| `prompts/` | `prompts/` | 8 CSVs (D1–D4 × 2 languages) |

The [source SHA manifest](source_sha_manifest.csv) records the original and
destination paths, byte sizes, and Git blob hashes of all 72 copied CSVs. Each
destination blob was verified against its source hash. The source repository
retains its copies.
