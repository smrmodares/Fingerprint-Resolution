# Multilingual experiment data

This directory preserves the Persian (`fa`) and Chinese (`zh`) data from
`smrmodares/Fingerprint`:

| Source | Destination | Files |
| --- | --- | ---: |
| `multilingual experiment/data/generation_outputs/` | `generation_outputs/` | 64 CSVs |
| `multilingual experiment/data/prompts/` | `prompts/` | 8 CSVs |
| `multilingual experiment/8way_experiment/data/` | `8way_experiment/` | 64 NPZ embeddings and 20 compressed text/paraphrase CSVs |

The [source SHA manifest](source_sha_manifest.csv) maps all 156 source files to
their destination paths, byte sizes, and Git blob hashes. It permits exact
verification without changing the experiment data. The original repositories
retain their copies.

On a machine with sibling `Fingerprint` and `Fingerprint-Resolution`
checkouts, run the resumable importer from the latter repository's root:

```bash
python Code/multilingual/import_data.py --source ../Fingerprint
```

It verifies files already present, copies missing files, and refuses to
overwrite files whose content differs from the source manifest.
