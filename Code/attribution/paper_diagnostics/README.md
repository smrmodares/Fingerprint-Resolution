# Signal resolution — Figure 2 and Appendix K

Run these English eight-way diagnostics from the repository root with Python 3.10+
and the dependencies in [the attribution instructions](../README.md). The scripts
read local data only. They never call a model API, train an adapter or push files.

```bash
python -m pip install -r Code/attribution/requirements.txt
D=Code/attribution/paper_diagnostics
python "$D/test_diagnostics.py"
python "$D/diagnostics.py" word_count
python "$D/diagnostics.py" lexical --views T3
```

These two experiments use the released CSVs. The lexical comparison can derive
T3 from raw text when the v2 export is absent. For POS features, install the
English spaCy model once with `python -m spacy download en_core_web_sm`.

```bash
python "$D/diagnostics.py" cues
python "$D/diagnostics.py" shapley --views T0
```

T0 Shapley additionally reads the released response embeddings. For the remaining
views, use the existing v2 exports. They are separate from the raw release.
The following commands assume they already exist.

```bash
python "$D/diagnostics.py" lexical --views P2
python "$D/diagnostics.py" shapley
# Alternatively, run all four analyses in a single pass.
python "$D/diagnostics.py" all --out "$D/outputs"
```

The default derived directory is `Code/attribution/experiment_01_v2/data`.
Use `--derived PATH` for an existing copy. Expect `texts/<view>.csv.gz`
and, for Shapley on edited views, `embeddings/<view>/D1.npz` through
`D4.npz`. Only use trusted v2 files as legacy NPZ keys use pickled arrays.
If necessary, the [v2 data preparation stage](../README.md) produces these files.
That separate stage can incur API costs and new paraphrases may differ from the
original responses. The diagnostic runner never regenerates missing paraphrases.
Use a separate output directory when changing the POS model to avoid stale tags.

## Protocol and output files

The eight representatives follow the v2 config order. The v2 duplicate filter and
seed assign 799 prompts to five folds, shared across models and edits. We require
complete blocks and verify exported folds. Each view is trained and evaluated
separately. Vocabularies and scalers are fit on training folds. These diagnostics
use L-BFGS with fixed C=1 and separate row L2 normalization of each block.
The tuned main-table accuracies use a different protocol. Accuracy is pooled
over held-out predictions. Scores ending in pct are percentages and pp denotes
percentage points.

| Paper result | CSVs in outputs/ | Computation |
| --- | --- | --- |
| Figure 2a | T3_lexical, P2_lexical | Refit on word, character and joint TF-IDF, normalizing after block selection. |
| Figure 2b | VIEW_coalitions, VIEW_shapley | Fit all 15 nonempty subsets per fold. Masks use bits 1 behavioral, 2 stylometric, 4 lexical, 8 semantic. Mask 0 is 0.125. Exact Shapley values sum to the full gain over chance. |
| Appendix K cue tables | T0_top_five, T0_overlap | Center weights across classes per fold. Average with zero for absent terms and rank the five largest positive coefficients per model and type. Character trigram counts measure overlap across patterns, with ties broken by rank and position. Feature strings use JSON escaping for whitespace. |
| Appendix K word count | T0_word_count | Shuffle word count within each held-out prompt 20 times before normalization, then separately remove it and refit. Both drops use the same full behavioral baseline. |

The output directory also holds a local POS cache. To rerun part of Figure 2b
use, for example, `python "$D/diagnostics.py" shapley --views T3 P2`.
