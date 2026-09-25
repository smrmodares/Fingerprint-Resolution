# Experiment 1 v2 results

`final_summary.csv` is the source run's five-fold out-of-fold summary. The `tables/headline_*` files preserve the source project's primary six-view tables; `tables/eight_view_*` additionally pivots the same saved rows for the companion `P1_star` and `P2_star` views. The values in these tables are proportions in CSV and percentages in Markdown. `tfidf` is the lexical feature family. No training or inference is performed by the table pivot.

Regenerate the eight-view tables with `python Code/attribution/make_tables.py` from the repository root. This does not require the response datasets. Reproducing the underlying classifications requires their matching prompt, response and embedding files plus OpenRouter access for any missing paraphrases or transformed-text embeddings.
