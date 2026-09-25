"""Tabulate the frozen v2 five-fold out-of-fold estimates, including companion views."""
from pathlib import Path
import argparse
import pandas as pd

VIEWS = ["T0", "T1", "T2", "T3", "P1", "P2", "P1_star", "P2_star"]
FEATURES = ["behavioral", "stylometric", "tfidf", "embedding", "centered_embedding", "combined"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=Path(__file__).resolve().parents[2] / "Results" / "final_summary.csv")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "Results" / "tables")
    args = parser.parse_args()
    rows = pd.read_csv(args.summary)
    rows = rows[(rows.task == "headline_8way") & rows.view.isin(VIEWS)]
    args.out.mkdir(parents=True, exist_ok=True)
    for metric in ("accuracy", "macro_f1"):
        for clf in ("lr", "mlp1"):
            data = rows[rows.classifier == clf]
            table = data.pivot(index="view", columns="feature", values=metric).reindex(index=VIEWS, columns=FEATURES)
            if table.isna().any().any():
                raise ValueError(f"Missing v2 cell in {metric}/{clf}")
            table.to_csv(args.out / f"eight_view_{metric}_{clf}.csv", float_format="%.6f")
            percent = (table * 100).round(2)
            lines = ["| View | " + " | ".join(FEATURES) + " |", "| --- | " + " | ".join(["---:"] * len(FEATURES)) + " |"]
            for view in VIEWS:
                lines.append("| " + view + " | " + " | ".join(f"{percent.loc[view, feature]:.2f}" for feature in FEATURES) + " |")
            (args.out / f"eight_view_{metric}_{clf}.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
