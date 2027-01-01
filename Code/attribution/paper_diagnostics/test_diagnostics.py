"""Small offline tests. No downloaded model, remote data, or API key needed."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import diagnostics as d
import numpy as np
import pandas as pd


class FixedTags:
    def get_many(self, texts):
        return [
            "NOUN VERB ADJ NOUN" if "red" in t else "DET NOUN ADP ADV" for t in texts
        ]


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.models = ("A", "B", "C")
        self.folds = pd.Series({f"D1|{p}": p % 5 for p in range(15)})
        self.frame = pd.DataFrame(
            [
                dict(
                    model=m,
                    prompt_key=f"D1|{p}",
                    row_key=f"D1|{p}|{m}",
                    prompt_id=str(p),
                    dataset="D1",
                    text=f"{p} sample {word} {word} content " + "again " * i,
                    _embedding=np.array([i, p, i * p], float),
                )
                for p in range(15)
                for i, (m, word) in enumerate(
                    zip(self.models, ["red", "blue", "green"])
                )
            ]
        )
        self.frame = d.prepare(
            self.frame.sample(frac=1, random_state=3), self.folds, self.models
        )

    def test_alignment(self):
        for bad in (
            self.frame.iloc[:-1],
            pd.concat([self.frame, self.frame.iloc[:1]]),
            self.frame.assign(fold=0),
        ):
            with self.assertRaises(ValueError):
                d.prepare(bad, self.folds, self.models)

    def test_all_groups_and_refits(self):
        with d.threadpool_limits(limits=1):
            out = d.analyze(
                self.frame,
                self.models,
                "T0",
                ["lexical", "shapley", "word_count", "cues"],
                FixedTags(),
            )
        self.assertEqual(len(out["coalitions"]), 16)
        self.assertAlmostEqual(out["coalitions"].accuracy.iloc[0], 1 / 3)
        self.assertAlmostEqual(
            out["lexical"].both_pct[0], 100 * out["coalitions"].accuracy.iloc[4]
        )
        self.assertAlmostEqual(
            out["word_count"].baseline_pct[0], 100 * out["coalitions"].accuracy.iloc[1]
        )
        self.assertEqual(set(out["top_five"].kind), {"word", "char", "pos"})
        self.assertEqual(len(out["overlap"]), 3)

    def test_shapley_against_permutations(self):
        scores = np.random.default_rng(5).random(16)
        expected = np.zeros(4)
        for order in itertools.permutations(range(4)):
            mask = 0
            for bit in order:
                new = mask | (1 << bit)
                expected[bit] += scores[new] - scores[mask]
                mask = new
        np.testing.assert_allclose(d.shapley(scores), expected / 24)

    def test_word_count_shuffle_before_normalization(self):
        x = d.sparse.csr_matrix([[0.0, 0.0], [2.0, 1.0], [3.0, 0.0]])
        order = np.array([1, 2, 0])
        w = np.arange(6).reshape(3, 2)
        b = np.array([1.0, 2.0, 3.0])
        y = x.toarray()
        y[:, 0] = y[order, 0]
        np.testing.assert_allclose(
            next(d.perm_scores(x, w, b, [0], [order])), d.norm(y) @ w.T + b
        )

    def test_missing_terms_and_tie_breaks(self):
        one = (np.array(["abc"]), np.array([[2.0], [-2.0]]))
        two = (np.array(["def"]), np.array([[-1.0], [1.0]]))
        folds = [dict.fromkeys(["word", "char", "pos"], x) for x in [one, two]]
        top = d.rank_cues(folds, ["A", "B"])
        self.assertEqual(top.iloc[0].mean_coef, 1.0)
        self.assertEqual(json.loads(top.iloc[0].feature), "abc")
        self.assertEqual(d.overlap(["abcd", "bcde", "abcabc"]), ("abc", 2))

    def test_v2_exports(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(d, "REPS", self.models),
            patch.dict(d.CFG, datasets=["D1"], embedding_dim=3),
        ):
            base = Path(folder)
            (base / "texts").mkdir()
            (base / "embeddings/P2").mkdir(parents=True)
            df = self.frame.iloc[::-1]
            df.drop(columns="_embedding").assign(view="P2").to_csv(
                base / "texts/P2.csv.gz", index=False
            )

            def write(keys):
                np.savez(
                    base / "embeddings/P2/D1.npz",
                    row_keys=keys,
                    embeddings=np.stack(df._embedding) + 1,
                    success_mask=np.ones(len(df), bool),
                )

            write(df.row_key.to_numpy())
            result = d.load_view(self.frame, "P2", base, base, True)
            np.testing.assert_array_equal(
                np.stack(result._embedding), np.stack(self.frame._embedding) + 1
            )
            write(["invalid"] * len(df))
            with self.assertRaises(ValueError):
                d.load_view(self.frame, "P2", base, base, True)


if __name__ == "__main__":
    unittest.main()
