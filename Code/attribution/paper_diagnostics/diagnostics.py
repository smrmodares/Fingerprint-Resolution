"""Matched-view analyses in Figure 2 and Appendix K. No generation or API access."""

import argparse
import json
import sys
import warnings
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V2 = HERE.parent / "experiment_01_v2"
sys.path.insert(0, str(HERE.parent / "experiment_01"))
sys.path.insert(0, str(V2))
from exp1 import data as source
from exp1.features import FeatureSpace, PosCache
from revised_transforms import cumulative_views_v2

CFG = json.loads((V2 / "config.json").read_text())
REPS = tuple(CFG["representatives"].values())
VIEWS = ("T0", "T1", "T2", "T3", "P1", "P2", "P1_star", "P2_star")
GROUPS = ("behavioral", "stylometric", "tfidf", "embedding")
SEED = 20260905


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def operator(n):
    eye = np.eye(2**n)
    return np.stack(
        [
            sum(
                (eye[m + (1 << i)] - eye[m]) / (n * comb(n - 1, m.bit_count()))
                for m in range(2**n)
                if not m & (1 << i)
            )
            for i in range(n)
        ],
        axis=1,
    )


def fit(x, y):
    # Fixed regularization for the diagnostic fits.
    for limit in (1000, 5000):
        clf = LogisticRegression(solver="lbfgs", C=1.0, max_iter=limit, tol=1e-5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(x, y)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            continue
        w = clf.coef_
        b = clf.intercept_
        if len(w) == 1:
            w = np.vstack([-w / 2, w / 2])
            b = np.r_[-b / 2, b / 2]
        require(np.isfinite(w).all() and np.isfinite(b).all(), "Nonfinite model")
        return w - w.mean(axis=0), b - b.mean(), int(max(clf.n_iter_))
    raise RuntimeError("Unconverged L-BFGS fit. Checkpoint withheld.")


def norm(x):
    return normalize(sparse.csr_matrix(x, dtype=np.float64))


def perm_scores(x, w, b, columns, orders):
    # Change values before row normalization. Keep all other raw coordinates.
    part = x[:, columns]
    contrib = part @ w[:, columns].T
    rest = x @ w.T - contrib
    square = np.asarray(part.multiply(part).sum(axis=1)).ravel()
    rem = np.maximum(0, np.asarray(x.multiply(x).sum(axis=1)).ravel() - square)
    rem[x.getnnz(axis=1) == part.getnnz(axis=1)] = 0
    for order in orders:
        scale = np.sqrt(rem + square[order])
        yield (rest + contrib[order]) / np.where(scale > 0, scale, 1)[:, None] + b


def prepare(frame, folds, models):
    """Use the same complete prompt blocks in every view and every comparison."""
    frame = frame[frame.model.isin(models) & frame.prompt_key.isin(folds.index)]
    idx = pd.MultiIndex.from_product(
        [sorted(folds.index), models], names=["prompt_key", "model"]
    )
    frame = (
        frame.set_index(["prompt_key", "model"], verify_integrity=True)
        .reindex(idx)
        .reset_index()
    )
    require(
        frame.text.notna().all() and frame.text.str.strip().ne("").all(),
        "Missing response in a matched prompt block",
    )
    expected = frame.prompt_key.map(folds)
    if "fold" in frame:
        require(
            frame.fold.astype(int).equals(expected), "View disagrees with prompt folds"
        )
    frame["fold"] = expected
    return frame


def inputs(root):
    raw, prompts, _ = source.load_all_raw(root, dict(CFG, all_models=list(REPS)))
    folds = source.make_folds(
        prompts, CFG["seed"], set(), source.duplicate_prompt_report(prompts)
    )
    require(
        len(folds) == 799
        and folds.prompt_key.is_unique
        and set(folds.fold) == set(range(5)),
        "Expected 799 prompts in five v2 folds",
    )
    return prepare(
        raw.rename(columns={"response": "text"}),
        folds.set_index("prompt_key").fold,
        REPS,
    )


def load_view(raw, view, derived, root, need_vectors):
    if view == "T0":
        frame = raw.copy()
        if need_vectors:
            vectors, missing = source.attach_raw_embeddings(
                frame.rename(columns={"text": "response"}), root, CFG
            )
            require(not missing, "Missing raw embeddings")
            frame["_embedding"] = frame.row_key.map(vectors)
    else:
        path = derived / "texts" / (view + ".csv.gz")
        if not path.exists() and view in ("T1", "T2", "T3") and not need_vectors:
            frame = raw.copy()
            frame["text"] = [cumulative_views_v2(s, CFG)[view] for s in raw.text]
            require(
                frame.text.fillna("").str.strip().ne("").all(),
                "Empty transformed response",
            )
            return frame
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        require(
            frame.view.eq(view).all()
            and frame.row_key.is_unique
            and (frame.row_key == frame.prompt_key + "|" + frame.model).all()
            and (frame.prompt_key == frame.dataset + "|" + frame.prompt_id).all(),
            "Invalid view keys",
        )
        folds = raw.drop_duplicates("prompt_key").set_index("prompt_key").fold
        frame = prepare(frame, folds, REPS)
        if need_vectors:
            lookup = {}
            for ds in CFG["datasets"]:
                # Trusted v2 exports use object arrays for row_keys.
                with np.load(
                    derived / "embeddings" / view / (ds + ".npz"), allow_pickle=True
                ) as z:
                    keys = z["row_keys"].astype(str)
                    vec = z["embeddings"]
                    require(
                        z["success_mask"].all()
                        and len(keys) == len(set(keys)) == len(vec)
                        and set(keys) == set(frame.loc[frame.dataset == ds, "row_key"]),
                        f"Unmatched {view}/{ds} vectors",
                    )
                    lookup.update(zip(keys, vec))
            frame["_embedding"] = frame.row_key.map(lookup)
    if need_vectors:
        x = np.stack(frame._embedding)
        require(
            x.shape == (len(frame), CFG["embedding_dim"])
            and np.isfinite(x).all()
            and (np.linalg.norm(x, axis=1) > 0).all(),
            "Invalid embeddings",
        )
    return frame


def shapley(scores):
    """Mask zero represents chance. Remaining bits follow GROUPS."""
    x = np.asarray(scores, dtype=float)
    require(x.shape == (16,) and np.isfinite(x).all(), "Expected all 16 mask scores")
    phi = x @ operator(4)
    np.testing.assert_allclose(phi.sum(), x[-1] - x[0], atol=1e-10)
    return phi


def rank_cues(folds, models):
    rows = []
    for kind in ("word", "char", "pos"):
        vocab = [fold[kind] for fold in folds]
        terms = np.unique(np.concatenate([v[0] for v in vocab]))
        weights = np.zeros((len(folds), len(models), len(terms)))
        for i, (names, w) in enumerate(vocab):
            weights[i][:, np.searchsorted(terms, names)] = w
        for i, model in enumerate(models):
            means = weights[:, i].mean(0)
            for rank, j in enumerate(np.argsort(-means)[:5], 1):
                if means[j] <= 0:
                    break
                rows.append(
                    dict(
                        model=model,
                        kind=kind,
                        rank=rank,
                        feature=json.dumps(str(terms[j])),
                        mean_coef=means[j],
                        positive_folds=int((weights[:, i, j] > 0).sum()),
                    )
                )
    return pd.DataFrame(rows)


def overlap(patterns):
    # Counter preserves first occurrence, breaking ties by rank then position.
    counts = Counter()
    for s in patterns:
        counts.update(dict.fromkeys((s[i : i + 3] for i in range(len(s) - 2)), 1))
    return counts.most_common(1)[0]


def analyze(frame, models, view, analyses, pos=None):
    k = len(models)
    require(
        frame.model.tolist() == list(models) * frame.prompt_key.nunique()
        and (
            frame.prompt_key.to_numpy().reshape(-1, k)
            == frame.prompt_key.to_numpy()[::k, None]
        ).all(),
        "Expected complete, prompt-major blocks",
    )
    require(frame.groupby("prompt_key").fold.nunique().eq(1).all(), "Prompt leakage")
    y = np.arange(len(frame)) % k
    scores = np.zeros(16)
    scores[0] = len(y) / k
    lexical = np.zeros(3)
    behavior = np.zeros(3)
    coefficients = []
    for fold in sorted(frame.fold.unique()):
        test = frame.fold.to_numpy() == fold
        train, held = frame[~test], frame[test]
        labels, target = y[~test], y[test]
        train_blocks, test_blocks, coef = [], [], {}

        def evaluate(a, x):
            w, b, _ = fit(a, labels)
            return int(((x @ w.T + b).argmax(1) == target).sum()), w, b

        for bit, group in enumerate(GROUPS):
            if "shapley" not in analyses and not (
                (group == "tfidf" and ("lexical" in analyses or "cues" in analyses))
                or (group == "stylometric" and "cues" in analyses)
                or (group == "behavioral" and "word_count" in analyses)
            ):
                continue
            fs = FeatureSpace(group, CFG, pos)
            a = sparse.csr_matrix(fs.fit_transform(train), dtype=float)
            x = sparse.csr_matrix(fs.transform(held), dtype=float)
            a.eliminate_zeros()
            x.eliminate_zeros()
            train_blocks.append(norm(a))
            test_blocks.append(norm(x))
            hits, w, b = evaluate(train_blocks[-1], test_blocks[-1])
            scores[1 << bit] += hits
            if group == "tfidf":
                words = fs.word_vec.get_feature_names_out()
                cut = len(words)
                if "lexical" in analyses:
                    lexical[0] += hits
                    for i, sl in enumerate((slice(None, cut), slice(cut, None)), 1):
                        lexical[i] += evaluate(norm(a[:, sl]), norm(x[:, sl]))[0]
                if "cues" in analyses:
                    coef["word"] = words, w[:, :cut]
                    coef["char"] = fs.char_vec.get_feature_names_out(), w[:, cut:]
            if group == "stylometric" and "cues" in analyses:
                names = fs.pos_vec.get_feature_names_out()
                coef["pos"] = names, w[:, -len(names) :]
            if group == "behavioral" and "word_count" in analyses:
                # Coordinate zero is word count in exp1.features.behavioral_features.
                require(a.shape[1] == 25, "Unexpected behavioral feature layout")
                rng = np.random.default_rng(SEED + fold)
                orders = [
                    np.arange(len(target)) // k * k
                    + rng.random((len(target) // k, k)).argsort(1).ravel()
                    for _ in range(20)
                ]
                shuffled = np.mean(
                    [
                        (s.argmax(1) == target).sum()
                        for s in perm_scores(x, w, b, [0], orders)
                    ]
                )
                removed = evaluate(norm(a[:, 1:]), norm(x[:, 1:]))[0]
                behavior += [hits, hits - shuffled, hits - removed]
        coefficients.append(coef)
        if "shapley" in analyses:
            for mask in range(1, 16):
                if mask.bit_count() == 1:
                    continue

                def stack(blocks):
                    return sparse.hstack(
                        [z for j, z in enumerate(blocks) if mask & (1 << j)],
                        format="csr",
                    )

                scores[mask] += evaluate(stack(train_blocks), stack(test_blocks))[0]
    result = {}
    if "shapley" in analyses:
        scores /= len(y)
        result["coalitions"] = pd.DataFrame(
            dict(view=view, mask=np.arange(16), accuracy=scores)
        )
        result["shapley"] = pd.DataFrame(
            dict(view=view, group=GROUPS, contribution_pp=100 * shapley(scores))
        )
    if "lexical" in analyses:
        result["lexical"] = pd.DataFrame(
            [
                dict(
                    view=view,
                    **dict(
                        zip(
                            ("both_pct", "word_pct", "character_pct"),
                            lexical * 100 / len(y),
                        )
                    ),
                )
            ]
        )
    if "word_count" in analyses:
        result["word_count"] = pd.DataFrame(
            [
                dict(
                    view=view,
                    **dict(
                        zip(
                            ("baseline_pct", "shuffle_drop_pp", "refit_drop_pp"),
                            behavior * 100 / len(y),
                        )
                    ),
                )
            ]
        )
    if "cues" in analyses:
        result["top_five"] = rank_cues(coefficients, models)
        result["overlap"] = summarize_overlap(result["top_five"])
    return result


def summarize_overlap(top):
    rows = []
    for model, d in top[top.kind == "char"].groupby("model"):
        tri, count = overlap(d.sort_values("rank").feature.map(json.loads))
        rows.append(dict(model=model, trigram=json.dumps(tri), count=count))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "analysis", choices=["all", "lexical", "shapley", "cues", "word_count"]
    )
    parser.add_argument("--derived", type=Path, default=V2 / "data")
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    parser.add_argument("--views", nargs="+", choices=VIEWS)
    args = parser.parse_args()
    plan = {
        "lexical": ("T3", "P2"),
        "shapley": VIEWS,
        "cues": ("T0",),
        "word_count": ("T0",),
    }
    jobs = {
        v: [a for a, vs in plan.items() if v in vs and args.analysis in ("all", a)]
        for v in VIEWS
        if not args.views or v in args.views
    }
    if any(not j for j in jobs.values()):
        if args.views:
            parser.error("Requested view is outside the paper analysis")
        jobs = {v: j for v, j in jobs.items() if j}
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        raw = inputs(ROOT)
        for view, analyses in jobs.items():
            print(view, analyses, flush=True)
            frame = load_view(raw, view, args.derived, ROOT, "shapley" in analyses)
            pos = (
                PosCache(args.out / "pos.sqlite3")
                if set(analyses) & {"cues", "shapley"}
                else None
            )
            try:
                results = analyze(frame, REPS, view, analyses, pos)
                for name, table in results.items():
                    table.to_csv(args.out / f"{view}_{name}.csv", index=False)
            finally:
                if pos:
                    pos.close()


if __name__ == "__main__":
    main()
