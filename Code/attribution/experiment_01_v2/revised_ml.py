from __future__ import annotations
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import accuracy_score, f1_score

from exp1.common import atomic_csv, atomic_json
from exp1.features import FeatureSpace, centered_embeddings
from exp1.ml import fit_predict_fold as fit_predict_fold_cpu, inner_prompt_split

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None
    nn = None
    F = None


DEFAULT_GPU_LR_FEATURES = {"embedding", "centered_embedding", "combined"}
GPU_LR_BACKEND = "torch_cuda_lr_lbfgs"


def cuda_available() -> bool:
    return bool(torch is not None and torch.cuda.is_available())


def _gpu_lr_features(cfg: dict) -> set[str]:
    return set(map(str, cfg.get("lr_gpu_features", sorted(DEFAULT_GPU_LR_FEATURES))))


def _use_gpu_lr(feature_name: str, classifier_name: str, cfg: dict) -> bool:
    return classifier_name == "lr" and feature_name in _gpu_lr_features(cfg)


def backend_summary() -> dict:
    if not cuda_available():
        return {
            "mlp1_backend": "sklearn_cpu_fallback",
            "lr_embedding_backend": "unavailable_no_cuda",
            "cuda": False,
        }
    return {
        "mlp1_backend": "torch_cuda",
        "lr_embedding_backend": GPU_LR_BACKEND,
        "cuda": True,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
    }


def _dense32(x):
    if sp.issparse(x):
        return x.toarray().astype(np.float32, copy=False)
    return np.asarray(x, dtype=np.float32)


def _labels(y, classes):
    mp = {c: i for i, c in enumerate(classes)}
    return np.asarray([mp[str(v)] for v in y], dtype=np.int64)


def _new_torch_mlp(din: int, nclasses: int, cfg: dict, seed: int):
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    hidden = int(cfg["mlp"]["hidden1"][0])
    return nn.Sequential(
        nn.Linear(int(din), hidden),
        nn.ReLU(),
        nn.Linear(hidden, int(nclasses)),
    )


def _train_epochs(model, X, y, cfg, epochs: int, seed: int):
    device = torch.device("cuda")
    X = torch.as_tensor(_dense32(X), dtype=torch.float32, device=device)
    y = torch.as_tensor(np.asarray(y, dtype=np.int64), dtype=torch.long, device=device)
    model = model.to(device)
    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["mlp"]["lr"]),
        weight_decay=float(cfg["mlp"]["weight_decay"]),
    )
    loss_fn = nn.CrossEntropyLoss()
    bs = int(cfg["mlp"]["batch_size"])
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 7919)
    model.train()
    for _ in range(int(epochs)):
        order = torch.randperm(len(X), generator=gen, device=device)
        for idx in order.split(bs):
            opt.zero_grad(set_to_none=True)
            logits = model(X[idx])
            loss = loss_fn(logits, y[idx])
            loss.backward()
            opt.step()
    return model, X, y


def _predict_torch(model, X):
    device = torch.device("cuda")
    X = torch.as_tensor(_dense32(X), dtype=torch.float32, device=device)
    model.eval()
    out = []
    bs = 2048
    with torch.inference_mode():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(model(X[i:i + bs]), dim=1).float().cpu().numpy())
    return np.vstack(out)


def select_mlp_epochs_gpu(train_df, feature_name, cfg, pos_cache, outer_fold):
    trmask, vmask = inner_prompt_split(train_df, cfg["seed"], outer_fold)
    a = train_df.iloc[np.flatnonzero(trmask)].reset_index(drop=True)
    b = train_df.iloc[np.flatnonzero(vmask)].reset_index(drop=True)
    fs = FeatureSpace(feature_name, cfg, pos_cache)
    Xa = fs.fit_transform(a)
    Xb = fs.transform(b)
    classes = np.unique(train_df.label.astype(str))
    ya = _labels(a.label.astype(str).to_numpy(), classes)
    yb_txt = b.label.astype(str).to_numpy()

    device = torch.device("cuda")
    Xa_t = torch.as_tensor(_dense32(Xa), dtype=torch.float32, device=device)
    Xb_t = torch.as_tensor(_dense32(Xb), dtype=torch.float32, device=device)
    ya_t = torch.as_tensor(ya, dtype=torch.long, device=device)
    model = _new_torch_mlp(Xa_t.shape[1], len(classes), cfg, int(cfg["seed"]) + outer_fold).to(device)
    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["mlp"]["lr"]),
        weight_decay=float(cfg["mlp"]["weight_decay"]),
    )
    loss_fn = nn.CrossEntropyLoss()
    bs = int(cfg["mlp"]["batch_size"])
    gen = torch.Generator(device=device)
    gen.manual_seed(int(cfg["seed"]) + 7919 + outer_fold)

    best_epoch = 1
    best = -np.inf
    bad = 0
    patience = int(cfg["mlp"]["patience"])
    max_epochs = int(cfg["mlp"]["max_epochs"])
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(Xa_t), generator=gen, device=device)
        for idx in order.split(bs):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xa_t[idx]), ya_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            pred_idx = model(Xb_t).argmax(dim=1).cpu().numpy()
        pred = classes[pred_idx]
        score = f1_score(yb_txt, pred, average="macro")
        if score > best + 1e-5:
            best = float(score)
            best_epoch = int(epoch)
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break

    del Xa_t, Xb_t, ya_t, model, opt
    torch.cuda.empty_cache()
    return best_epoch


def fit_predict_fold_gpu(train_df, test_df, feature_name, cfg, pos_cache, outer_fold):
    epochs = select_mlp_epochs_gpu(train_df, feature_name, cfg, pos_cache, outer_fold)
    tune = {"epochs": int(epochs), "backend": "torch_cuda"}
    fs = FeatureSpace(feature_name, cfg, pos_cache)
    Xtr = fs.fit_transform(train_df)
    Xte = fs.transform(test_df)
    classes = np.unique(train_df.label.astype(str))
    ytr = _labels(train_df.label.astype(str).to_numpy(), classes)

    seed = int(cfg["seed"]) + outer_fold + 5000
    model = _new_torch_mlp(Xtr.shape[1], len(classes), cfg, seed)
    model, _, _ = _train_epochs(model, Xtr, ytr, cfg, epochs, seed)
    probs = _predict_torch(model, Xte)
    pred = classes[probs.argmax(axis=1)]

    del model
    torch.cuda.empty_cache()
    return pred.astype(str), probs, classes.astype(str), tune


def _fit_torch_lr_tensor(X_t, y_t, nclasses: int, C: float, cfg: dict):
    """Fit multinomial L2 logistic regression on CUDA with full-batch LBFGS.

    The objective matches sklearn's C convention after mean-loss scaling:
        mean(multinomial cross entropy) + ||W||^2 / (2 * C * n_samples)
    The intercept is not regularized. Parameters start at zero, making the fit
    deterministic for a fixed matrix and optimizer settings.
    """
    if not cuda_available():
        raise RuntimeError("CUDA is required for the configured GPU logistic regression backend")
    if float(C) <= 0:
        raise ValueError(f"C must be positive, got {C}")

    model = nn.Linear(int(X_t.shape[1]), int(nclasses), bias=True).to(X_t.device)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()

    max_iter = int(cfg.get("lr_gpu_max_iter", 160))
    max_eval = int(cfg.get("lr_gpu_max_eval", max(200, max_iter * 2)))
    tol_grad = float(cfg.get("lr_gpu_tolerance_grad", 1e-6))
    tol_change = float(cfg.get("lr_gpu_tolerance_change", 1e-9))
    history = int(cfg.get("lr_gpu_history_size", 20))

    opt = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=max_iter,
        max_eval=max_eval,
        tolerance_grad=tol_grad,
        tolerance_change=tol_change,
        history_size=history,
        line_search_fn="strong_wolfe",
    )
    n = int(len(y_t))
    l2_strength = 1.0 / (float(C) * float(n))
    closure_calls = 0

    def closure():
        nonlocal closure_calls
        opt.zero_grad(set_to_none=True)
        logits = model(X_t)
        data_loss = F.cross_entropy(logits, y_t, reduction="mean")
        penalty = 0.5 * l2_strength * model.weight.square().sum()
        loss = data_loss + penalty
        loss.backward()
        closure_calls += 1
        return loss

    opt.step(closure)
    with torch.inference_mode():
        logits = model(X_t)
        final_data_loss = F.cross_entropy(logits, y_t, reduction="mean")
        final_penalty = 0.5 * l2_strength * model.weight.square().sum()
        final_objective = final_data_loss + final_penalty

    stats = {
        "optimizer": "torch.optim.LBFGS",
        "objective": "mean_multinomial_cross_entropy_plus_l2_over_2Cn",
        "C": float(C),
        "max_iter": max_iter,
        "closure_calls": int(closure_calls),
        "final_objective": float(final_objective.detach().cpu()),
        "dtype": "float32",
    }
    del opt
    return model, stats


def select_lr_C_gpu(train_df, feature_name, cfg, pos_cache, outer_fold):
    """Select C on the same prompt-grouped inner split used by CPU LR."""
    trmask, vmask = inner_prompt_split(train_df, cfg["seed"], outer_fold)
    a = train_df.iloc[np.flatnonzero(trmask)].reset_index(drop=True)
    b = train_df.iloc[np.flatnonzero(vmask)].reset_index(drop=True)
    fs = FeatureSpace(feature_name, cfg, pos_cache)
    Xa = fs.fit_transform(a)
    Xb = fs.transform(b)
    classes = np.unique(train_df.label.astype(str))
    ya = _labels(a.label.astype(str).to_numpy(), classes)
    yb_txt = b.label.astype(str).to_numpy()

    device = torch.device("cuda")
    Xa_t = torch.as_tensor(_dense32(Xa), dtype=torch.float32, device=device)
    Xb_t = torch.as_tensor(_dense32(Xb), dtype=torch.float32, device=device)
    ya_t = torch.as_tensor(ya, dtype=torch.long, device=device)

    best = None
    grid = []
    for C in cfg["lr_C_grid"]:
        model, fit_stats = _fit_torch_lr_tensor(Xa_t, ya_t, len(classes), float(C), cfg)
        model.eval()
        with torch.inference_mode():
            pred_idx = model(Xb_t).argmax(dim=1).cpu().numpy()
        pred = classes[pred_idx]
        score = float(f1_score(yb_txt, pred, average="macro"))
        grid.append({"C": float(C), "macro_f1": score, **fit_stats})
        cand = (score, -abs(np.log10(float(C))), float(C))
        if best is None or cand > best[0]:
            best = (cand, float(C))
        del model

    del Xa_t, Xb_t, ya_t
    torch.cuda.empty_cache()
    if best is None:
        raise RuntimeError("GPU LR C selection produced no candidate")
    return best[1], grid


def fit_predict_fold_lr_gpu(train_df, test_df, feature_name, cfg, pos_cache, outer_fold):
    """Tune C on inner prompts, then refit the chosen LR on the full outer train fold."""
    C, selection_grid = select_lr_C_gpu(train_df, feature_name, cfg, pos_cache, outer_fold)
    fs = FeatureSpace(feature_name, cfg, pos_cache)
    Xtr = fs.fit_transform(train_df)
    Xte = fs.transform(test_df)
    classes = np.unique(train_df.label.astype(str))
    ytr = _labels(train_df.label.astype(str).to_numpy(), classes)

    device = torch.device("cuda")
    Xtr_t = torch.as_tensor(_dense32(Xtr), dtype=torch.float32, device=device)
    Xte_t = torch.as_tensor(_dense32(Xte), dtype=torch.float32, device=device)
    ytr_t = torch.as_tensor(ytr, dtype=torch.long, device=device)
    model, final_fit = _fit_torch_lr_tensor(Xtr_t, ytr_t, len(classes), C, cfg)
    model.eval()
    with torch.inference_mode():
        probs = torch.softmax(model(Xte_t), dim=1).float().cpu().numpy()
    pred = classes[probs.argmax(axis=1)]

    tune = {
        "C": float(C),
        "backend": GPU_LR_BACKEND,
        "selection_metric": "macro_f1",
        "C_grid": [float(x) for x in cfg["lr_C_grid"]],
        "selection_grid": selection_grid,
        "final_fit": final_fit,
    }

    del Xtr_t, Xte_t, ytr_t, model
    torch.cuda.empty_cache()
    return pred.astype(str), probs, classes.astype(str), tune


def evaluate_oof_fast(df, feature_name, classifier_name, cfg, pos_cache, task_id, view):
    needed = {"dataset", "prompt_id", "prompt_key", "row_key", "model", "fold", "label", "text", "_embedding"}
    miss = needed - set(df.columns)
    if miss:
        raise RuntimeError(f"{task_id}/{view}: missing columns {sorted(miss)}")

    gpu_lr = _use_gpu_lr(feature_name, classifier_name, cfg)
    if gpu_lr and not cuda_available():
        raise RuntimeError(
            f"{task_id}/{view}/{feature_name}/lr is configured for GPU LR, but CUDA is unavailable. "
            "Refusing CPU fallback because it would mix LR backends across views."
        )

    rec = []
    tuning = []
    for fold in range(int(cfg["outer_folds"])):
        train = df[df.fold != fold].reset_index(drop=True)
        test = df[df.fold == fold].reset_index(drop=True)
        if train.empty or test.empty:
            continue

        if gpu_lr:
            backend = GPU_LR_BACKEND
        elif classifier_name == "mlp1" and cuda_available():
            backend = "torch_cuda"
        else:
            backend = "sklearn_cpu"

        print(
            f"[ML-fast] task={task_id} view={view} feature={feature_name} clf={classifier_name} "
            f"backend={backend} fold={fold+1}/{cfg['outer_folds']} train={len(train)} test={len(test)}",
            flush=True,
        )

        if gpu_lr:
            pred, prob, classes, tune = fit_predict_fold_lr_gpu(
                train, test, feature_name, cfg, pos_cache, fold
            )
        elif classifier_name == "mlp1" and cuda_available():
            pred, prob, classes, tune = fit_predict_fold_gpu(
                train, test, feature_name, cfg, pos_cache, fold
            )
        else:
            pred, prob, classes, tune = fit_predict_fold_cpu(
                train, test, feature_name, classifier_name, cfg, pos_cache, fold
            )
            tune = {**tune, "backend": "sklearn_cpu"}

        tuning.append({"fold": fold, **tune})
        for i, r in enumerate(test.itertuples()):
            row = {
                "dataset": r.dataset,
                "prompt_id": r.prompt_id,
                "prompt_key": r.prompt_key,
                "row_key": r.row_key,
                "model": r.model,
                "label": str(r.label),
                "pred": str(pred[i]),
                "fold": fold,
                "task": task_id,
                "view": view,
                "feature": feature_name,
                "classifier": classifier_name,
            }
            for j, c in enumerate(classes):
                row["prob__" + c] = float(prob[i, j])
            rec.append(row)
    return pd.DataFrame(rec), tuning


def _oof_path(results: Path, stage: str, task: str, view: str, feature: str, clf: str):
    from exp1.common import model_slug
    safe = lambda x: model_slug(str(x))[:180]
    d = results / "oof_fast" / stage / safe(task)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{safe(view)}__{safe(feature)}__{safe(clf)}.csv.gz"


def _valid_oof(q: pd.DataFrame, df: pd.DataFrame, task: str, view: str, feature: str, clf: str) -> bool:
    needed = {"row_key", "label", "pred", "prompt_key", "model", "fold", "task", "view", "feature", "classifier"}
    if not needed.issubset(q.columns):
        return False
    expected = set(df.row_key.astype(str))
    if set(q.row_key.astype(str)) != expected or len(q) != len(df):
        return False
    if q.row_key.astype(str).duplicated().any():
        return False
    if set(q.task.astype(str)) != {str(task)}:
        return False
    if set(q.view.astype(str)) != {str(view)}:
        return False
    if set(q.feature.astype(str)) != {str(feature)}:
        return False
    if set(q.classifier.astype(str)) != {str(clf)}:
        return False

    expected_meta = df[["row_key", "label", "model", "fold", "prompt_key"]].copy()
    expected_meta["row_key"] = expected_meta.row_key.astype(str)
    expected_meta["label"] = expected_meta.label.astype(str)
    expected_meta["model"] = expected_meta.model.astype(str)
    expected_meta["prompt_key"] = expected_meta.prompt_key.astype(str)
    got_meta = q[["row_key", "label", "model", "fold", "prompt_key"]].copy()
    got_meta["row_key"] = got_meta.row_key.astype(str)
    got_meta["label"] = got_meta.label.astype(str)
    got_meta["model"] = got_meta.model.astype(str)
    got_meta["prompt_key"] = got_meta.prompt_key.astype(str)
    expected_meta = expected_meta.sort_values("row_key").reset_index(drop=True)
    got_meta = got_meta.sort_values("row_key").reset_index(drop=True)
    return expected_meta.equals(got_meta)


def _promote_preliminary_if_compatible(df, results, stage, task, view, feature, clf, path, tune_path):
    if not (
        stage == "final"
        and task == "headline_8way"
        and view in {"T0", "T1", "T2", "T3"}
        and feature in {"behavioral", "stylometric", "tfidf"}
    ):
        return None

    src = _oof_path(results, "preliminary_local", task, view, feature, clf)
    if not src.exists():
        return None
    try:
        q = pd.read_csv(src, compression="gzip")
    except Exception as e:
        print(f"[preliminary-reuse] cannot read {src}: {e}")
        return None
    if not _valid_oof(q, df, task, view, feature, clf):
        print(f"[preliminary-reuse] incompatible; will recompute {view}/{feature}/{clf}")
        return None

    atomic_csv(q, path, compression="gzip")
    src_tune = Path(str(src) + ".tuning.json")
    original_tuning = None
    if src_tune.exists():
        try:
            original_tuning = json.loads(src_tune.read_text(encoding="utf-8"))
        except Exception:
            original_tuning = None
    atomic_json(tune_path, {
        "reused_from_stage": "preliminary_local",
        "source_oof": str(src.relative_to(results)),
        "validated_exact_rows_labels_models_folds_prompts": True,
        "original_tuning": original_tuning,
    })
    print(
        f"[preliminary-reuse] promoted completed classifier output: "
        f"{view}/{feature}/{clf} -> final (no retraining)"
    )
    return q


def _tuning_is_gpu_lr(tune_path: Path) -> bool:
    if not tune_path.exists():
        return False
    try:
        data = json.loads(tune_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, list) or not data:
        return False
    backends = {str(x.get("backend", "")) for x in data if isinstance(x, dict)}
    return backends == {GPU_LR_BACKEND}


def _archive_existing_cpu_lr(results: Path, path: Path, tune_path: Path, stage, task, view, feature):
    """Preserve the already-computed CPU LR artifact before GPU replacement."""
    oof_root = results / "oof_fast"
    try:
        rel = path.relative_to(oof_root)
    except ValueError:
        rel = Path(stage) / str(task) / path.name
    archive_path = results / "oof_fast_archive_cpu_lr" / rel
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not archive_path.exists():
        shutil.copy2(path, archive_path)
    archive_tune = Path(str(archive_path) + ".tuning.json")
    if tune_path.exists() and not archive_tune.exists():
        shutil.copy2(tune_path, archive_tune)
    atomic_json(Path(str(archive_path) + ".archive.json"), {
        "reason": "replace_cpu_saga_with_consistent_gpu_lr_for_embedding_channels",
        "source_stage": str(stage),
        "source_task": str(task),
        "source_view": str(view),
        "source_feature": str(feature),
        "source_classifier": "lr",
        "original_oof": str(path),
        "archive_oof": str(archive_path),
        "preserved_not_deleted": True,
    })
    print(
        f"[GPU-LR migration] archived previous CPU LR: {path.relative_to(results.parent)} "
        f"-> {archive_path.relative_to(results.parent)}"
    )


def run_cell_fast(df, cfg, pos_cache, results, stage, task, view, feature, clf):
    path = _oof_path(results, stage, task, view, feature, clf)
    tune_path = Path(str(path) + ".tuning.json")
    pred = None

    if path.exists():
        try:
            q = pd.read_csv(path, compression="gzip")
            if _valid_oof(q, df, task, view, feature, clf):
                if _use_gpu_lr(feature, clf, cfg):
                    if _tuning_is_gpu_lr(tune_path):
                        pred = q
                        print(f"[resume-fast-v2 GPU-LR] {path.relative_to(results.parent)}")
                    else:
                        _archive_existing_cpu_lr(
                            results, path, tune_path, stage, task, view, feature
                        )
                        print(
                            f"[GPU-LR migration] recomputing {task}/{view}/{feature}/lr on CUDA "
                            "for backend consistency"
                        )
                else:
                    pred = q
                    print(f"[resume-fast-v2] {path.relative_to(results.parent)}")
        except Exception as e:
            print(f"[resume-fast-v2] could not reuse {path}: {e}")
            pred = None

    if pred is None:
        pred = _promote_preliminary_if_compatible(
            df, results, stage, task, view, feature, clf, path, tune_path
        )

    if pred is None:
        work = centered_embeddings(df) if feature == "centered_embedding" else df
        if feature in {"embedding", "centered_embedding", "combined"} and work["_embedding"].map(lambda x: x is None).any():
            raise RuntimeError(f"{task}/{view}/{feature}: missing embedding")
        pred, tuning = evaluate_oof_fast(work, feature, clf, cfg, pos_cache, task, view)
        atomic_csv(pred, path, compression="gzip")
        atomic_json(tune_path, tuning)

    acc = float(accuracy_score(pred.label.astype(str), pred.pred.astype(str)))
    mf1 = float(f1_score(pred.label.astype(str), pred.pred.astype(str), average="macro"))
    return {
        "stage": stage,
        "task": task,
        "view": view,
        "feature": feature,
        "classifier": clf,
        "accuracy": acc,
        "macro_f1": mf1,
        "n_rows": int(len(pred)),
        "n_prompts": int(pred.prompt_key.nunique()),
        "accuracy_lo": np.nan,
        "accuracy_hi": np.nan,
        "macro_f1_lo": np.nan,
        "macro_f1_hi": np.nan,
        "p_vs_exchangeable_chance": np.nan,
    }


def run_matrix_fast(df, cfg, pos_cache, results, stage, task, view, features, classifiers):
    rows = []
    total = len(features) * len(classifiers)
    done = 0
    t0 = time.time()
    for clf in classifiers:
        for feature in features:
            done += 1
            if done > 1:
                rate = (time.time() - t0) / (done - 1)
                eta = rate * (total - done + 1) / 60
                print(f"[matrix-fast] {done}/{total}; rough remaining {eta:.1f} min")
            rows.append(run_cell_fast(df, cfg, pos_cache, results, stage, task, view, feature, clf))
    return rows


def make_tables_fast(summary_df: pd.DataFrame, results: Path):
    tabdir = results / "tables"
    tabdir.mkdir(parents=True, exist_ok=True)
    h = summary_df[(summary_df.stage == "final") & (summary_df.task == "headline_8way")]
    order = ["T0", "T1", "T2", "T3", "P1", "P2"]
    for clf, g in h.groupby("classifier"):
        piv = g.pivot(index="view", columns="feature", values="accuracy").reindex(order)
        piv.to_csv(tabdir / f"headline_accuracy_{clf}.csv")
        (piv * 100).round(2).to_markdown(tabdir / f"headline_accuracy_{clf}.md")
        mf = g.pivot(index="view", columns="feature", values="macro_f1").reindex(order)
        mf.to_csv(tabdir / f"headline_macro_f1_{clf}.csv")

    w = summary_df[(summary_df.stage == "final") & summary_df.task.astype(str).str.startswith("within__")]
    for clf, g in w.groupby("classifier"):
        g.pivot_table(index="task", columns="feature", values="accuracy").to_csv(
            tabdir / f"within_family_raw_accuracy_{clf}.csv"
        )


def paired_point_deltas(results: Path, cfg: dict):
    rows = []
    comparisons = [("T1", "T0"), ("T2", "T1"), ("T3", "T2"), ("P1", "T0"), ("P2", "T0")]
    for clf in cfg["classifiers"]:
        for feature in cfg["feature_sets"]:
            for a, b in comparisons:
                pa = _oof_path(results, "final", "headline_8way", a, feature, clf)
                pb = _oof_path(results, "final", "headline_8way", b, feature, clf)
                if not pa.exists() or not pb.exists():
                    continue
                A = pd.read_csv(pa, compression="gzip")[["row_key", "prompt_key", "label", "pred"]]
                B = pd.read_csv(pb, compression="gzip")[["row_key", "label", "pred"]]
                M = A.merge(B, on=["row_key", "label"], suffixes=("_a", "_b"), validate="one_to_one")
                ca = (M.pred_a.astype(str) == M.label.astype(str)).astype(float)
                cb = (M.pred_b.astype(str) == M.label.astype(str)).astype(float)
                rows.append({
                    "classifier": clf,
                    "feature": feature,
                    "A": a,
                    "B": b,
                    "delta_accuracy": float((ca - cb).mean()),
                    "n_rows": int(len(M)),
                    "n_prompts": int(M.prompt_key.nunique()),
                })
    out = pd.DataFrame(rows)
    atomic_csv(out, results / "paired_transformation_point_deltas.csv")
    return out
