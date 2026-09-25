from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from exp1.common import atomic_json
from exp1.features import FeatureSpace as BaseFeatureSpace


COMBINED_PROTOCOL = "balanced_family_blocks_l2_v2"
COMBINED_BLOCKS = ("behavioral", "stylometric", "tfidf", "embedding")


def _unit_l2_rows(x):
    """L2-normalize one feature-family block row-wise without mixing blocks."""
    if sp.issparse(x):
        return normalize(x, norm="l2", axis=1, copy=True).astype(np.float32)
    arr = np.asarray(x, dtype=np.float32)
    return normalize(arr, norm="l2", axis=1, copy=True).astype(np.float32)


def _as_csr(x):
    if sp.issparse(x):
        return x.tocsr().astype(np.float32)
    return sp.csr_matrix(np.asarray(x, dtype=np.float32))


class BalancedCombinedFeatureSpace:
    """Block-balanced fusion of the four deployable standalone feature families.

    Each family is first fit exactly as in its standalone experiment using only
    the current training fold:
      - behavioral: train-fold StandardScaler;
      - stylometric: train-fold scaled dense style features + train-fold POS TF-IDF;
      - tfidf: train-fold word + character TF-IDF;
      - embedding: train-fold StandardScaler on text embeddings.

    The resulting *family representation* is then independently L2-normalized
    per example before concatenation. Consequently, a 1536-D embedding block
    cannot dominate the fused representation merely because it contains many
    more standardized coordinates than the lexical/surface blocks.

    Centered embeddings are deliberately excluded because they are a separate
    prompt-relative/transductive diagnostic rather than a deployable feature
    family.
    """

    def __init__(self, cfg: dict, pos_cache=None):
        self.cfg = cfg
        self.pos_cache = pos_cache
        self.spaces = {
            name: BaseFeatureSpace(name, cfg, pos_cache)
            for name in COMBINED_BLOCKS
        }
        self.block_dims = {}

    def _combine(self, blocks):
        normed = []
        for name, x in blocks:
            z = _unit_l2_rows(x)
            self.block_dims[name] = int(z.shape[1])
            normed.append(_as_csr(z))
        return sp.hstack(normed, format="csr", dtype=np.float32)

    def fit_transform(self, df):
        blocks = []
        for name in COMBINED_BLOCKS:
            blocks.append((name, self.spaces[name].fit_transform(df)))
        return self._combine(blocks)

    def transform(self, df):
        blocks = []
        for name in COMBINED_BLOCKS:
            blocks.append((name, self.spaces[name].transform(df)))
        return self._combine(blocks)


def feature_space_factory(name: str, cfg: dict, pos_cache=None):
    if str(name) == "combined":
        return BalancedCombinedFeatureSpace(cfg, pos_cache)
    return BaseFeatureSpace(name, cfg, pos_cache)


def _tuning_has_current_protocol(tune_path: Path) -> bool:
    if not tune_path.exists():
        return False
    try:
        data = json.loads(tune_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, list) or not data:
        return False
    entries = [x for x in data if isinstance(x, dict)]
    if not entries:
        return False
    return all(str(x.get("feature_protocol", "")) == COMBINED_PROTOCOL for x in entries)


def _archive_old_combined(results: Path, path: Path, tune_path: Path, stage, task, view, clf):
    """Move the old unbalanced Combined OOF/tuning artifacts into an archive."""
    oof_root = results / "oof_fast"
    try:
        rel = path.relative_to(oof_root)
    except ValueError:
        rel = Path(str(stage)) / str(task) / path.name

    archive_dir = results / "oof_fast_archive_unbalanced_combined_v1" / rel.parent
    archive_dir.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest = archive_dir / path.name
    if dest.exists():
        dest = archive_dir / f"{path.name}.{stamp}"
    if path.exists():
        shutil.move(str(path), str(dest))

    tune_dest = Path(str(dest) + ".tuning.json")
    if tune_path.exists():
        if tune_dest.exists():
            tune_dest = Path(str(tune_dest) + f".{stamp}")
        shutil.move(str(tune_path), str(tune_dest))

    atomic_json(Path(str(dest) + ".archive.json"), {
        "reason": "replace_dimension_imbalanced_combined_with_block_balanced_combined",
        "old_protocol": "dense_joint_standardization_plus_raw_sparse_concat_v1",
        "new_protocol": COMBINED_PROTOCOL,
        "new_blocks": list(COMBINED_BLOCKS),
        "new_block_normalization": "independent row-L2 normalization after train-fold-native preprocessing",
        "source_stage": str(stage),
        "source_task": str(task),
        "source_view": str(view),
        "source_classifier": str(clf),
        "archived_oof": str(dest),
        "archived_tuning": str(tune_dest) if tune_dest.exists() else None,
        "preserved_not_deleted": True,
    })
    print(
        f"[combined-v2] archived old unbalanced Combined artifact: "
        f"{path.relative_to(results.parent)} -> {dest.relative_to(results.parent)}",
        flush=True,
    )


def _stamp_protocol(tune_path: Path):
    if not tune_path.exists():
        return
    data = json.loads(tune_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RuntimeError(f"Unexpected tuning format for Combined: {tune_path}")
    for item in data:
        if isinstance(item, dict):
            item["feature_protocol"] = COMBINED_PROTOCOL
            item["combined_blocks"] = list(COMBINED_BLOCKS)
            item["combined_block_normalization"] = (
                "independent row-L2 normalization after train-fold-native preprocessing"
            )
    atomic_json(tune_path, data)


def install_combined_patch(revised_ml_module):
    """Install the balanced Combined feature factory and cache-version guard."""
    revised_ml_module.FeatureSpace = feature_space_factory
    original_run_cell = revised_ml_module.run_cell_fast

    def run_cell_balanced(df, cfg, pos_cache, results, stage, task, view, feature, clf):
        if str(feature) != "combined":
            return original_run_cell(df, cfg, pos_cache, results, stage, task, view, feature, clf)

        if not revised_ml_module.cuda_available():
            raise RuntimeError(
                "Balanced Combined v2 is configured to rerun LR and MLP1 on CUDA. "
                "CUDA is unavailable; refusing to mix feature/optimizer protocols."
            )

        path = revised_ml_module._oof_path(results, stage, task, view, feature, clf)
        tune_path = Path(str(path) + ".tuning.json")
        if path.exists() and not _tuning_has_current_protocol(tune_path):
            _archive_old_combined(results, path, tune_path, stage, task, view, clf)

        out = original_run_cell(df, cfg, pos_cache, results, stage, task, view, feature, clf)
        _stamp_protocol(tune_path)
        return out

    revised_ml_module.run_cell_fast = run_cell_balanced
    return run_cell_balanced
