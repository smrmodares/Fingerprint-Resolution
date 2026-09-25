from __future__ import annotations
import re
import pandas as pd

# Reuse the already-audited formatting/scrubbing and P1 sentence machinery
# from Experiment 1, but keep the revised T1 rule in this experiment only.
from exp1.transforms import (
    remove_formatting,
    severe_surface,
    selected_sentence_indices,
    apply_sentence_rewrites,
)


def whitespace_word_count(text: str) -> int:
    return len(list(re.finditer(r"\S+", str(text))))


def exclusive_length_bucket(n_words: int) -> str:
    """Mutually exclusive response-length bands used by T1-v2 diagnostics."""
    n_words = int(n_words)
    if n_words <= 10:
        return "<=10"
    if n_words <= 20:
        return "11-20"
    if n_words <= 50:
        return "21-50"
    return ">50"


def adaptive_edge_crop(
    text: str,
    tiny_max_words: int = 10,
    tiny_words_each_side: int = 0,
    short_max_words: int = 20,
    short_words_each_side: int = 1,
    medium_max_words: int = 50,
    medium_words_each_side: int = 5,
    long_words_each_side: int = 15,
):
    """T1-v2 adaptive symmetric edge crop.

    Mutually exclusive rules:
      <=10 words: remove 0+0 words;
      11-20 words: remove 1+1 words;
      21-50 words: remove 5+5 words;
      >50 words: remove 15+15 words.

    Cropping uses whitespace-delimited words and preserves every character
    inside the retained span. A non-empty raw response is therefore always
    retained as a non-empty transformed response under these bands.
    """
    s = str(text)
    spans = list(re.finditer(r"\S+", s))
    n_words = len(spans)
    if n_words == 0:
        return None

    if n_words <= int(tiny_max_words):
        n = int(tiny_words_each_side)
    elif n_words <= int(short_max_words):
        n = int(short_words_each_side)
    elif n_words <= int(medium_max_words):
        n = int(medium_words_each_side)
    else:
        n = int(long_words_each_side)

    # Configuration safety only; the frozen bands above already guarantee
    # enough retained words. Never allow a malformed config to erase a response.
    n = min(max(0, n), max(0, (n_words - 1) // 2))
    if n == 0:
        return s
    return s[spans[n].start():spans[-n-1].end()]


def cumulative_views_v2(raw: str, cfg: dict):
    t0 = str(raw)
    t1 = adaptive_edge_crop(
        t0,
        int(cfg.get("edge_crop_tiny_max_words", 10)),
        int(cfg.get("edge_crop_tiny_words_each_side", 0)),
        int(cfg.get("edge_crop_short_max_words", 20)),
        int(cfg.get("edge_crop_short_words_each_side", 1)),
        int(cfg.get("edge_crop_medium_max_words", 50)),
        int(cfg.get("edge_crop_medium_words_each_side", 5)),
        int(cfg.get("edge_crop_long_words_each_side", 15)),
    )
    if t1 is None:
        return {"T0": t0, "T1": None, "T2": None, "T3": None}
    t2 = remove_formatting(t1)
    t3 = severe_surface(t2)
    return {"T0": t0, "T1": t1, "T2": t2, "T3": t3}


def transform_dataframe_v2(df: pd.DataFrame, cfg: dict):
    # Print the requested mutually exclusive length statistics once per run.
    counts = {"<=10": 0, "11-20": 0, "21-50": 0, ">50": 0}
    word_counts = []
    for r in df.itertuples():
        n_words = whitespace_word_count(r.response)
        word_counts.append(n_words)
        counts[exclusive_length_bucket(n_words)] += 1
    total = max(1, len(word_counts))
    print("[raw response length bins; mutually exclusive]")
    for bucket in ("<=10", "11-20", "21-50", ">50"):
        n = counts[bucket]
        print(f"  {bucket:>5}: {n:5d}/{len(word_counts)} = {100.0*n/total:6.2f}%")

    rows = []
    for r, n_words in zip(df.itertuples(), word_counts):
        length_bucket = exclusive_length_bucket(n_words)
        for view, text in cumulative_views_v2(r.response, cfg).items():
            rows.append({
                "dataset": r.dataset,
                "prompt_id": r.prompt_id,
                "prompt_key": r.prompt_key,
                "row_key": r.row_key,
                "model": r.model,
                "fold": r.fold,
                "view": view,
                "text": text,
                "raw_word_count": n_words,
                "length_bucket": length_bucket,
                "eligible": text is not None and bool(str(text).strip()),
            })
    out = pd.DataFrame(rows)
    out.attrs["exclusive_length_bins"] = {
        bucket: {"count": counts[bucket], "percentage": 100.0 * counts[bucket] / total}
        for bucket in ("<=10", "11-20", "21-50", ">50")
    }
    return out


def controlled_paraphrase_view_v2(text: str, cfg: dict):
    return cumulative_views_v2(str(text), cfg)["T3"]
