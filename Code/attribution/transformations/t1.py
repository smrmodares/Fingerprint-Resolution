from __future__ import annotations
from revised_transforms import cumulative_views_v2, controlled_paraphrase_view_v2


def transform(text: str, cfg: dict) -> str:
    return cumulative_views_v2(text, cfg)["T1"]
