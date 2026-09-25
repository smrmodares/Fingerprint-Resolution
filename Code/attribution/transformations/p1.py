"""Produce the controlled partial paraphrase and its surface-scrubbed companion."""
from pathlib import Path
import pandas as pd
from revised_api_batched import generate_paraphrases_batched
from revised_api import load_paraphrase_df_no_qc
from revised_transforms import controlled_paraphrase_view_v2


async def transform(df: pd.DataFrame, cfg: dict, key: str, cache_path: Path):
    await generate_paraphrases_batched(df, cfg, key, cache_path)
    para = load_paraphrase_df_no_qc(df, cache_path)
    para = para[para.view == "P1"].copy()
    star = para.copy()
    star["view"] = "P1_star"
    star["text"] = [controlled_paraphrase_view_v2(t, cfg) for t in star.text]
    return para, star
