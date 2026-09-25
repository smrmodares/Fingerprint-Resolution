"""The severe surface view of a completed P1_STAR paraphrase."""
from revised_transforms import controlled_paraphrase_view_v2


def transform(paraphrase_text: str, cfg: dict) -> str:
    return controlled_paraphrase_view_v2(paraphrase_text, cfg)
