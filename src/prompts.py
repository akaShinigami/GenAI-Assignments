from pathlib import Path

from .dataset import Pair
from .schema import CATEGORIES


STRATEGIES = ("direct-v1", "structured-v1")
PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"


def render(pair: Pair, strategy: str) -> str:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown prompt strategy: {strategy}")
    instruction = (PROMPT_DIR / f"{strategy}.txt").read_text(encoding="utf-8").strip()
    common = (PROMPT_DIR / "shared-v1.txt").read_text(encoding="utf-8").strip()
    categories = "\n".join(f"- {key}: {value}" for key, value in CATEGORIES.items())
    return f"{instruction}\n\n{common.format(categories=categories)}\n\n{pair.input_block()}"
