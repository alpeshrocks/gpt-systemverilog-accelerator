"""Text for calibration and evaluation, cut into full context windows."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from gptchip.intmath import IntArray
from gptchip.tokenizer import BPETokenizer

STORY_END = "<|endoftext|>"


def read_stories(path: Path) -> list[str]:
    return [s.strip() for s in path.read_text(encoding="utf-8").split(STORY_END) if s.strip()]


def token_stream(tokenizer: BPETokenizer, stories: Sequence[str]) -> IntArray:
    """All stories in one row, each closed by the end-of-text token, as in training."""
    end = tokenizer.special_id(STORY_END)
    ids: list[int] = []
    for story in stories:
        ids += [*tokenizer.encode(story), end]
    return np.array(ids, dtype=np.int64)


def windows(ids: IntArray, block: int, limit: int | None = None) -> tuple[IntArray, IntArray]:
    """Non-overlapping inputs and next-token targets, both `[count, block]`."""
    count = (len(ids) - 1) // block
    if limit is not None:
        count = min(count, limit)
    if count < 1:
        raise ValueError(f"{len(ids)} tokens do not fill one window of {block}")
    inputs = ids[: count * block].reshape(count, block)
    targets = ids[1 : count * block + 1].reshape(count, block)
    return inputs, targets
