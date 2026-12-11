"""Conservative exact-text loop detection for truncated, tool-free output."""

import re
from collections import Counter


def output_tail(text: str | None) -> str:
    """Bound CPU/memory and ignore harmless whitespace differences."""
    return re.sub(r"\s+", " ", text or "").strip()[-16_000:]


def repeats_truncated_output(text: str, previous: str = "") -> bool:
    """Detect verbatim recycling, not semantic similarity or ordinary verbosity.

    Long chunks repeated across continuations, or a response dominated by long
    substrings appearing at least three times, cannot usefully be continued.
    Short repeated labels and tables with distinct rows should not trigger this.
    """
    if len(text) >= 512 and previous and text in previous:
        return True
    if len(text) < 1200:
        return False
    width = 160
    counts = Counter(text[i:i + width] for i in range(len(text) - width + 1))
    covered = end = 0
    for start in range(len(text) - width + 1):
        if counts[text[start:start + width]] >= 3:
            covered += max(0, start + width - max(start, end))
            end = start + width
    return covered >= len(text) * 0.8
