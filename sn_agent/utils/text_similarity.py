"""轻量文本相似度（Direction 2 · C1，无外部依赖）。

给 Rate₁ 的「fix_text↔thought 相似度」提供一个可直接用的真实信号（词袋余弦），
在没有 embedding 模型时替代占位。分词同 BM25：英文/数字词 + CJK 单字。
"""

from __future__ import annotations

import math
import re
from collections import Counter

_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[一-鿿]")


def tokenize(text: str) -> list[str]:
    lowered = (text or "").lower()
    return _WORD_RE.findall(lowered) + _CJK_RE.findall(lowered)


def token_cosine(a: str, b: str) -> float:
    """两段文本的词频向量余弦相似度，∈[0,1]。任一为空返回 0。"""
    ca, cb = Counter(tokenize(a)), Counter(tokenize(b))
    if not ca or not cb:
        return 0.0
    common = set(ca) & set(cb)
    dot = sum(ca[t] * cb[t] for t in common)
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb)
