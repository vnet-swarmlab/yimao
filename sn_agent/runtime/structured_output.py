"""Provider-neutral helpers for extracting structured model output."""

from __future__ import annotations

import json
import re
from typing import Any

_REASONING_BLOCK_RE = re.compile(
    r"<(?:think|thinking|analysis|reasoning)\b[^>]*>.*?</(?:think|thinking|analysis|reasoning)>",
    re.IGNORECASE | re.DOTALL,
)
_REASONING_TAG_RE = re.compile(
    r"</?(?:think|thinking|analysis|reasoning)\b[^>]*>",
    re.IGNORECASE,
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


def strip_reasoning_blocks(text: str | None) -> str:
    """Remove provider-emitted reasoning wrappers from user-visible content."""

    if not text:
        return ""
    cleaned = _REASONING_BLOCK_RE.sub("", text)
    return cleaned.strip()


def _load_object(candidate: str) -> dict[str, Any] | None:
    try:
        value = json.loads(candidate.strip())
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def extract_json_object(text: str | None) -> dict[str, Any] | None:
    """Extract one strict JSON object after removing common reasoning wrappers.

    Providers differ in whether reasoning is returned in a dedicated field or
    inline as ``<think>...</think>``. Structured consumers must never persist
    that inline reasoning merely because the surrounding response is not pure
    JSON.
    """

    cleaned = strip_reasoning_blocks(text)
    if not cleaned:
        return None

    for match in _JSON_FENCE_RE.finditer(cleaned):
        if value := _load_object(match.group(1)):
            return value

    if value := _load_object(cleaned):
        return value

    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def has_reasoning_wrapper(text: str | None) -> bool:
    return bool(text and _REASONING_TAG_RE.search(text))
