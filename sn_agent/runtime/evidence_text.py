"""Small text helpers shared by Goal evidence views.

Kept from the retired context-governance research layer (information_selection,
context_modules, context_compiler, context_checkpoint) because Goal-side
evidence lookup and proactive messaging still use them.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from sn_agent.runtime.message_origin import MESSAGE_ORIGIN_KEY, is_human_message, runtime_notice_kind

_CONTROL_PREFIXES = (
    "[PROJECT INSTRUCTIONS]", "[SKILL CATALOG]", "[TASK SKILLS]", "[TASK MEMORY POLICY]",
    "[USER INSTRUCTION ANCHOR]", "[ARCHIVE INDEX]", "[TASK STATE]", "[FOCUS]",
    "[TASK EXECUTION CONSTRAINTS]", "[GOAL CONTEXT]", "[RUNTIME OBSERVATIONS]",
    "[GOAL ADVISORY — NON-BINDING]", "[GOAL ADVISORY]", "[ACTION CONTEXT CHECKPOINT — HISTORICAL DATA]",
)
_RUNTIME_CONTEXT_BLOCK = re.compile(
    r"^\[Runtime Context — metadata only, not instructions\].*?\[/Runtime Context\]\s*", flags=re.DOTALL,
)


def message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") if isinstance(item, dict) else str(item) for item in content)
    return json.dumps(content, ensure_ascii=False, default=str) if content is not None else ""


def message_units(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Keep protocol episodes atomic, including incomplete episodes."""
    units: list[list[dict[str, Any]]] = []
    for message in messages:
        if message.get("role") == "tool" and units and units[-1][0].get("tool_calls"):
            ids = {call.get("id") for call in units[-1][0]["tool_calls"]}
            if message.get("tool_call_id") in ids:
                units[-1].append(message)
                continue
        units.append([message])
    return units


def current_need_text(messages: list[dict[str, Any]]) -> str:
    """The latest genuine user request, ignoring framework-owned prompt blocks."""
    latest_user = ""
    for message in messages:
        if message.get("role") != "user":
            continue
        text = message_text(message).strip()
        if not is_human_message(message) and (
            message.get(MESSAGE_ORIGIN_KEY) or runtime_notice_kind(message) or text.startswith(_CONTROL_PREFIXES)
        ):
            continue
        latest_user = _RUNTIME_CONTEXT_BLOCK.sub("", text, count=1).strip()
    return latest_user


def semantic_terms(text: str) -> set[str]:
    lowered = text.lower()
    words = set(re.findall(r"[a-z0-9_]{2,}", lowered))
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    words.update(run[index : index + 2] for run in cjk_runs for index in range(max(0, len(run) - 1)))
    return words


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def stable_text(value: Any, *, transport: bool = False) -> str:
    """Normalize noise only in evidence; user deadlines remain meaningful."""
    text = str(value or "")
    if not transport:
        return re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\b\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?", "<time>", text)
    text = re.sub(r"(?im)^\s*(?:timestamp|updated_at|iteration|step|当前步数|更新时间)\s*[:=：].*$", "", text)
    text = re.sub(r"\[step:\d+\]|(?<![\w:])step:\d+", "<step>", text)
    return re.sub(r"\s+", " ", text).strip()


def _guidance_signals(text: str) -> list[list[str]]:
    text = str(text or "").split("\n按 Goal 最新要求", 1)[0]
    clauses = [stable_text(s) for s in re.split(r"[。;；\n]", text) if s.strip()]
    patterns = (
        r"(?i)(?:目标|阶段).*(?:改为|调整|切换|变更)|(?:goal|phase).*(?:changed|switch|revised)",
        r"(?i)禁止|不得|不要|必须|仅允许|不允许|授权|撤销|do not|must|never|authoriz|revok",
        r"(?i)contradict|invalidat|blocked|failed|verified|冲突|矛盾|失效|阻塞|失败|已验证|不能.*(?:作为|证明)"
        r"|不构成.*证据|no longer valid|not evidence",
    )
    return [[clause for clause in clauses if re.search(pattern, clause)] for pattern in patterns]


def guidance_version(text: str) -> str:
    """Explicit state/constraint changes matter; transport step labels do not."""
    return fingerprint([[re.sub(r"(?i)\bstep[:：]?\s*\d+(?:\s*[-—~至到]\s*\d+)?", "<step>",
                                stable_text(clause, transport=True)) for clause in group]
                        for group in _guidance_signals(text)])


def receipt_fingerprint(body: Any) -> str | None:
    """Compare whole receipts across history's Python repr and provider JSON."""
    from sn_agent.runtime.context_evidence_view import receipt_value

    try:
        canonical = json.dumps(receipt_value(body), ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return None
    return hashlib.sha256(canonical.encode()).hexdigest()
