"""Versioned context item contract shared by selection, compilation, and evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from sn_agent.runtime.message_origin import (
    MESSAGE_ORIGIN_KEY,
    RUNTIME_NOTICE_KIND_KEY,
    RUNTIME_NOTICE_ORIGIN,
    is_human_message,
    runtime_notice_kind,
)
from sn_agent.runtime.prompt_context import RUNTIME_DATA_SOURCES, context_prefix
from sn_agent.utils.helpers import estimate_message_tokens

CONTEXT_ITEM_SCHEMA_VERSION = "2.0"

ContextKind = Literal[
    "system",
    "user_input",
    "goal_context",
    "rule",
    "world_fact",
    "experience_hint",
    "reward_advice",
    "assistant_history",
    "tool_result",
    "runtime_notice",
    "unknown",
]
ContextScope = Literal["global", "session", "task", "step"]
FreshnessClass = Literal["static", "session", "task_epoch", "step"]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


@dataclass(frozen=True, slots=True)
class ContextItem:
    """One independently traceable unit that may enter the model context."""

    item_id: str
    kind: ContextKind
    source: str
    role: str
    content: Any
    scope: ContextScope = "step"
    freshness: FreshnessClass = "step"
    priority: int = 50
    required: bool = False
    eligible: bool = True
    task_epoch: int = 1
    source_event_ids: tuple[str, ...] = ()
    relation_group_id: str | None = None
    relevance: float = 0.0
    resource_ids: tuple[str, ...] = ()
    supersedes_item_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = CONTEXT_ITEM_SCHEMA_VERSION

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(_canonical_json(self.content).encode("utf-8")).hexdigest()

    @property
    def estimated_tokens(self) -> int:
        return estimate_message_tokens({"role": self.role, "content": self.content})

    def to_dict(self, *, include_content: bool = True) -> dict[str, Any]:
        payload = asdict(self)
        payload["source_event_ids"] = list(self.source_event_ids)
        payload["resource_ids"] = list(self.resource_ids)
        if not include_content:
            payload.pop("content", None)
        payload["content_hash"] = self.content_hash
        payload["estimated_tokens"] = self.estimated_tokens
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ContextItem":
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: value for key, value in payload.items() if key in allowed})


def classify_message(message: dict[str, Any]) -> tuple[ContextKind, str, FreshnessClass]:
    """Map a legacy provider message to a conservative context classification."""
    role = str(message.get("role", "unknown"))
    content = message.get("content")
    text = content if isinstance(content, str) else ""
    if role == "system":
        return "system", "legacy.system_prompt", "static"
    if role == "tool":
        return "tool_result", "legacy.tool_result", "step"
    if role == "assistant":
        return "assistant_history", "legacy.assistant_history", "session"
    if notice_kind := runtime_notice_kind(message):
        return "runtime_notice", f"runtime.notice.{notice_kind}", "step"
    if text.startswith("[GOAL CONTEXT]"):
        return "goal_context", "goal_context.current", "step"
    # 遗留分类：奖励系统移除后不再有生产者，保留是为了旧 run 里的该消息
    # 不会被误判成 user_input/legacy.user_message。
    if text.startswith("[EXECUTION ADVICE]"):
        return "reward_advice", "reward.advice", "step"
    if (prefix := context_prefix(message)) is not None:
        return "runtime_notice", f"prompt.{prefix[1:-1].lower().replace(' ', '_')}", "session"
    for prefix, source in RUNTIME_DATA_SOURCES.items():
        if text.startswith(prefix):
            return "runtime_notice", source, "session"
    if role == "user":
        return "user_input", "legacy.user_message", "task_epoch"
    return "unknown", "legacy.unknown", "step"


def messages_to_context_items(
    messages: list[dict[str, Any]],
    *,
    task_epoch: int = 1,
) -> list[ContextItem]:
    """Adapt the existing message representation without changing its semantics."""
    items: list[ContextItem] = []
    occurrences: dict[str, int] = {}
    for index, message in enumerate(messages):
        kind, source, freshness = classify_message(message)
        role = str(message.get("role", "user"))
        identity = str(
            message.get("tool_call_id")
            or hashlib.sha256(_canonical_json(message).encode("utf-8")).hexdigest()[:20]
        )
        identity_base = f"legacy:{source}:{role}:{identity}"
        occurrence = occurrences.get(identity_base, 0)
        occurrences[identity_base] = occurrence + 1
        item_id = f"{identity_base}:{occurrence}"
        required = (
            role == "system"
            or kind == "user_input"
            or source.startswith("prompt.")
            or bool(message.get("_context_required"))
        )
        items.append(
            ContextItem(
                item_id=item_id,
                kind=kind,
                source=source,
                role=role,
                content=message.get("content"),
                scope="global" if role == "system" else "step",
                freshness=freshness,
                priority=100 if required else 50,
                required=required,
                task_epoch=task_epoch,
                relation_group_id=(
                    str(message.get("tool_call_id")) if message.get("tool_call_id") else None
                ),
                metadata={
                    "legacy_index": index,
                    **{
                        key: message[key]
                        for key in ("name", "tool_call_id", "tool_calls")
                        if key in message
                    },
                },
            )
        )
    return items


def context_items_to_messages(items: list[ContextItem]) -> list[dict[str, Any]]:
    """Render ephemeral context items in a stable provider-visible order."""
    ordered = sorted(items, key=lambda item: (-item.priority, item.item_id))
    messages: list[dict[str, Any]] = []
    for item in ordered:
        if not item.eligible or item.content in (None, ""):
            continue
        message = {"role": item.role, "content": item.content}
        if item.required:
            message["_context_required"] = True
        if item.metadata.get("capability_intent"):
            message["_context_capability_intent"] = item.metadata["capability_intent"]
        if item.metadata.get("protected"):
            message["_context_protected"] = True
        if item.kind in {"runtime_notice", "goal_context", "working_memory"}:
            notice_kind = item.source.removeprefix("runtime.notice.")
            message[MESSAGE_ORIGIN_KEY] = RUNTIME_NOTICE_ORIGIN
            message[RUNTIME_NOTICE_KIND_KEY] = notice_kind
        messages.append(message)
    return messages


def without_context_markers(
    messages: list[dict[str, Any]], markers: set[str]
) -> list[dict[str, Any]]:
    """Filter only legacy snapshots explicitly owned by active hooks."""
    prefixes = tuple(sorted(marker for marker in markers if marker))
    if not prefixes:
        return [dict(message) for message in messages]
    return [
        dict(message)
        for message in messages
        if not (
            message.get("role") == "user"
            and not is_human_message(message)
            and isinstance(message.get("content"), str)
            and message["content"].startswith(prefixes)
        )
    ]
