"""Internal provenance carried alongside provider-format messages.

Provider adapters strip unknown top-level keys before making requests, while the
context event store persists the complete dictionaries.  This gives the runtime a
durable way to distinguish an actual human turn from a user-role control notice
without exposing implementation metadata to the model provider.
"""

from __future__ import annotations

from typing import Any

MESSAGE_ORIGIN_KEY = "_sn_agent_origin"
RUNTIME_NOTICE_KIND_KEY = "_sn_agent_runtime_notice_kind"

HUMAN_ORIGIN = "human"
RUNTIME_NOTICE_ORIGIN = "runtime_notice"

# Compatibility for histories written before provenance metadata existed.  New
# messages never depend on these strings: builders attach an explicit kind, and
# human turns attach HUMAN_ORIGIN.  The fallback is intentionally limited to
# distinctive framework-owned prompt openings so a resumed long run can shed the
# old accumulated checkpoints which caused mandatory-context overflow.
LEGACY_RUNTIME_NOTICE_PREFIXES: tuple[tuple[str, str], ...] = (
    ("[Open-task progress checkpoint]", "open_task_progress"),
    ("[客观进度停滞检查点]", "milestone_stagnation"),
    ("[计划进度停滞检查点]", "plan_stagnation"),
    ("[计划占比检查点]", "plan_churn"),
    ("[预算检查点]", "budget_reassessment"),
    ("[持续推进检查点]", "continuation_gate"),
    ("[Recovery checkpoint]", "recovery"),
    ("[Execution recovery]", "execution_recovery"),
    ("[Execution advisory]", "execution_advisory"),
)


def mark_human_message(message: dict[str, Any]) -> dict[str, Any]:
    """Return a copy explicitly identifying a genuine user/steering turn."""
    copied = dict(message)
    if copied.get("role") == "user":
        copied[MESSAGE_ORIGIN_KEY] = HUMAN_ORIGIN
        copied.pop(RUNTIME_NOTICE_KIND_KEY, None)
    return copied


def human_message(content: Any) -> dict[str, Any]:
    return mark_human_message({"role": "user", "content": content})


def is_human_message(message: dict[str, Any]) -> bool:
    return message.get(MESSAGE_ORIGIN_KEY) == HUMAN_ORIGIN


def runtime_notice_message(content: Any, kind: str) -> dict[str, Any]:
    """Build a provider-compatible user-role notice with durable provenance."""
    normalized = str(kind or "runtime_notice").strip() or "runtime_notice"
    return {
        "role": "user",
        "content": content,
        MESSAGE_ORIGIN_KEY: RUNTIME_NOTICE_ORIGIN,
        RUNTIME_NOTICE_KIND_KEY: normalized,
    }


def runtime_notice_kind(
    message: dict[str, Any],
    *,
    allow_legacy_prefix: bool = True,
) -> str | None:
    """Return the notice family, never overriding explicit human provenance."""
    if is_human_message(message):
        return None
    explicit = message.get(RUNTIME_NOTICE_KIND_KEY)
    if (
        message.get(MESSAGE_ORIGIN_KEY) == RUNTIME_NOTICE_ORIGIN
        and isinstance(explicit, str)
        and explicit.strip()
    ):
        return explicit.strip()
    if not allow_legacy_prefix:
        return None
    content = message.get("content")
    if not isinstance(content, str):
        return None
    for prefix, kind in LEGACY_RUNTIME_NOTICE_PREFIXES:
        if content.startswith(prefix):
            return kind
    return None


def strip_message_origin(message: dict[str, Any]) -> dict[str, Any]:
    """Remove runtime-only provenance before crossing the provider boundary."""
    return {
        key: value
        for key, value in message.items()
        if key not in {MESSAGE_ORIGIN_KEY, RUNTIME_NOTICE_KIND_KEY}
    }
