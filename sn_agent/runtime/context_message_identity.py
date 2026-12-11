"""Stable, run-local message identities used only inside context governance."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

TOOL_STEP_PREFIX = re.compile(r"^\[step:(\d+)\]\r?\n")
# A qualified source such as old-run:step:48 is not local step:48.
STEP_REFERENCE = re.compile(r"(?<![\w:])step\s*:\s*(\d+)\b", re.IGNORECASE)


def tool_result_body(content: Any) -> Any:
    """Remove only the runtime-owned leading step label, never body evidence."""
    return TOOL_STEP_PREFIX.sub("", content, count=1) if isinstance(content, str) else content


def evidence_steps(messages: list[dict[str, Any]]) -> set[int]:
    from sn_agent.runtime.message_origin import is_human_message, runtime_notice_kind

    steps = set()
    for message in messages:
        # Narration, artifacts and derived indexes do not create dependencies.
        if message.get("role") not in {"user", "system"}:
            continue
        kind = runtime_notice_kind(message) or ""
        text = str(message.get("content") or "")
        if not is_human_message(message) and (kind.startswith("context.") or text.startswith((
            "[COMPILED HISTORY]", "[TASK EVIDENCE]", "[CONTEXT EVIDENCE]", "[CONTEXT REFERENCES]", "[EVIDENCE TYPES]",
            "[EVIDENCE AVAILABILITY]", "[COLLAPSED HISTORY]", "[SKILL CATALOG]", "[TASK SKILLS]"))):
            continue
        # Preserve genuine user references, even when discussing example text.
        if not is_human_message(message):
            text = "\n".join(line for line in text.splitlines() if not re.search(
                r"for example|token like|例如|比如|格式示例|\[source=", line, re.I))
        steps.update(int(n) for n in STEP_REFERENCE.findall(text))
    return steps


def durable_evidence_steps(messages: list[dict[str, Any]]) -> set[int]:
    """Return citations that may keep producer turns across compaction.

    Assistant narration is provisional: models commonly restate ``step:N``
    while deciding the next action.  Treating those restatements as durable
    dependencies makes a navigation chain retain its entire tool history.
    User and system messages carry the task, goal, memory, and framework
    contracts, so their citations remain authoritative.
    """
    return evidence_steps(
        [message for message in messages if message.get("role") in {"system", "user"}]
    )


def producer_steps(messages: list[dict[str, Any]]) -> set[int]:
    return {
        int(match.group(1))
        for message in messages if message.get("role") == "tool"
        if (match := TOOL_STEP_PREFIX.match(str(message.get("content") or "")))
    }


def strip_context_metadata(message: dict[str, Any]) -> dict[str, Any]:
    """Remove every internal context field before Runner/provider processing."""
    return {
        key: value
        for key, value in message.items()
        if not str(key).startswith("_context_")
    }


def strip_context_metadata_many(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [strip_context_metadata(message) for message in messages]


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


class ContextMessageIdentityLedger:
    """Append-only identity ledger that survives a same-run process restart."""

    def __init__(self, run_dir: str | Path) -> None:
        self.path = Path(run_dir) / "context_identity_ledger.jsonl"
        self._identities: dict[str, tuple[str, str]] = {}
        self._next_message = 1
        self._next_turn = 1
        self._call_turns: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                stable_key = str(row["stable_key"])
                message_id = str(row["message_id"])
                turn_id = str(row["turn_id"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            self._identities[stable_key] = (message_id, turn_id)
            for call_id in row.get("call_ids", []):
                self._call_turns[str(call_id)] = turn_id
            if message_id.startswith("msg-"):
                try:
                    self._next_message = max(
                        self._next_message, int(message_id.removeprefix("msg-")) + 1
                    )
                except ValueError:
                    pass
            if turn_id.startswith("turn-"):
                try:
                    self._next_turn = max(
                        self._next_turn, int(turn_id.removeprefix("turn-")) + 1
                    )
                except ValueError:
                    pass

    @staticmethod
    def _call_ids(message: dict[str, Any]) -> tuple[str, ...]:
        if message.get("role") == "tool" and message.get("tool_call_id"):
            return (str(message["tool_call_id"]),)
        if message.get("role") == "assistant":
            return tuple(
                sorted(
                    str(call["id"])
                    for call in message.get("tool_calls") or []
                    if isinstance(call, dict) and call.get("id")
                )
            )
        return ()

    def identify(
        self,
        message: dict[str, Any],
        *,
        occurrence: int = 0,
    ) -> tuple[str, str]:
        clean = strip_context_metadata(message)
        role = str(clean.get("role") or "unknown")
        call_ids = self._call_ids(clean)
        if role == "tool" and call_ids:
            base = f"tool-result:{call_ids[0]}"
        elif role == "assistant" and call_ids:
            base = "assistant-calls:" + ",".join(call_ids)
        else:
            digest = hashlib.sha256(_canonical(clean).encode("utf-8")).hexdigest()
            base = f"message:{role}:{digest}"
        stable_key = f"{base}:occurrence:{occurrence}"
        if stable_key in self._identities:
            return self._identities[stable_key]

        message_id = f"msg-{self._next_message:08d}"
        self._next_message += 1
        known_turns = {self._call_turns[call_id] for call_id in call_ids if call_id in self._call_turns}
        if known_turns:
            turn_id = sorted(known_turns)[0]
        else:
            turn_id = f"turn-{self._next_turn:08d}"
            self._next_turn += 1
        for call_id in call_ids:
            self._call_turns[call_id] = turn_id
        self._identities[stable_key] = (message_id, turn_id)
        row = {
            "stable_key": stable_key,
            "message_id": message_id,
            "turn_id": turn_id,
            "call_ids": list(call_ids),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        return message_id, turn_id
