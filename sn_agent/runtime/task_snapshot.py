"""Immutable snapshot consumed by eligibility providers and experiment logs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from sn_agent.runtime.task_state import TaskState
from sn_agent.runtime.trace import utc_now_iso

TASK_SNAPSHOT_SCHEMA_VERSION = "1.1"


@dataclass(frozen=True, slots=True)
class TaskSnapshot:
    session_id: str
    epoch: int
    task_text: str
    task_type: str
    focus_id: str | None
    focus_description: str | None
    legacy_coord: tuple[str, str]
    candidate_coord: tuple[str, str]
    resource_claims: dict[str, str]
    latest_observation: str
    latest_step: int
    candidate_task_switch: bool
    online_eligible_rule_ids: tuple[str, ...] = ()
    candidate_eligible_rule_ids: tuple[str, ...] = ()
    evaluated_rule_ids: tuple[str, ...] = ()
    eligible_rule_ids: tuple[str, ...] = ()
    injected_rule_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    schema_version: str = TASK_SNAPSHOT_SCHEMA_VERSION

    @classmethod
    def from_state(cls, state: TaskState) -> "TaskSnapshot":
        return cls(
            **{
                name: getattr(state, name)
                for name in cls.__dataclass_fields__
                if hasattr(state, name)
            }
        )

    @property
    def content_hash(self) -> str:
        payload = asdict(self)
        payload.pop("created_at", None)
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["content_hash"] = self.content_hash
        return payload
