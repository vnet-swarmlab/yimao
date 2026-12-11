"""Reduced task state for per-step eligibility decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TASK_STATE_SCHEMA_VERSION = "1.1"


@dataclass(slots=True)
class TaskState:
    session_id: str
    epoch: int = 1
    task_text: str = ""
    task_type: str = "general"
    focus_id: str | None = None
    focus_description: str | None = None
    legacy_coord: tuple[str, str] = ("general", "default")
    candidate_coord: tuple[str, str] = ("general", "default")
    resource_claims: dict[str, str] = field(default_factory=dict)
    latest_observation: str = ""
    latest_step: int = 0
    candidate_task_switch: bool = False
    online_eligible_rule_ids: tuple[str, ...] = ()
    candidate_eligible_rule_ids: tuple[str, ...] = ()
    evaluated_rule_ids: tuple[str, ...] = ()
    eligible_rule_ids: tuple[str, ...] = ()
    injected_rule_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = TASK_STATE_SCHEMA_VERSION
