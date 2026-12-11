"""Candidate TaskFrame carried inside TaskSnapshot.metadata during experimentation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from sn_agent.runtime.task_transition import TaskTransitionDecision

TASK_FRAME_SCHEMA_VERSION = "candidate-v2.0"
TASK_FRAME_METADATA_KEY = "task_structure_candidate_v2"


def _identity(epoch: int, objective: str) -> str:
    encoded = json.dumps([epoch, objective], ensure_ascii=False).encode("utf-8")
    return "task-" + hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class CandidateTaskFrame:
    task_identity: str
    epoch: int
    objective: str
    deliverables: tuple[str, ...] = ()
    in_scope: tuple[str, ...] = ()
    out_of_scope: tuple[str, ...] = ()
    hard_constraints: tuple[str, ...] = ()
    soft_preferences: tuple[str, ...] = ()
    success_criteria: tuple[str, ...] = ()
    phase_id: str | None = None
    focus_id: str | None = None
    unresolved_questions: tuple[str, ...] = ()
    authoritative_resources: dict[str, str] = field(default_factory=dict)
    turn_notes: tuple[str, ...] = ()
    updated_at_step: int = 0
    field_sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    schema_version: str = TASK_FRAME_SCHEMA_VERSION

    @classmethod
    def initial(
        cls,
        *,
        epoch: int,
        objective: str,
        step: int = 0,
        resources: dict[str, str] | None = None,
    ) -> "CandidateTaskFrame":
        return cls(
            task_identity=_identity(epoch, objective),
            epoch=epoch,
            objective=objective,
            authoritative_resources=dict(resources or {}),
            updated_at_step=step,
            field_sources={
                "objective": {
                    "source": "user_turn",
                    "step": step,
                    "confidence": 1.0,
                }
            }
            if objective
            else {},
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "CandidateTaskFrame | None":
        if not payload:
            return None
        allowed = cls.__dataclass_fields__.keys()
        data = {key: value for key, value in payload.items() if key in allowed}
        for key in (
            "deliverables",
            "in_scope",
            "out_of_scope",
            "hard_constraints",
            "soft_preferences",
            "success_criteria",
            "unresolved_questions",
            "turn_notes",
        ):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    def apply_turn(
        self,
        *,
        text: str,
        transition: TaskTransitionDecision,
        epoch: int,
        step: int,
    ) -> "CandidateTaskFrame":
        replace = transition.starts_new_epoch
        objective = text.strip() if replace else self.objective
        notes = () if replace else (*self.turn_notes, text.strip())
        sources = {} if replace else dict(self.field_sources)
        if replace:
            sources["objective"] = {
                "source": "user_turn",
                "step": step,
                "confidence": transition.confidence,
                "transition": transition.kind,
            }
        else:
            sources["turn_notes"] = {
                "source": "user_turn",
                "step": step,
                "confidence": transition.confidence,
                "transition": transition.kind,
            }
        payload = asdict(self)
        payload.update(
            {
                "task_identity": _identity(epoch, objective),
                "epoch": epoch,
                "objective": objective,
                "phase_id": None if replace else self.phase_id,
                "focus_id": None if replace else self.focus_id,
                "authoritative_resources": ({} if replace else dict(self.authoritative_resources)),
                "turn_notes": notes,
                "updated_at_step": step,
                "field_sources": sources,
            }
        )
        if replace:
            for field_name in (
                "deliverables",
                "in_scope",
                "out_of_scope",
                "hard_constraints",
                "soft_preferences",
                "success_criteria",
                "unresolved_questions",
            ):
                payload[field_name] = ()
        result = CandidateTaskFrame.from_dict(payload)
        assert result is not None
        return result

    def with_focus(
        self,
        *,
        phase_id: str | None,
        focus_id: str | None,
        step: int,
    ) -> "CandidateTaskFrame":
        payload = asdict(self)
        payload.update(
            {
                "phase_id": phase_id,
                "focus_id": focus_id,
                "updated_at_step": step,
            }
        )
        payload["field_sources"] = {
            **self.field_sources,
            "focus": {
                "source": "goal_structure",
                "step": step,
                "confidence": 1.0,
            },
        }
        result = CandidateTaskFrame.from_dict(payload)
        assert result is not None
        return result

    def with_resources(
        self,
        resources: dict[str, str],
        *,
        epoch: int,
        objective: str,
        step: int,
    ) -> "CandidateTaskFrame":
        payload = asdict(self)
        payload.update(
            {
                "task_identity": _identity(epoch, objective),
                "epoch": epoch,
                "objective": objective,
                "authoritative_resources": dict(resources),
                "updated_at_step": step,
            }
        )
        payload["field_sources"] = {
            **self.field_sources,
            "authoritative_resources": {
                "source": "task_contract",
                "step": step,
                "confidence": 1.0,
            },
        }
        result = CandidateTaskFrame.from_dict(payload)
        assert result is not None
        return result

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
