"""Hierarchical, stable Coord v2 resolution and matching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from sn_agent.runtime.observation_features import (
    OBSERVATION_FEATURES_METADATA_KEY,
    ObservationFeatures,
)
from sn_agent.runtime.task_frame import TASK_FRAME_METADATA_KEY, CandidateTaskFrame
from sn_agent.runtime.task_snapshot import TaskSnapshot

COORD_V2_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class CoordV2:
    task_type: str
    phase_id: str | None = None
    focus_id: str | None = None
    segment_type: str = "default"
    situation: str | None = None
    schema_version: str = COORD_V2_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CoordPattern:
    task_type: str | None = None
    phase_id: str | None = None
    focus_id: str | None = None
    segment_type: str | None = None
    situation: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CoordPattern":
        return cls(**{key: payload.get(key) for key in cls.__dataclass_fields__ if key in payload})

    def matches(self, coord: CoordV2) -> bool:
        return all(
            expected is None or getattr(coord, name) == expected
            for name, expected in asdict(self).items()
        )

    @property
    def specificity(self) -> int:
        return sum(value is not None for value in asdict(self).values())


class HierarchicalCoordResolver:
    resolver_id = "hierarchical-coord-v2"

    def resolve(self, snapshot: TaskSnapshot | None) -> CoordV2:
        if snapshot is None:
            return CoordV2(task_type="general")
        frame = CandidateTaskFrame.from_dict(snapshot.metadata.get(TASK_FRAME_METADATA_KEY))
        phase_id = frame.phase_id if frame is not None else snapshot.candidate_coord[0]
        focus_id = frame.focus_id if frame is not None else snapshot.focus_id
        situation = str(snapshot.metadata.get("situation") or "") or self._situation(snapshot)
        return CoordV2(
            task_type=snapshot.task_type,
            phase_id=phase_id,
            focus_id=focus_id,
            segment_type=snapshot.candidate_coord[1],
            situation=situation,
        )

    def matching_patterns(
        self,
        coord: CoordV2,
        patterns: tuple[CoordPattern, ...],
    ) -> tuple[CoordPattern, ...]:
        return tuple(
            sorted(
                (pattern for pattern in patterns if pattern.matches(coord)),
                key=lambda pattern: pattern.specificity,
                reverse=True,
            )
        )

    @staticmethod
    def _situation(snapshot: TaskSnapshot) -> str | None:
        features = ObservationFeatures.from_dict(
            snapshot.metadata.get(OBSERVATION_FEATURES_METADATA_KEY)
        )
        if features is None:
            return None
        if features.terminal_outcome:
            return "terminal"
        if features.failure_categories or any(
            status in {"error", "failed", "timeout"}
            for status in features.action_statuses
        ):
            return "tool_error"
        if features.failure_streak >= 2 or features.repeated_action_count >= 3:
            return "stalled"
        if (
            (features.progress_delta is not None and features.progress_delta > 0)
            or features.state_changed is True
        ):
            return "progressing"
        return None
