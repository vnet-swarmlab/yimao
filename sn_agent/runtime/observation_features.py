"""Structured, domain-neutral observation features for trigger evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

OBSERVATION_FEATURES_SCHEMA_VERSION = "1.0"
OBSERVATION_FEATURES_METADATA_KEY = "observation_features_v2"


@dataclass(frozen=True, slots=True)
class ObservationFeatures:
    step: int
    tool_names: tuple[str, ...] = ()
    action_statuses: tuple[str, ...] = ()
    failure_categories: tuple[str, ...] = ()
    progress_delta: float | None = None
    state_changed: bool | None = None
    terminal_outcome: str | None = None
    failure_streak: int = 0
    repeated_action_count: int = 0
    recent_commands: tuple[str, ...] = ()
    raw_digest: str = ""
    schema_version: str = OBSERVATION_FEATURES_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "ObservationFeatures | None":
        if not payload:
            return None
        data = {key: value for key, value in payload.items() if key in cls.__dataclass_fields__}
        for key in (
            "tool_names",
            "action_statuses",
            "failure_categories",
            "recent_commands",
        ):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ObservationFeatureExtractor:
    """Stateful extractor with a bounded recent-command window."""

    def __init__(self, *, window: int = 5) -> None:
        self.window = max(1, int(window))
        self._failure_streak = 0
        self._recent_commands: list[str] = []
        self._last_signature: str | None = None
        self._repeat_count = 0

    def restore(self, features: ObservationFeatures | None) -> None:
        if features is None:
            return
        self._failure_streak = features.failure_streak
        self._recent_commands = list(features.recent_commands[-self.window :])
        self._last_signature = (
            self._recent_commands[-1] if self._recent_commands else None
        )
        self._repeat_count = features.repeated_action_count

    def extract(self, context: Any) -> ObservationFeatures:
        commands: list[str] = []
        for call in context.tool_calls:
            command = json.dumps(
                {
                    "tool": call.name,
                    "arguments": call.arguments or {},
                },
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
            commands.append(command)
            self._recent_commands.append(command)
        self._recent_commands = self._recent_commands[-self.window :]

        signature = commands[-1] if commands else None
        if signature and signature == self._last_signature:
            self._repeat_count += 1
        elif signature:
            self._repeat_count = 1
        self._last_signature = signature or self._last_signature

        statuses = tuple(
            str(event.get("status", "")) for event in context.tool_events if event.get("status")
        )
        failures = tuple(
            str(event.get("failure_category") or event.get("status"))
            for event in context.tool_events
            if event.get("status") in {"error", "failed", "timeout"}
        )
        if failures:
            self._failure_streak += 1
        elif context.tool_calls:
            self._failure_streak = 0

        state_changed: bool | None = None
        for result in context.tool_results:
            if isinstance(result, dict) and "delta" in result:
                state_changed = bool(result.get("delta"))

        raw = json.dumps(
            context.tool_results,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        return ObservationFeatures(
            step=int(context.step_number or context.iteration + 1),
            tool_names=tuple(call.name for call in context.tool_calls),
            action_statuses=statuses,
            failure_categories=failures,
            progress_delta=context.objective_progress,
            state_changed=state_changed,
            terminal_outcome=context.terminal_outcome,
            failure_streak=self._failure_streak,
            repeated_action_count=self._repeat_count,
            recent_commands=tuple(self._recent_commands),
            raw_digest=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        )
