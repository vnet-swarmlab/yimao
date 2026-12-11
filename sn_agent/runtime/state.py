"""Replayable runtime state and deterministic event reducer."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from sn_agent.runtime.events import AgentEvent


class KernelPhase(StrEnum):
    PREPARE_CONTEXT = "prepare_context"
    REQUEST_MODEL = "request_model"
    VALIDATE_DECISION = "validate_decision"
    EXECUTE_ACTIONS = "execute_actions"
    REDUCE_EVENTS = "reduce_events"
    CHECK_TERMINATION = "check_termination"


@dataclass(slots=True)
class RunState:
    """Small materialized view reconstructed from the event stream."""

    run_id: str
    parent_run_id: str | None = None
    task_epoch: int = 1
    phase: KernelPhase = KernelPhase.PREPARE_CONTEXT
    iteration: int = -1
    status: str = "created"
    model: str = ""
    tool_calls: tuple[str, ...] = ()
    usage: dict[str, int] = field(default_factory=dict)
    final_content: str | None = None
    stop_reason: str | None = None
    error: str | None = None
    task_outcome: str = "unverified"
    last_action_status: str | None = None
    last_failure_kind: str | None = None
    last_state_fingerprint: str | None = None
    last_observation_fingerprint: str | None = None
    stagnation_count: int = 0
    last_event_sequence: int = 0


class RunStateReducer:
    """Apply runtime events without model-dependent interpretation."""

    def apply(self, state: RunState, event: AgentEvent) -> RunState:
        state.last_event_sequence = max(state.last_event_sequence, event.sequence)
        state.task_epoch = event.task_epoch
        payload = event.payload

        if event.event_type == "run_started":
            state.status = "running"
            state.model = str(payload.get("model", state.model))
            state.phase = KernelPhase.PREPARE_CONTEXT
            state.iteration = -1
            state.tool_calls = ()
            state.usage = {}
            state.final_content = None
            state.stop_reason = None
            state.error = None
            state.task_outcome = "unverified"
            state.last_action_status = None
            state.last_failure_kind = None
            state.last_state_fingerprint = None
            state.last_observation_fingerprint = None
            state.stagnation_count = 0
        elif event.event_type == "phase_changed":
            state.phase = KernelPhase(str(payload["phase"]))
            state.iteration = int(payload.get("iteration", state.iteration))
        elif event.event_type == "model_completed":
            state.tool_calls = tuple(
                str(name) for name in payload.get("tool_calls", []) if str(name)
            )
            self._merge_usage(state.usage, payload.get("usage"))
        elif event.event_type == "actions_reduced":
            state.tool_calls = ()
            outcomes = payload.get("outcomes")
            if isinstance(outcomes, list) and outcomes:
                valid = [outcome for outcome in outcomes if isinstance(outcome, dict)]
                failed = next(
                    (
                        outcome
                        for outcome in valid
                        if outcome.get("status") in {"failed", "blocked"}
                    ),
                    None,
                )
                running = next(
                    (outcome for outcome in valid if outcome.get("status") == "running"),
                    None,
                )
                selected = failed or running or (valid[-1] if valid else {})
                state.last_action_status = str(selected.get("status") or "") or None
                state.last_failure_kind = str(selected.get("failure_kind") or "") or None
                for outcome in valid:
                    if outcome.get("state_fingerprint"):
                        state.last_state_fingerprint = str(outcome["state_fingerprint"])
                    if outcome.get("observation_fingerprint"):
                        state.last_observation_fingerprint = str(
                            outcome["observation_fingerprint"]
                        )
            try:
                state.stagnation_count = int(payload.get("stagnation_count", 0))
            except (TypeError, ValueError):
                state.stagnation_count = 0
        elif event.event_type == "run_completed":
            state.status = "completed"
            state.final_content = payload.get("final_content")
            state.stop_reason = str(payload.get("stop_reason", "completed"))
            state.error = payload.get("error")
            state.task_outcome = str(payload.get("task_outcome", "unverified"))
            if isinstance(payload.get("usage"), dict):
                state.usage = {
                    str(key): int(value or 0)
                    for key, value in payload["usage"].items()
                }
        elif event.event_type == "run_failed":
            state.status = "failed"
            state.stop_reason = str(payload.get("stop_reason", "error"))
            state.error = str(payload.get("error", "unknown error"))
            state.task_outcome = "failed"
        return state

    @staticmethod
    def _merge_usage(target: dict[str, int], value: Any) -> None:
        if not isinstance(value, dict):
            return
        for key, amount in value.items():
            try:
                target[str(key)] = target.get(str(key), 0) + int(amount or 0)
            except (TypeError, ValueError):
                continue
