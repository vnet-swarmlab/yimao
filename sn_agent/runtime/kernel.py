"""Explicit lifecycle kernel backed by the unified event stream."""

from __future__ import annotations

from typing import Any

from sn_agent.runtime.events import AgentEvent, EventStore
from sn_agent.runtime.state import KernelPhase, RunState, RunStateReducer


class AgentKernel:
    """Own phase transitions and the replayable run-state projection."""

    def __init__(
        self,
        run_id: str,
        *,
        event_store: EventStore | None = None,
        parent_run_id: str | None = None,
    ) -> None:
        self.event_store = event_store
        self.reducer = RunStateReducer()
        initial = RunState(run_id=run_id, parent_run_id=parent_run_id)
        self.state = (
            event_store.replay_branch(self.reducer, initial)
            if event_store is not None
            else initial
        )
        self._memory_sequence = self.state.last_event_sequence + 1
        self._step_offset = 0

    def start(
        self,
        *,
        model: str,
        max_iterations: int | None,
        step_offset: int = 0,
    ) -> AgentEvent:
        self._step_offset = max(0, int(step_offset))
        return self.emit(
            "run_started",
            {
                "model": model,
                "max_iterations": max_iterations,
                "step_offset": self._step_offset,
            },
            step=self._step_offset,
        )

    def transition(
        self,
        phase: KernelPhase,
        iteration: int,
        payload: dict[str, Any] | None = None,
    ) -> AgentEvent:
        return self.emit(
            "phase_changed",
            {"phase": phase.value, "iteration": iteration, **(payload or {})},
            step=self._step_offset + iteration + 1,
        )

    def emit(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        step: int = 0,
    ) -> AgentEvent:
        if self.event_store is not None:
            event = self.event_store.append(event_type, payload, step=step)
        else:
            event = AgentEvent(
                event_id=f"memory-{self._memory_sequence}",
                sequence=self._memory_sequence,
                run_id=self.state.run_id,
                parent_run_id=self.state.parent_run_id,
                task_epoch=self.state.task_epoch,
                step=max(0, step),
                event_type=event_type,
                payload=payload or {},
                timestamp="",
            )
            self._memory_sequence += 1
        self.state = self.reducer.apply(self.state, event)
        return event

    def complete(
        self,
        *,
        final_content: str | None,
        stop_reason: str,
        error: str | None,
        usage: dict[str, int],
        task_outcome: str = "unverified",
    ) -> AgentEvent:
        return self.emit(
            "run_completed",
            {
                "final_content": final_content,
                "stop_reason": stop_reason,
                "error": error,
                "usage": usage,
                "task_outcome": task_outcome,
            },
            step=max(0, self._step_offset + self.state.iteration + 1),
        )

    def fail(self, error: BaseException, *, stop_reason: str = "error") -> AgentEvent:
        return self.emit(
            "run_failed",
            {
                "stop_reason": stop_reason,
                "error": f"{type(error).__name__}: {error}",
            },
            step=max(0, self._step_offset + self.state.iteration + 1),
        )
