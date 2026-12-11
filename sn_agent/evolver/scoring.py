"""Task signal scorers used by diagnostics and evolution gates."""

from __future__ import annotations

from collections.abc import Callable

from sn_agent.runtime.agent import TaskResult


def completion_score(result: TaskResult) -> float:
    """Return a runtime-health proxy, not a correctness verdict."""
    if result.stop_reason != "completed":
        return 0.0
    step_penalty = min(max(result.steps, 0), 100) / 100 * 0.01
    return 1.0 - step_penalty


def task_outcome_score(result: TaskResult) -> float:
    """Score only explicit task evidence; an ordinary final answer is unverified."""
    if result.task_outcome == "succeeded":
        return 1.0
    if result.task_outcome == "unverified" and result.stop_reason == "completed":
        return 0.25
    return 0.0


SCORERS: dict[str, Callable[[TaskResult], float]] = {
    "completion": completion_score,
    "task_outcome": task_outcome_score,
}


def register_scorer(name: str, scorer: Callable[[TaskResult], float]) -> None:
    """Register a domain scorer without changing the evolution core."""
    SCORERS[name] = scorer
