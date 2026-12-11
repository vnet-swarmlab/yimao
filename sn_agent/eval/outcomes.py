"""Shared completion semantics. Progress/fitness is never terminal evidence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def evaluation_scope(version: str | None = None, *, scope: str | None = None,
                     evaluator: str | None = None) -> str:
    """Recognize legacy progress records even before they had an explicit scope."""
    if str(version or "").startswith("progress-judge") or evaluator == "progress_objective":
        return "progress"
    return scope or "completion"


def _field(run: Any, key: str, default: Any = None) -> Any:
    return run.get(key, default) if isinstance(run, Mapping) else getattr(run, key, default)


def completion_verdict(run: Any, *, verdict_override: str | None = None) -> str:
    """Return pass/fail/unknown without treating clean termination as success.

    Explicit overrides are completion assessments, not progress scores. A stored
    task failure is authoritative; legacy progress verdicts are ignored on read
    so old traces need not be rewritten to make consumers safe.
    """
    outcome = _field(run, "task_outcome")
    if outcome == "failed":
        return "fail"
    verdict = verdict_override
    if verdict is None and evaluation_scope(
        _field(run, "judge_version"), scope=_field(run, "judge_scope")
    ) == "completion":
        verdict = _field(run, "judge_verdict")
    if verdict in {"fail", "failed", "failure"}:
        return "fail"
    if verdict in {"pass", "passed", "success"} or outcome == "succeeded":
        return "pass"
    status = _field(run, "status", "")
    if status == "provider_quota_exhausted":
        return "unknown"  # external resource interruption, not a task verdict
    if outcome == "incomplete":
        return "fail"
    if status in {"", "running", "completed", "final_answer", "interrupted"}:
        return "unknown"
    return "fail"


def completion_assessment(run: Any) -> str | None:
    """Return only an actual task/judge assessment, not a lifecycle inference."""
    if _field(run, "task_outcome") in {"succeeded", "failed"}:
        return completion_verdict(run)
    if evaluation_scope(_field(run, "judge_version"), scope=_field(run, "judge_scope")) == "completion":
        if _field(run, "judge_verdict") in {"pass", "fail", "passed", "failed", "success", "failure"}:
            return completion_verdict(run)
    return None
