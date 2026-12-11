"""Versioned evaluation records for completed agent runs.

Normal runtime completion only means that the agent loop stopped cleanly.  It
is not evidence that the requested task was solved.  Evolution consumes these
records so that the verdict source remains explicit and auditable.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sn_agent.eval.outcomes import evaluation_scope
from sn_agent.runtime.trace import utc_now_iso


@dataclass(frozen=True)
class EvaluationRecord:
    """An immutable verdict emitted by a named evaluator version."""

    record_id: str
    run_id: str
    task: str
    task_type: str
    verdict: str  # pass / fail / error / unscored
    score: float | None
    evaluator: str
    evaluator_version: str
    evidence: list[str] = field(default_factory=list)
    created_at: str = ""
    scope: str = "completion"

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", evaluation_scope(
            self.evaluator_version, scope=self.scope, evaluator=self.evaluator,
        ))

    @property
    def is_scored(self) -> bool:
        return self.scope == "completion" and self.verdict in ("pass", "fail")


def build_evaluation_record(
    *,
    run_id: str,
    task: str,
    task_type: str,
    stop_reason: str,
    error: str | None,
    verdict: str | None = None,
    score: float | None = None,
    evaluator: str = "human_or_external",
    evaluator_version: str = "manual-v1",
    evidence: list[str] | None = None,
    scope: str = "completion",
) -> EvaluationRecord:
    """Create a record without treating clean termination as task success."""
    if verdict is not None and verdict not in ("pass", "fail", "error", "unscored"):
        raise ValueError("invalid evaluation verdict")

    resolved_evidence = list(evidence or [])
    if verdict is not None:
        resolved_verdict = verdict
    elif stop_reason == "provider_quota_exhausted":
        resolved_verdict = "unscored"
        evaluator = "runtime"
        evaluator_version = "runtime-status-v2"
        resolved_evidence.append("Provider quota exhausted; task completion remains unverified.")
        score = None
    elif error or stop_reason not in ("completed", "final_answer"):
        resolved_verdict = "fail"
        evaluator = "runtime"
        evaluator_version = "runtime-status-v1"
        resolved_evidence.append(error or f"stop_reason={stop_reason}")
        score = 0.0
    else:
        resolved_verdict = "unscored"
        evaluator = "runtime"
        evaluator_version = "runtime-status-v1"
        resolved_evidence.append(
            "The agent stopped normally, but no task-success evaluator was supplied."
        )
        score = None

    return EvaluationRecord(
        record_id=f"eval-{uuid.uuid4().hex}",
        run_id=run_id,
        task=task,
        task_type=task_type,
        verdict=resolved_verdict,
        score=score,
        evaluator=evaluator,
        evaluator_version=evaluator_version,
        evidence=resolved_evidence,
        created_at=utc_now_iso(),
        scope=scope,
    )


def append_evaluation_record(run_dir: str | Path, record: EvaluationRecord) -> Path:
    """Append the record to the run-local immutable evaluation ledger."""
    path = Path(run_dir) / "evaluations.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    return path


def read_evaluation_records(run_dir: str | Path) -> list[EvaluationRecord]:
    """Read valid records from a run, tolerating a partially written tail."""
    path = Path(run_dir) / "evaluations.jsonl"
    if not path.exists():
        return []
    records: list[EvaluationRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            raw = json.loads(line)
            records.append(EvaluationRecord(**raw))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return records
