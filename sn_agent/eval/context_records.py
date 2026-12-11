"""Immutable records emitted by context experiments."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sn_agent.runtime.trace import utc_now_iso

CONTEXT_EVALUATION_RECORD_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class ContextEvaluationRecord:
    record_id: str
    task_id: str
    step_id: str
    arm: str
    eligibility_provider: str
    compiler_id: str
    metrics: dict[str, Any]
    oracle_record_id: str
    created_at: str
    schema_version: str = CONTEXT_EVALUATION_RECORD_SCHEMA_VERSION

    @classmethod
    def build(
        cls,
        *,
        task_id: str,
        step_id: str,
        arm: str,
        eligibility_provider: str,
        compiler_id: str,
        metrics: dict[str, Any],
        oracle_record_id: str,
    ) -> "ContextEvaluationRecord":
        return cls(
            record_id=f"context-eval-{uuid.uuid4().hex}",
            task_id=task_id,
            step_id=step_id,
            arm=arm,
            eligibility_provider=eligibility_provider,
            compiler_id=compiler_id,
            metrics=metrics,
            oracle_record_id=oracle_record_id,
            created_at=utc_now_iso(),
        )


def append_context_record(
    path: str | Path,
    record: ContextEvaluationRecord,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    return destination


def read_context_records(path: str | Path) -> list[ContextEvaluationRecord]:
    destination = Path(path)
    if not destination.exists():
        return []
    records: list[ContextEvaluationRecord] = []
    for line in destination.read_text(encoding="utf-8").splitlines():
        try:
            records.append(ContextEvaluationRecord(**json.loads(line)))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return records
