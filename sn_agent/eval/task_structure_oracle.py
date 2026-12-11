"""Versioned Oracle records for Task Structure experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

TASK_STRUCTURE_ORACLE_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class TaskStructureOracleStep:
    case_id: str
    run_id: str
    turn_id: int
    decision_step_id: int
    transition: str
    task_epoch: int
    task_frame: dict[str, Any]
    coord: dict[str, Any]
    eligible_rule_ids: tuple[str, ...]
    required_rule_ids: tuple[str, ...] = ()
    trigger_gold: dict[str, str] = field(default_factory=dict)
    stale_rule_ids: tuple[str, ...] = ()
    annotators: tuple[str, ...] = ()
    adjudicator: str | None = None
    notes: str = ""
    schema_version: str = TASK_STRUCTURE_ORACLE_SCHEMA_VERSION

    @property
    def key(self) -> tuple[str, str, int, int]:
        return self.case_id, self.run_id, self.turn_id, self.decision_step_id

    @property
    def record_id(self) -> str:
        encoded = json.dumps(
            self.key,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return "task-oracle-" + hashlib.sha256(encoded).hexdigest()[:20]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["record_id"] = self.record_id
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaskStructureOracleStep":
        required = (
            "case_id",
            "run_id",
            "turn_id",
            "decision_step_id",
            "transition",
            "task_epoch",
            "task_frame",
            "coord",
            "eligible_rule_ids",
        )
        missing = [name for name in required if name not in payload]
        if missing:
            raise ValueError(f"missing task-structure oracle fields: {', '.join(missing)}")
        return cls(
            case_id=str(payload["case_id"]),
            run_id=str(payload["run_id"]),
            turn_id=int(payload["turn_id"]),
            decision_step_id=int(payload["decision_step_id"]),
            transition=str(payload["transition"]),
            task_epoch=int(payload["task_epoch"]),
            task_frame=dict(payload["task_frame"]),
            coord=dict(payload["coord"]),
            eligible_rule_ids=tuple(str(item) for item in payload["eligible_rule_ids"]),
            required_rule_ids=tuple(str(item) for item in payload.get("required_rule_ids", ())),
            trigger_gold={
                str(key): str(value) for key, value in dict(payload.get("trigger_gold", {})).items()
            },
            stale_rule_ids=tuple(str(item) for item in payload.get("stale_rule_ids", ())),
            annotators=tuple(str(item) for item in payload.get("annotators", ())),
            adjudicator=(
                str(payload["adjudicator"]) if payload.get("adjudicator") is not None else None
            ),
            notes=str(payload.get("notes", "")),
            schema_version=str(
                payload.get(
                    "schema_version",
                    TASK_STRUCTURE_ORACLE_SCHEMA_VERSION,
                )
            ),
        )


class TaskStructureOracleDataset:
    def __init__(self, records: list[TaskStructureOracleStep]) -> None:
        self.records = list(records)
        keys = [record.key for record in records]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate case/run/turn/step in task-structure oracle")
        self._index = {record.key: record for record in records}

    def get(
        self,
        case_id: str,
        run_id: str,
        turn_id: int,
        decision_step_id: int,
    ) -> TaskStructureOracleStep | None:
        return self._index.get((case_id, run_id, turn_id, decision_step_id))

    @classmethod
    def load(cls, path: str | Path) -> "TaskStructureOracleDataset":
        records = [
            TaskStructureOracleStep.from_dict(json.loads(line))
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(records)

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            "\n".join(json.dumps(record.to_dict(), ensure_ascii=False) for record in self.records)
            + ("\n" if self.records else ""),
            encoding="utf-8",
        )
        return destination
