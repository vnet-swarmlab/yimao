"""Versioned gold data for task-structure and context-compiler experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CONTEXT_ORACLE_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class ContextOracleStep:
    task_id: str
    step_id: str
    task_snapshot: dict[str, Any]
    eligible_rule_ids: tuple[str, ...]
    trigger_gold: dict[str, bool] = field(default_factory=dict)
    required_item_ids: tuple[str, ...] = ()
    ideal_item_ids: tuple[str, ...] = ()
    annotators: tuple[str, ...] = ()
    adjudicator: str | None = None
    notes: str = ""
    schema_version: str = CONTEXT_ORACLE_SCHEMA_VERSION

    @property
    def record_id(self) -> str:
        encoded = json.dumps(
            [self.task_id, self.step_id],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return "ctx-oracle-" + hashlib.sha256(encoded).hexdigest()[:20]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["record_id"] = self.record_id
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ContextOracleStep":
        required = ("task_id", "step_id", "task_snapshot", "eligible_rule_ids")
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(f"missing oracle fields: {', '.join(missing)}")
        return cls(
            task_id=str(payload["task_id"]),
            step_id=str(payload["step_id"]),
            task_snapshot=dict(payload["task_snapshot"]),
            eligible_rule_ids=tuple(str(item) for item in payload["eligible_rule_ids"]),
            trigger_gold={
                str(key): bool(value)
                for key, value in dict(payload.get("trigger_gold", {})).items()
            },
            required_item_ids=tuple(
                str(item) for item in payload.get("required_item_ids", ())
            ),
            ideal_item_ids=tuple(
                str(item) for item in payload.get("ideal_item_ids", ())
            ),
            annotators=tuple(str(item) for item in payload.get("annotators", ())),
            adjudicator=(
                str(payload["adjudicator"])
                if payload.get("adjudicator") is not None
                else None
            ),
            notes=str(payload.get("notes", "")),
            schema_version=str(
                payload.get("schema_version", CONTEXT_ORACLE_SCHEMA_VERSION)
            ),
        )


class ContextOracleDataset:
    def __init__(self, records: list[ContextOracleStep]) -> None:
        self.records = list(records)
        keys = [(record.task_id, record.step_id) for record in records]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate task_id/step_id in context oracle")
        self._index = {
            (record.task_id, record.step_id): record for record in records
        }

    def get(self, task_id: str, step_id: str) -> ContextOracleStep | None:
        return self._index.get((task_id, step_id))

    @classmethod
    def load(cls, path: str | Path) -> "ContextOracleDataset":
        records: list[ContextOracleStep] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(ContextOracleStep.from_dict(json.loads(line)))
        return cls(records)

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            "\n".join(
                json.dumps(record.to_dict(), ensure_ascii=False)
                for record in self.records
            )
            + ("\n" if self.records else ""),
            encoding="utf-8",
        )
        return destination
