"""Persistent free-form reflections with evidence references."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from sn_agent.utils.redaction import redact_tree


@dataclass
class ReflectionRecord:
    text: str
    step: int
    evidence_steps: list[int]
    status: str = "active"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ReflectionRecord":
        return cls(
            text=str(data.get("text", "")).strip(),
            step=int(data.get("step", 0)),
            evidence_steps=[int(item) for item in data.get("evidence_steps", [])],
            status=str(data.get("status", "active")),
        )


class ReflectionStore:
    """Append-only reflection journal; later records supersede stale ones."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.records = self._load()

    def _load(self) -> list[ReflectionRecord]:
        if not self.path.exists():
            return []
        records: list[ReflectionRecord] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                record = ReflectionRecord.from_dict(json.loads(line))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            if record.text:
                records.append(record)
        return records

    def append(self, record: ReflectionRecord) -> None:
        if not record.text:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records.append(record)
        payload = redact_tree(record.to_dict())
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def recent_active(self, limit: int = 3) -> list[ReflectionRecord]:
        return [item for item in self.records if item.status == "active"][-limit:]

    def last_step(self) -> int:
        return self.records[-1].step if self.records else 0

