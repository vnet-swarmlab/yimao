"""Coordinates and task contract for a reproducible progress assessment."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EvaluationContext:
    run_id: str = ""
    turn_id: int = 0
    task_epoch: int | None = None
    start_step: int = 0
    end_step: int | None = None
    release_version: str | None = None
    release_hash: str | None = None
    task_contract: dict = field(default_factory=dict)

    @classmethod
    def load(cls, run_dir: Path | None):
        if run_dir is None:
            return cls()
        try:
            raw = json.loads((Path(run_dir) / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        return cls(run_id=raw.get("session_id", Path(run_dir).name),
                   turn_id=int(raw.get("turns") or 0), task_epoch=raw.get("task_epoch"),
                   start_step=int(raw.get("turn_start_step") or 0), end_step=raw.get("steps") or None,
                   release_version=raw.get("release_version"), release_hash=raw.get("release_hash"),
                   task_contract=raw.get("completion_contract") or {})

    def select(self, steps):
        selected = [step for step in steps if step.step > self.start_step
                    and (self.end_step is None or step.step <= self.end_step)]
        epoch = self.task_epoch
        if epoch is None:
            epoch = next((step.task_epoch for step in reversed(selected) if step.task_epoch is not None), None)
        return [step for step in selected if epoch is None or step.task_epoch == epoch]
