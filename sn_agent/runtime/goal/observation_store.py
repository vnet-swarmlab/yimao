"""Append-only free-form Action Agent reports with trace-backed evidence status."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sn_agent.runtime.evidence_verifier import verify_step_references
from sn_agent.runtime.goal.action_handoff import ObservationReport
from sn_agent.runtime.trace import TraceRecorder
from sn_agent.utils.redaction import redact_tree

_STEP_REFERENCE = re.compile(r"^step\s*:\s*(\d+)$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class StoredEvidence:
    reference: str
    verified: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class StoredObservation:
    report_id: str
    authorization_id: str
    summary: str
    extras: dict[str, Any]
    evidence: tuple[StoredEvidence, ...]

    @property
    def verified_refs(self) -> tuple[str, ...]:
        return tuple(item.reference for item in self.evidence if item.verified)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "authorization_id": self.authorization_id,
            "summary": self.summary,
            "extras": self.extras,
            "evidence": [asdict(item) for item in self.evidence],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "StoredObservation":
        return cls(
            report_id=str(value["report_id"]),
            authorization_id=str(value["authorization_id"]),
            summary=str(value["summary"]),
            extras=dict(value.get("extras") or {}),
            evidence=tuple(
                StoredEvidence(
                    reference=str(item.get("reference") or ""),
                    verified=bool(item.get("verified")),
                    reason=str(item.get("reason") or ""),
                )
                for item in value.get("evidence", ())
                if isinstance(item, dict)
            ),
        )


class ObservationStore:
    """Store reports without inferring domain facts from their free-form text."""

    def __init__(self, run_dir: str | Path, recorder: TraceRecorder) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.recorder = recorder
        self.path = self.run_dir / "observations.jsonl"
        self._observations: dict[str, StoredObservation] = {}

    @classmethod
    def load(cls, run_dir: str | Path, recorder: TraceRecorder) -> "ObservationStore":
        store = cls(run_dir, recorder)
        if not store.path.exists():
            return store
        for line in store.path.read_text(encoding="utf-8").splitlines():
            try:
                raw = json.loads(line)
                observation = StoredObservation.from_dict(raw)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            store._observations[observation.report_id] = observation
        return store

    def append(self, report: ObservationReport) -> StoredObservation:
        if report.report_id in self._observations:
            return self._observations[report.report_id]
        evidence = tuple(self._verify(reference) for reference in report.evidence_refs)
        extras = dict(report.extras)
        recent = extras.pop("recent_evidence", None)
        if recent is not None:
            steps = [
                int(item["step"])
                for item in recent
                if isinstance(item, dict) and str(item.get("step", "")).isdigit()
            ] if isinstance(recent, list) else []
            extras["trajectory_archive"] = {
                "omitted_steps": len(recent) if isinstance(recent, list) else None,
                "first_step": min(steps) if steps else None,
                "last_step": max(steps) if steps else None,
                "source": "history.jsonl",
            }
        observation = StoredObservation(
            report_id=report.report_id,
            authorization_id=report.authorization_id,
            summary=report.summary,
            extras=extras,
            evidence=evidence,
        )
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(redact_tree(observation.to_dict()), ensure_ascii=False) + "\n")
        self._observations[observation.report_id] = observation
        return observation

    def get(self, report_id: str) -> StoredObservation | None:
        return self._observations.get(report_id)

    def latest(self) -> StoredObservation | None:
        return next(reversed(self._observations.values()), None) if self._observations else None

    def _verify(self, reference: str) -> StoredEvidence:
        match = _STEP_REFERENCE.match(str(reference).strip())
        if match is None:
            return StoredEvidence(str(reference), False, "unsupported evidence reference")
        result = verify_step_references(self.recorder, [int(match.group(1))])
        return StoredEvidence(str(reference), result.verified, result.reason)
