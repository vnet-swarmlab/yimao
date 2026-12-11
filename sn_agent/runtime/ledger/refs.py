"""Evidence reference parsing and resolution (PRD §5.3)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REF_RE = re.compile(r"^(?:(step|user|mem|res):(\S+)|([FQX])(\d+))$")
INLINE_REF_RE = re.compile(r"\b(?:step:\d+|user:\d+|mem:[\w.-]+|res:[\w.-]+|[FQX]\d+)\b")


def parse_ref(ref: Any) -> tuple[str, str] | None:
    """Return ``(kind, value)`` such as ``("step", "12")`` or ``("F", "3")``."""
    match = REF_RE.match(str(ref or "").strip())
    if not match:
        return None
    if match.group(1):
        return match.group(1), match.group(2)
    return match.group(3), match.group(4)


def ref_step(ref: Any) -> int | None:
    parsed = parse_ref(ref)
    return int(parsed[1]) if parsed and parsed[0] == "step" and parsed[1].isdigit() else None


def _tools(row: dict[str, Any]) -> set[str]:
    try:
        calls = json.loads(str(row.get("action") or ""))
    except (TypeError, ValueError):
        return set()
    return {str(call.get("tool")) for call in calls if isinstance(call, dict)} if isinstance(calls, list) else set()


def _report(row: dict[str, Any]) -> str:
    """What Action told Goal when it handed a goal back: how it did it, in its own words."""
    try:
        calls = json.loads(str(row.get("action") or ""))
    except (TypeError, ValueError):
        return ""
    return "\n".join(str((call.get("arguments") or {}).get("report") or "") for call in calls
                     if isinstance(call, dict) and call.get("tool") == "handoff_to_goal") if isinstance(calls, list) else ""


def _summary(row: dict[str, Any]) -> str:
    action = str(row.get("action") or "")
    try:
        calls = json.loads(action)
        if isinstance(calls, list):
            action = "; ".join(
                f"{call.get('tool')}({json.dumps(call.get('arguments'), ensure_ascii=False)[:60]})"
                for call in calls if isinstance(call, dict)
            )
    except (TypeError, ValueError):
        pass
    response = str(row.get("environment_response") or "")
    first = next((line.strip() for line in response.splitlines() if line.strip()), "")
    status = row.get("action_status") or "ok"
    return f"{action[:120]} → {status} · {first[:80]}"


class HistoryIndex:
    """Incrementally indexes step numbers written to ``history.jsonl``."""

    def __init__(self, run_dir: str | Path | None) -> None:
        self.path = Path(run_dir) / "history.jsonl" if run_dir else None
        self._offset = 0
        self._steps: set[int] = set()
        self._summaries: dict[int, str] = {}
        self._tools: dict[int, set[str]] = {}
        self._reports: dict[int, str] = {}

    def _refresh(self) -> None:
        if self.path is None or not self.path.exists():
            return
        with self.path.open("rb") as stream:
            stream.seek(self._offset)
            for raw in stream:
                if not raw.endswith(b"\n"):
                    break  # partial line: re-read next time
                self._offset += len(raw)
                try:
                    row = json.loads(raw)
                    step = row.get("step")
                except (ValueError, AttributeError):
                    continue
                if isinstance(step, int):
                    self._steps.add(step)
                    self._summaries[step] = _summary(row)
                    self._tools[step] = _tools(row)
                    if report := _report(row):
                        self._reports[step] = report

    def summaries(self, up_to: int, *, skip_tools: frozenset[str] = frozenset()) -> dict[int, str]:
        """One-line archive summaries for every recorded step ≤ ``up_to``.

        Steps that only called ``skip_tools`` (Goal control transactions) are
        omitted: resolved coordination is not task evidence.
        """
        self._refresh()
        return {step: text for step, text in self._summaries.items()
                if step <= up_to and not (self._tools.get(step) and self._tools[step] <= skip_tools)}

    def reports(self, up_to: int) -> dict[int, str]:
        """Action's handoff reports to Goal by step, ≤ ``up_to``."""
        self._refresh()
        return {step: text for step, text in self._reports.items() if step <= up_to}

    def has(self, step: int) -> bool:
        if step not in self._steps:
            self._refresh()
        return step in self._steps

    def get(self, step: int) -> dict[str, Any] | None:
        if self.path is None or not self.has(step):
            return None
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("step") == step:
                    return row
        return None


class RefResolver:
    """Checks that references point at evidence that actually exists (R-8)."""

    def __init__(self, *, history: HistoryIndex | None = None, resources: Any = None) -> None:
        self.history = history
        self.resources = resources

    def exists(self, ref: Any, state: dict[str, Any], current_step: int) -> bool:
        parsed = parse_ref(ref)
        if parsed is None:
            return False
        kind, value = parsed
        if kind == "step":
            if not value.isdigit():
                return False
            step = int(value)
            if step < 1 or step > current_step:
                return False
            return self.history is None or self.history.has(step)
        if kind == "user":
            return any(item["id"] == f"U{value}" for item in state["anchor"])
        if kind == "mem":
            return value in state["memory_queries"]
        if kind == "res":
            return self.resources is not None and self.resources.exists(value)
        section = {"F": "facts", "Q": "questions", "X": "failures"}[kind]
        return any(item["id"] == f"{kind}{value}" for item in state[section])
