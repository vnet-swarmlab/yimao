"""Deterministic per-step ledger updates (PRD §5.5)."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
from collections.abc import Callable
from typing import Any, Protocol

from loguru import logger

from sn_agent.runtime.ledger.store import LedgerStore, Op
from sn_agent.runtime.trace import AgentStep

_FAILED_STATUSES = {"failed", "error", "rejected", "blocked", "cancelled"}


class LedgerExtractor(Protocol):
    name: str
    salient_keys: frozenset[str]

    def extract(self, step: AgentStep, ledger: dict[str, Any]) -> list[Op]: ...


# How long to wait is not part of what was done: `help` with wait_ms 3000 or 5000 is one action.
_TIMING_ARGS = frozenset({"wait_ms", "timeout", "timeout_ms", "yield_time_ms"})


def _canonical(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _canonical(item) for key, item in sorted(value.items()) if key not in _TIMING_ARGS}
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    if isinstance(value, str):
        return " ".join(value.lower().split())
    return value


def _normalize_response(text: str) -> str:
    return " ".join(re.sub(r"\d", "#", text[:200]).split())


def _calls(step: AgentStep) -> list[dict[str, Any]]:
    try:
        calls = json.loads(step.action)
    except (TypeError, ValueError):
        return []
    return [call for call in calls if isinstance(call, dict)] if isinstance(calls, list) else []


def failure_signature(step: AgentStep) -> str:
    """P-2: tool + canonical args + response class, stable across retries."""
    calls = [{"tool": call.get("tool"), "arguments": _canonical(call.get("arguments"))}
             for call in _calls(step)] or step.action
    response_class = f"{step.action_status or ''}:{_normalize_response(step.environment_response or '')}"
    payload = json.dumps(calls, ensure_ascii=False, sort_keys=True) + "|" + response_class
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def is_poll_tool_call(tool_name: str, arguments: Any) -> bool:
    """Whether a tool invocation only polls a running python/shell process."""
    args = arguments if isinstance(arguments, dict) else {}
    if tool_name == "python":
        return not str(args.get("code") or "").strip() and not args.get("interrupt") and not args.get("reset")
    if tool_name == "write_stdin":
        return not (args.get("chars") or args.get("input") or "") and not args.get("terminate") and not args.get("close_stdin")
    return False


def _is_running_poll(step: AgentStep, calls: list[dict[str, Any]]) -> bool:
    if not calls or not all(is_poll_tool_call(str(c.get("tool") or ""), c.get("arguments")) for c in calls):
        return False
    if str(step.action_status or "").lower() == "running":
        return True
    response = (step.environment_response or "").strip()
    if response.startswith("{"):
        try:
            data = json.loads(response)
            return isinstance(data, dict) and data.get("status") == "running"
        except ValueError:
            return False
    return False


def repeat_signature(step: AgentStep) -> str | None:
    """Signature of a successful step for "repeated without new information"; None = not counted."""
    calls = _calls(step)
    if calls and all(call.get("tool") == "context_resource_read" for call in calls):
        # Re-reading the same resource page is a repeat whatever the receipt says.
        payload = json.dumps([_canonical(call.get("arguments")) for call in calls], ensure_ascii=False, sort_keys=True)
        return "read:" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
    if _is_running_poll(step, calls):
        return None  # polling an active run is waiting, not a stuck repeat
    if not (step.environment_response or "").strip():
        return None  # an empty poll carries no information either way
    return failure_signature(step)


def step_failed(step: AgentStep) -> bool:
    if str(step.action_status or "").lower() in _FAILED_STATUSES or step.failure_category:
        return True
    return any(str(event.get("status")) == "error" for event in step.tool_events or [])


def action_summary(step: AgentStep, limit: int = 80) -> str:
    calls = _calls(step)
    if not calls:
        return str(step.action)[:limit]
    parts = []
    for call in calls:
        arguments = call.get("arguments")
        text = json.dumps(arguments, ensure_ascii=False) if not isinstance(arguments, str) else arguments
        parts.append(f"{call.get('tool')}({text})")
    summary = "; ".join(parts)
    return summary if len(summary) <= limit else summary[: limit - 1] + "…"


class CoreExtractor:
    """Domain-agnostic extraction: failures and keyed environment facts."""

    name = "core"
    salient_keys: frozenset[str] = frozenset()

    def __init__(self, *, focus_fn: Callable[[], str] | None = None,
                 repeat_window: int = 20) -> None:
        self.focus_fn = focus_fn or (lambda: "global")
        self.repeat_window = repeat_window
        # ponytail: in-memory only, a resumed run starts counting repeats afresh.
        self._last_seen: dict[str, int] = {}

    def extract(self, step: AgentStep, ledger: dict[str, Any]) -> list[Op]:
        ref = [f"step:{step.step}"]
        ops: list[Op] = []
        if step_failed(step):
            first = (step.environment_response or "").strip().splitlines()
            ops.append(Op("upsert_failure", {
                "signature": failure_signature(step),
                "summary": (action_summary(step, 120) + " → " + (first[0] if first else ""))[:290],
                "scope": self.focus_fn(),
                "evidence_refs": ref,
            }))
        elif (signature := repeat_signature(step)) is not None:
            previous = self._last_seen.get(signature)
            self._last_seen[signature] = step.step
            if previous is not None and step.step - previous <= self.repeat_window:
                first = (step.environment_response or "").strip().splitlines()
                ops.append(Op("upsert_failure", {
                    "signature": signature, "kind": "repeat",
                    "summary": ("重复无新信息：" + action_summary(step, 120) + " → " + (first[0] if first else ""))[:290],
                    "scope": self.focus_fn(),
                    "evidence_refs": [f"step:{previous}", *ref],
                    "steps": [previous, step.step],
                }))
        if isinstance(step.environment_state, dict):
            for key, value in step.environment_state.items():
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=False, sort_keys=True)
                text = f"{key} = {value}"
                if len(text) > 290:
                    continue
                ops.append(Op("add_fact", {
                    "text": text, "key": str(key), "value": value, "scope": "global",
                    "status": "verified", "source": "program", "evidence_refs": ref,
                }))
        return ops


def load_extractors(names: list[str], *, core: CoreExtractor) -> list[LedgerExtractor]:
    """Resolve ``extractors`` config; unknown or broken plugins fail startup."""
    extractors: list[LedgerExtractor] = []
    for name in names:
        if name == "core":
            extractors.append(core)
            continue
        module_name, _, attr = name.partition(":")
        if not attr:
            raise ValueError(f"extractor {name!r} must be 'module:attr'")
        target = getattr(importlib.import_module(module_name), attr)
        extractors.append(target() if isinstance(target, type) else target)
    return extractors


class LedgerUpdater:
    """Runs extractors and criterion readings after each recorded step."""

    def __init__(
        self,
        store: LedgerStore,
        extractors: list[LedgerExtractor],
        *,
        criteria_fn: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.store = store
        self.extractors = extractors
        self.criteria_fn = criteria_fn

    @property
    def salient_keys(self) -> set[str]:
        return {key for extractor in self.extractors for key in getattr(extractor, "salient_keys", ())}

    def on_step(self, step: AgentStep) -> None:
        if step.action == "final_answer":
            return
        ops: list[Op] = []
        for extractor in self.extractors:
            try:
                ops.extend(extractor.extract(step, self.store.state))
            except Exception:  # noqa: BLE001 - one plugin must not stop the run
                logger.exception("Ledger extractor {} failed at step {}", extractor.name, step.step)
        for criterion in (self.criteria_fn() if self.criteria_fn else []) or []:
            if criterion.get("key"):
                ops.append(Op("set_reading", {
                    "key": criterion["key"], "value": criterion.get("observed_value"),
                    "target": f"{criterion.get('operator', '')}{criterion.get('target', '')}",
                    "satisfied": bool(criterion.get("satisfied")),
                }))
        if ops:
            self.store.apply(ops, writer="program", step=step.step)
