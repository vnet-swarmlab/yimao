"""Resolve evidence to external observations, never to control-plane echoes."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Callable

from sn_agent.runtime.trace import AgentStep, TraceRecorder

CONTROL_TOOLS = frozenset({
    "task_plan", "verification", "handoff_to_goal", "consult_goal", "review_action",
    "progress_monitor",
})
_FAILED = frozenset({"error", "failure", "failed", "blocked", "rejected", "cancelled"})
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")


@dataclass(frozen=True, slots=True)
class EvidenceVerification:
    verified: bool
    references: tuple[str, ...] = ()
    reason: str = ""
    source_references: tuple[str, ...] = ()


def _claim_supported(claim: str, observation: str) -> bool:
    result = _structured_tool_result(observation)
    if result is not None and isinstance(result.get("output"), str):
        observation = result["output"]
    normalized_claim = " ".join(_ANSI.sub("", str(claim or "")).split()).casefold()
    normalized_observation = " ".join(_ANSI.sub("", str(observation or "")).split()).casefold()
    return bool(normalized_claim and normalized_claim in normalized_observation)


def _calls(step: AgentStep) -> list[dict]:
    try:
        value = json.loads(step.action)
        return value if isinstance(value, list) else []
    except (ValueError, TypeError):
        return []


def observation_events(step: AgentStep) -> list[dict]:
    """Keep event boundaries; legacy mixed batches cannot use combined output."""
    events = [dict(event) for event in (step.tool_events or []) if isinstance(event, dict)]
    calls = _calls(step)
    if not events:
        events = [{"name": call.get("tool", ""), "status": step.action_status}
                  for call in calls]
    if not events:
        events = [{"name": step.action, "status": step.action_status}]
    for event in events:
        if not event.get("status"):
            event["status"] = step.action_status
        if "observation" not in event:
            event["observation"] = (step.environment_response if len(events) == 1
                                    else str(event.get("detail") or ""))
    return events


def _forwarded_refs(text: str) -> list[int]:
    # Historical dict tool results used Python repr; new reports may use JSON.
    if len(text) > 100_000:
        return []
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            return []
    if not isinstance(value, dict):
        return []
    return [int(match.group(1)) for ref in value.get("evidence_refs", ())
            if (match := re.fullmatch(r"step:(\d+)", str(ref)))]


def _structured_tool_result(text: str) -> dict | None:
    if len(text) > 100_000:
        return None
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            return None
    return value if isinstance(value, dict) else None


def _timed_out_process_output(step: AgentStep, event: dict) -> str:
    """Recover stdout from interactive processes killed after useful output."""
    if str(event.get("name") or "") in CONTROL_TOOLS:
        return ""
    if str(event.get("status") or "").lower() not in _FAILED:
        return ""
    result = _structured_tool_result(step.environment_response)
    if not result or result.get("timed_out") is not True:
        return ""
    output = result.get("output")
    if not isinstance(output, str) or not output.strip():
        return ""
    return output


def verify_step_references(
    recorder: TraceRecorder,
    step_numbers: list[int] | tuple[int, ...],
    *,
    before_step: int | None = None,
    task_epoch: int | None = None,
    claim: str | None = None,
    allow_failed: bool = False,
    out_of_scope: "Callable[[list[int]], list[int]] | None" = None,
) -> EvidenceVerification:
    """Check every reference and follow verification reports to original output.

    This proves provenance and (when supplied) an exact observation excerpt.
    Whether that observation satisfies a task criterion remains a separate Goal
    judgment. A successful command alone never establishes that judgment.
    """
    if not step_numbers or any(not isinstance(n, int) or isinstance(n, bool) or n <= 0
                            or (before_step is not None and n >= before_step)
                            for n in step_numbers):
        return EvidenceVerification(False, reason="no valid prior step references")
    requested = tuple(dict.fromkeys(step_numbers))
    # 对象作用域：绑定版本开启前的观察描述的是**另一个**对象，既不能支撑当前
    # 验收，也不该被转引。调用方不提供判据时完全不生效——没有注册绑定的任务
    # （普通开发、检索、一次性 shell）不因此多出任何门槛。
    if out_of_scope is not None:
        stale = out_of_scope(list(requested))
        if stale:
            return EvidenceVerification(
                False,
                reason=(
                    "evidence belongs to a retired object binding: "
                    + ", ".join(f"step:{number}" for number in sorted(stale))
                ),
            )
    sources: set[int] = set()

    def resolve(number: int, visited: frozenset[int]) -> list[str]:
        if number in visited or len(visited) >= 32:
            return []
        step = recorder.read_step(number)
        if (step is None or step.action == "final_answer"
                or (task_epoch is not None and step.task_epoch != task_epoch)):
            return []
        observations = []
        for event in observation_events(step):
            name = str(event.get("name") or "")
            output = str(event.get("observation") or "")
            if not allow_failed and str(event.get("status") or "").lower() in _FAILED:
                recovered = _timed_out_process_output(step, event)
                if recovered:
                    observations.append(recovered)
                    sources.add(number)
                continue
            if name == "verification":
                refs = _forwarded_refs(output)
                if not refs or any(ref >= number or ref <= 0 for ref in refs):
                    continue
                resolved = [resolve(ref, visited | {number}) for ref in refs]
                if all(resolved):
                    observations.extend(text for group in resolved for text in group)
            elif name not in CONTROL_TOOLS and output.strip():
                observations.append(output)
                sources.add(number)
        return observations

    observations = []
    references = tuple(f"step:{number}" for number in requested)
    for number in requested:
        resolved = resolve(number, frozenset())
        if not resolved:
            return EvidenceVerification(False, reason="reference has no eligible external observation")
        observations.extend(resolved)
    if claim is not None and not any(_claim_supported(claim, text) for text in observations):
        return EvidenceVerification(False, references,
                                    "completion evidence is not a verbatim excerpt of the referenced observations")
    return EvidenceVerification(True, references, "external observation references verified",
                                tuple(f"step:{n}" for n in sorted(sources)))


def find_step_references(recorder: TraceRecorder, claim: str, *, limit: int = 64) -> list[int]:
    """Resolve recent exact quotes; explicit references need no recent-window search."""
    if not str(claim or "").strip():
        return []
    for step in reversed(recorder.recent_steps(limit)):
        if verify_step_references(recorder, [step.step], claim=claim).verified:
            return [step.step]
    return []


__all__ = ["EvidenceVerification", "verify_step_references", "find_step_references"]
