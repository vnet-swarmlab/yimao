"""Plugin registry for objective progress signals used by offline evaluation."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class ProgressSignal:
    """One objective progress observation extracted from a run trace."""

    value: float
    normalized: float
    evidence: str
    has_signal: bool
    source: str = "custom"
    unit: str = "score"
    status: str = "observed"
    evidence_level: str = "unspecified"
    evidence_refs: tuple[str, ...] = ()
    direction: str = "higher_is_better"
    reference_version: str = "configured-v1"


ProgressExtractor = Callable[[list, float], "ProgressSignal | None"]
PROGRESS_EXTRACTORS: dict[str, ProgressExtractor] = {}


def objective_progress_delta(steps: list, reference: float) -> ProgressSignal | None:
    """Measure run-local change from the generic AgentStep progress contract."""
    groups: dict[tuple, list[float]] = {}
    for step in steps:
        raw = getattr(step, "objective_progress", None)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        if not math.isfinite(raw):
            return ProgressSignal(0, 0, "nonfinite progress", False, status="invalid")
        key = (getattr(step, "objective_progress_source", None), getattr(step, "task_epoch", None))
        groups.setdefault(key, []).append(float(raw))
    # A scalar cannot combine unrelated units or reset epochs. Explicit extractors
    # handle known sources independently; ambiguous legacy data remains unknown.
    if len(groups) != 1:
        return None
    (source, _epoch), values = next(iter(groups.items()))
    if len(values) < 2:
        return None
    value = values[-1] - values[0]
    normalized = max(-1.0, min(1.0, value / reference)) if reference > 0 else 0.0
    return ProgressSignal(value, normalized,
                          f"objective progress delta={value:g} ({values[0]:g} -> {values[-1]:g})",
                          True, source=source or "legacy", unit=source or "unknown",
                          evidence_level="diagnostic" if source is None else "reference_verified")


PROGRESS_EXTRACTORS["objective_progress_delta"] = objective_progress_delta


def completed_subgoals(steps: list, reference: float) -> ProgressSignal | None:
    """Count model-declared plan steps for diagnostics, never as verified progress."""
    from sn_agent.evolver.stall_detector import analyze_plan_progress

    summary = analyze_plan_progress(steps)
    if not summary.used_plan:
        return None
    value = float(summary.distinct_completed)
    normalized = min(1.0, value / reference) if reference > 0 else 0.0
    evidence = f"completed subgoals={value:g} (task_plan 声明并回填)"
    return ProgressSignal(value, normalized, evidence, True, source="task_plan",
                          unit="declared_goal_count", evidence_level="declared")


PROGRESS_EXTRACTORS["completed_subgoals"] = completed_subgoals


def register_extractor(name: str, extractor: ProgressExtractor) -> None:
    """Register an evaluator supplied by an integration or skill package."""
    PROGRESS_EXTRACTORS[name] = extractor


def get_extractor(name: str) -> ProgressExtractor | None:
    return PROGRESS_EXTRACTORS.get(name)


def verified_subgoals(steps: list, reference: float, *, prior_steps: list | None = None,
                      recorder=None) -> ProgressSignal | None:
    """Count newly emitted goals with framework-checked references, never declarations.

    Reference verification establishes provenance, not satisfaction of a task criterion.
    Unbounded counts use a monotone transform without an artificial hard ceiling.
    """
    events: set[tuple] = set()
    seen_goals = {(getattr(step, "task_epoch", None), goal)
                  for step in prior_steps or [] for goal in getattr(step, "objective_event_ids", ())}
    seen_evidence = {(getattr(step, "task_epoch", None), tuple(sorted(getattr(step, "objective_evidence_refs", ()))))
                     for step in prior_steps or [] if getattr(step, "objective_evidence_refs", ())}
    refs: set[str] = set()
    observed = False
    incomplete = False
    for step in steps:
        if getattr(step, "objective_progress_source", None) != "verified_goal_completion":
            continue
        observed = True
        evidence = tuple(getattr(step, "objective_evidence_refs", ()) or ())
        if not evidence or (getattr(step, "reward_signal_confidence", 0) or 0) < 0.8:
            incomplete = incomplete or bool(getattr(step, "objective_event_ids", ()))
            continue
        if recorder is not None:
            import re

            from sn_agent.runtime.evidence_verifier import verify_step_references

            numbers = [int(match.group(1)) for ref in evidence
                       if (match := re.fullmatch(r"step:(\d+)", str(ref)))]
            if len(numbers) != len(evidence) or not verify_step_references(
                recorder, numbers, before_step=step.step,
            ).verified:
                incomplete = True
                continue
        for goal_id in getattr(step, "objective_event_ids", ()) or ():
            goal_key = (getattr(step, "task_epoch", None), goal_id)
            evidence_key = (getattr(step, "task_epoch", None), tuple(sorted(evidence)))
            if goal_key not in seen_goals and evidence_key not in seen_evidence:
                events.add(goal_key)
                refs.update(evidence)
            seen_goals.add(goal_key)
            seen_evidence.add(evidence_key)
    if not observed:
        return None
    value = float(len(events))
    normalized = value / (reference + value) if reference > 0 else 0.0
    return ProgressSignal(value, normalized, f"new reference-verified goals={value:g}", not incomplete,
                          status="missing_evidence" if incomplete else "observed",
                          source="verified_goal_completion", unit="new_goal_count",
                          evidence_level="reference_verified", evidence_refs=tuple(sorted(refs)),
                          reference_version="count-soft-scale-v1")


PROGRESS_EXTRACTORS["verified_subgoals"] = verified_subgoals
