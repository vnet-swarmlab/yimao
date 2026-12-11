"""Curation trigger events E-1…E-7 (PRD §5.6.1)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

# Events that bypass ``min_interval_steps``.
URGENT_EVENTS = frozenset({"E-1", "E-5", "E-7"})


class EventDetector:
    def __init__(
        self,
        *,
        periodic_steps: int = 16,
        stagnation_steps: int = 5,
        repeated_failure_threshold: int = 2,
        repeated_failure_window: int = 20,
        goal_state_fn: Callable[[], tuple[str | None, dict[str, str]]] | None = None,
        salient_keys: set[str] | None = None,
    ) -> None:
        self.periodic_steps = periodic_steps
        self.stagnation_steps = stagnation_steps
        self.repeated_failure_threshold = repeated_failure_threshold
        self.repeated_failure_window = repeated_failure_window
        self.goal_state_fn = goal_state_fn
        self.salient_keys = set(salient_keys or ())
        self._goal_state: tuple[str | None, dict[str, str]] | None = None
        self._seen_readings: set[str] = set()

    def detect(self, state: dict[str, Any], step: int) -> list[dict[str, str]]:
        events: list[dict[str, str]] = []
        curation = state["curation"]

        if self.goal_state_fn is not None:
            current = self.goal_state_fn()
            previous, self._goal_state = self._goal_state, current
            if previous is not None and previous != current:
                focus_before, statuses_before = previous
                focus_now, statuses_now = current
                changed = [goal for goal, status in statuses_now.items()
                           if statuses_before.get(goal) != status
                           and status in {"completed", "failed", "blocked"}]
                if focus_before != focus_now or changed:
                    events.append({"type": "E-1", "detail": f"focus {focus_before}→{focus_now}; terminal {changed}"})

        changed_keys = []
        for key, reading in state["readings"].items():
            if reading["changed_step"] == step and key in self._seen_readings:
                changed_keys.append(key)
            self._seen_readings.add(key)
        changed_keys += [fact["key"] for fact in state["facts"]
                         if fact.get("key") in self.salient_keys and fact["created_step"] == step
                         and fact["source"] == "program"]
        if changed_keys:
            events.append({"type": "E-2", "detail": f"readings changed: {sorted(set(changed_keys))}"})

        # A met criterion is supposed to stay put, and one never observed (None) is not measured
        # at all; only observed, unmet readings can stagnate.
        readings = [r for r in state["readings"].values() if not r.get("satisfied") and r["value"] is not None]
        if readings and all(r["unchanged_steps"] >= self.stagnation_steps for r in readings) \
                and curation["last_success_step"] <= step - self.stagnation_steps:
            events.append({"type": "E-3", "detail": f"criteria unchanged for ≥{self.stagnation_steps} steps"})

        for failure in state["failures"]:
            recent = [s for s in failure.get("steps", []) if s > step - self.repeated_failure_window]
            if failure["last_step"] == step and len(recent) >= self.repeated_failure_threshold:
                events.append({"type": "E-4", "detail": f"{failure['id']} failed {len(recent)} times"})

        if step - curation["last_success_step"] >= self.periodic_steps and curation["curated_through_step"] < step:
            events.append({"type": "E-6", "detail": f"{step - curation['last_success_step']} steps since last curation"})
        return events


def merge_events(pending: list[dict[str, str]], new: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep one entry per event type; the latest detail wins."""
    merged = {event["type"]: event for event in pending}
    merged.update({event["type"]: event for event in new})
    return [merged[key] for key in sorted(merged)]
