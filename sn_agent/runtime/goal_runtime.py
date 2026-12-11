"""Plan projection and persistence for the live goal tree."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from sn_agent.runtime.events import EventStore
from sn_agent.runtime.evidence_verifier import EvidenceVerification
from sn_agent.runtime.goal.persistence import save_json
from sn_agent.runtime.goal_decomposition_loop import GoalDecompositionLoop
from sn_agent.runtime.plan_goal_bridge import PlanGoalBridge, PlanGoalSyncResult
from sn_agent.runtime.task_requirements import TaskRequirements


class GoalRuntime:
    """Single production facade for goals, feasibility, plans, and persistence."""

    schema_version = 2

    def __init__(
        self,
        loop: GoalDecompositionLoop,
        *,
        event_store: EventStore | None = None,
        internal_task_policy: str = "",
    ) -> None:
        self.loop = loop
        self.event_store = event_store
        self.plan_bridge = PlanGoalBridge(loop)
        self.requirements = TaskRequirements.from_text(loop.tree.get(loop.tree.root_id).description)
        self.internal_task_policy = str(internal_task_policy or "").strip()
        # Retained for old state files; notices no longer authorize completion.
        # Program/Goal disagreements now require an explicit scoped review.
        self.completion_evidence_guard_notices: set[str] = set()
        self.world_memory: Any = None  # long-term memory; Goal reads procedures from it (memory-v1 §5.9)

    @property
    def tree(self):
        return self.loop.tree

    @property
    def ledger(self):
        return self.loop.ledger

    @property
    def goal_ids(self) -> dict[str, str]:
        return self.plan_bridge.goal_ids


    def sync_plan(
        self,
        steps: list[dict[str, Any]],
        *,
        step_number: int,
        evidence_verifications: Mapping[int, EvidenceVerification] | None = None,
    ) -> PlanGoalSyncResult:
        """把一份完整 ``task_plan`` 快照投影到目标树。

        **生产路径已不调用本方法**：Goal Agent 接管后树状态由 GoalAgent 独占，
        ``task_plan.on_update`` 被置为 ``None``。保留供测试与未接管 Goal 的调用方使用。
        """
        result = self.plan_bridge.sync(
            steps,
            step_number=step_number,
            evidence_verifications=evidence_verifications,
        )
        self._emit(
            "plan_projected",
            {
                "changed": result.changed,
                "focus_changed": result.focus_changed,
                "focus_id": result.focus_id,
                "completed_goal_ids": [item.goal_id for item in result.completed],
                "superseded_goal_ids": list(result.superseded_goal_ids),
            },
            step=step_number,
        )
        return result

    def structure(self):
        return self.loop.structure()

    def to_dict(self) -> dict[str, Any]:
        value = self.loop.to_dict()
        value["runtime"] = {
            "schema_version": self.schema_version,
            "internal_task_policy": self.internal_task_policy,
            "completion_evidence_guard_notices": sorted(
                self.completion_evidence_guard_notices
            ),
        }
        value["task_requirements"] = self.requirements.to_dict()
        return value

    def save(self, path: str | Path) -> None:
        save_json(Path(path), self.to_dict())

    @classmethod
    def from_loop(
        cls,
        loop: GoalDecompositionLoop,
        *,
        event_store: EventStore | None = None,
        internal_task_policy: str = "",
    ) -> "GoalRuntime":
        return cls(loop, event_store=event_store, internal_task_policy=internal_task_policy)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        event_store: EventStore | None = None,
    ) -> "GoalRuntime":
        metadata = data.get("runtime") if isinstance(data.get("runtime"), dict) else {}
        runtime = cls(
            GoalDecompositionLoop.from_dict(data),
            event_store=event_store,
            internal_task_policy=str(metadata.get("internal_task_policy") or ""),
        )
        if isinstance(data.get("task_requirements"), dict):
            runtime.requirements = TaskRequirements.from_dict(data["task_requirements"])
        notices = metadata.get("completion_evidence_guard_notices", ())
        if isinstance(notices, list):
            runtime.completion_evidence_guard_notices = {
                str(item) for item in notices if str(item).strip()
            }
        return runtime

    def set_internal_task_policy(self, policy: str) -> None:
        """Persist a cross-cutting execution policy outside the visible tree."""
        self.internal_task_policy = str(policy or "").strip()

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        event_store: EventStore | None = None,
    ) -> "GoalRuntime | None":
        target = Path(path)
        if not target.exists():
            return None
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            return cls.from_dict(data, event_store=event_store)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def _emit(self, event_type: str, payload: dict[str, Any], *, step: int) -> None:
        if self.event_store is not None:
            self.event_store.append(event_type, payload, step=step)

    def reactivate_feasible_goals(self, world_state, *, step=0):
        reactivated = self.ledger.on_world_change(world_state)
        for goal_id in reactivated:
            if self.tree.get(goal_id).status == "blocked":
                self.tree.set_status(goal_id, "open")
        return reactivated

    def __getattr__(self, name: str) -> Any:
        # Keep GoalDecompositionLoop callers source-compatible during migration.
        return getattr(self.loop, name)
