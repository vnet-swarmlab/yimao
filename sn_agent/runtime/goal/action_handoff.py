"""Current-goal handoffs between the Goal Agent and the Action Agent."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Iterable, Mapping
from uuid import uuid4

from sn_agent.runtime.goal.communications import CommunicationLedger


class ActionHandoffState(StrEnum):
    """Turn-sequencing state for the sole Action Agent."""

    IDLE = "idle"
    CURRENT_GOAL = "current_goal"
    AUTHORIZED = "current_goal"  # source compatibility alias
    EXECUTING = "executing"
    WAITING_FOR_GOAL = "waiting_for_goal"
    WAITING_FOR_USER = "waiting_for_user"
    COMPLETED = "completed"
    TERMINATED = "terminated"


class ActionAuthorityError(RuntimeError):
    """Compatibility error for an invalid or stale handoff."""


@dataclass(frozen=True, slots=True)
class GoalBranchItem:
    """One node on the sole Root → Current branch visible to Action."""

    goal_id: str
    description: str
    parent_id: str | None = None
    relation: str | None = None
    status: str = "open"

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "description": self.description,
            "parent_id": self.parent_id,
            "relation": self.relation,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GoalBranchItem":
        return cls(
            goal_id=str(value["goal_id"]),
            description=str(value["description"]),
            parent_id=str(value["parent_id"]) if value.get("parent_id") is not None else None,
            relation=str(value["relation"]) if value.get("relation") is not None else None,
            status=str(value.get("status") or "open"),
        )


@dataclass(frozen=True, slots=True)
class CurrentGoalTask:
    """Internal envelope for one Current Goal.

    The id only correlates an Action report with the Current Goal that produced
    it. It is not a capability grant. Root goal and the sole ancestor branch are
    read-only guidance; sibling and unrelated branches are deliberately absent.
    """

    task_id: str
    goal_id: str
    instruction: str
    root_goal: str = ""
    internal_task_policy: str = ""
    active_goal_branch: tuple[GoalBranchItem, ...] = ()
    goal_advisory: str = ""
    consultation_context: str = ""
    user_guidance: str = ""
    # 引导投递时的轨迹步号；0 表示尚未投递。用户的临时转向是**一次性**指令：
    # 它挂在持久化的授权上，而 Action 的消息列表每次交接都会重建，因此仅靠
    # 「消息列表里有没有」去重会在交接后失效——实测里模型把重放读成
    # 「the user's latest message... a new instruction」，回头重做了已完成的探索。
    user_guidance_delivered_step: int = 0
    goal_failure_notice: str = ""

    @property
    def authorization_id(self) -> str:
        """Old name retained for report-file compatibility."""
        return self.task_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "goal_id": self.goal_id,
            "instruction": self.instruction,
            "root_goal": self.root_goal,
            "internal_task_policy": self.internal_task_policy,
            "active_goal_branch": [item.to_dict() for item in self.active_goal_branch],
            "goal_advisory": self.goal_advisory,
            "consultation_context": self.consultation_context,
            "user_guidance": self.user_guidance,
            "user_guidance_delivered_step": self.user_guidance_delivered_step,
            "goal_failure_notice": self.goal_failure_notice,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CurrentGoalTask":
        return cls(
            task_id=str(value.get("task_id") or value["authorization_id"]),
            goal_id=str(value["goal_id"]),
            instruction=str(value["instruction"]),
            root_goal=str(value.get("root_goal") or ""),
            internal_task_policy=str(value.get("internal_task_policy") or ""),
            active_goal_branch=tuple(
                GoalBranchItem.from_dict(item)
                for item in value.get("active_goal_branch", ())
                if isinstance(item, Mapping)
            ),
            goal_advisory=str(value.get("goal_advisory") or ""),
            consultation_context=str(value.get("consultation_context") or ""),
            user_guidance=str(value.get("user_guidance") or ""),
            user_guidance_delivered_step=int(value.get("user_guidance_delivered_step") or 0),
            goal_failure_notice=str(value.get("goal_failure_notice") or ""),
        )


# Source compatibility for extensions that imported the old type name. The
# object is goal context, not a tool/capability authorization.
ActionTaskAuthorization = CurrentGoalTask


@dataclass(frozen=True, slots=True)
class ObservationReport:
    """Free-form Action Agent handoff with evidence references to raw trace data."""

    report_id: str
    authorization_id: str
    summary: str
    evidence_refs: tuple[str, ...]
    extras: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "authorization_id": self.authorization_id,
            "summary": self.summary,
            "evidence_refs": list(self.evidence_refs),
            "extras": dict(self.extras),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ObservationReport":
        return cls(
            report_id=str(value["report_id"]),
            authorization_id=str(value["authorization_id"]),
            summary=str(value["summary"]),
            evidence_refs=tuple(str(item) for item in value.get("evidence_refs", ()) if str(item)),
            extras=dict(value.get("extras") or {}),
        )


@dataclass(frozen=True, slots=True)
class AskUserContext:
    """Durable Goal-side pause context; Action must not consume the reply."""

    ask_id: str
    goal_id: str
    report_id: str
    explanation: str
    question: str
    user_reply: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ask_id": self.ask_id,
            "goal_id": self.goal_id,
            "report_id": self.report_id,
            "explanation": self.explanation,
            "question": self.question,
            "user_reply": self.user_reply,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AskUserContext":
        return cls(
            ask_id=str(value["ask_id"]),
            goal_id=str(value["goal_id"]),
            report_id=str(value["report_id"]),
            explanation=str(value.get("explanation") or ""),
            question=str(value.get("question") or ""),
            user_reply=(
                str(value["user_reply"]) if value.get("user_reply") is not None else None
            ),
        )


class HandoffCoordinator:
    """Sequence Current Goal → Action report → Goal reflection."""

    def __init__(self) -> None:
        self.state = ActionHandoffState.IDLE
        self.active_authorization: CurrentGoalTask | None = None
        self.latest_report: ObservationReport | None = None
        self.pending_ask: AskUserContext | None = None
        self.communications = CommunicationLedger()
        self.persist_communications = None

    def communication_changed(self):
        if self.persist_communications is not None:
            self.persist_communications()

    def begin_action_exchange(self, kind):
        if self.active_task is None:
            raise ActionAuthorityError("Action has no Current Goal")
        row = self.communications.action_request(self.active_task, kind)
        self.communication_changed()
        return row

    @property
    def active_task(self):
        return self.active_authorization

    @classmethod
    def load(cls, path):
        import json
        from pathlib import Path
        obj = cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        if obj.state not in {
            ActionHandoffState.IDLE,
            ActionHandoffState.COMPLETED,
            ActionHandoffState.TERMINATED,
        } and obj.active_task is None:
            raise ValueError("active handoff is missing task")
        if obj.state in {ActionHandoffState.WAITING_FOR_GOAL, ActionHandoffState.WAITING_FOR_USER}:
            if not obj.latest_report or obj.latest_report.authorization_id != obj.active_task.task_id:
                raise ValueError("handoff is missing matching report")
        if obj.state is ActionHandoffState.WAITING_FOR_USER and (
            not obj.pending_ask or obj.pending_ask.report_id != obj.latest_report.report_id
            or obj.pending_ask.goal_id != obj.active_task.goal_id
        ):
            raise ValueError("handoff is missing matching ask")
        return obj

    def authorize(
        self,
        goal_id: str,
        instruction: str,
        *,
        root_goal: str = "",
        internal_task_policy: str = "",
        active_goal_branch: Iterable[GoalBranchItem] = (),
        goal_advisory: str = "",
        consultation_context: str = "",
        user_guidance: str = "",
        allowed_tools: Iterable[str] = (),
        evidence_requirements: Iterable[str] = (),
        budget: Mapping[str, Any] | None = None,
    ) -> CurrentGoalTask:
        if self.state in {ActionHandoffState.COMPLETED, ActionHandoffState.TERMINATED}:
            raise ActionAuthorityError(f"Action Agent is {self.state}")
        if self.state is ActionHandoffState.WAITING_FOR_USER:
            raise ActionAuthorityError("Action Agent is waiting_for_user; Goal must review the reply first")
        goal_id = str(goal_id).strip()
        instruction = str(instruction).strip()
        if not goal_id:
            raise ValueError("goal_id is required")
        if not instruction:
            raise ValueError("instruction is required")
        branch = tuple(active_goal_branch)
        if branch:
            if branch[0].parent_id is not None:
                raise ValueError("active goal branch must start at the Root Goal")
            if branch[-1].goal_id != goal_id:
                raise ValueError("active goal branch must end at the Current Goal")
            if len({item.goal_id for item in branch}) != len(branch):
                raise ValueError("active goal branch contains a cycle or duplicate goal")
            for parent, child in zip(branch, branch[1:]):
                if child.parent_id != parent.goal_id:
                    raise ValueError("active goal branch must be one continuous ancestor path")
        self.active_authorization = CurrentGoalTask(
            task_id=f"task-{uuid4().hex}",
            goal_id=goal_id,
            instruction=instruction,
            root_goal=str(root_goal).strip(),
            internal_task_policy=str(internal_task_policy).strip(),
            active_goal_branch=branch,
            goal_advisory=str(goal_advisory).strip(),
            consultation_context=str(consultation_context).strip(),
            user_guidance=str(user_guidance).strip(),
        )
        self.communications.dispatched(
            self.latest_report.report_id if self.latest_report else None, self.active_authorization,
        )
        self.latest_report = None
        self.pending_ask = None
        self.state = ActionHandoffState.CURRENT_GOAL
        return self.active_authorization

    def begin_execution(self) -> None:
        if self.state not in {ActionHandoffState.CURRENT_GOAL, ActionHandoffState.EXECUTING}:
            raise ActionAuthorityError(f"Action Agent is {self.state}; a Current Goal is required")
        self.state = ActionHandoffState.EXECUTING

    def submit_report(
        self,
        authorization_id: str,
        summary: str,
        evidence_refs: Iterable[str],
        *,
        extras: Mapping[str, Any] | None = None,
    ) -> ObservationReport:
        authorization = self.active_authorization
        if authorization is None or authorization.authorization_id != authorization_id:
            raise ActionAuthorityError("Observation report does not match the Current Goal task")
        if self.state not in {ActionHandoffState.CURRENT_GOAL, ActionHandoffState.EXECUTING}:
            raise ActionAuthorityError(f"Action Agent is {self.state}; cannot submit a report")
        summary = str(summary).strip()
        if not summary:
            raise ValueError("summary is required")
        report_id = f"obs-{uuid4().hex}"
        report_extras = dict(extras or {})
        exchange = self.communications.attach_report(
            authorization, report_id, str(report_extras.get("report_kind") or "handoff"),
        )
        # Correlation is owned by the framework, never supplied by the model.
        report_extras["exchange_id"] = exchange["exchange_id"]
        self.latest_report = ObservationReport(
            report_id=report_id,
            authorization_id=authorization_id,
            summary=summary,
            evidence_refs=tuple(str(item) for item in evidence_refs if str(item)),
            extras=report_extras,
        )
        self.state = ActionHandoffState.WAITING_FOR_GOAL
        return self.latest_report

    def wait_for_user(
        self,
        *,
        goal_id: str,
        report_id: str,
        explanation: str,
        question: str,
    ) -> AskUserContext:
        if self.state not in {
            ActionHandoffState.WAITING_FOR_GOAL,
            ActionHandoffState.WAITING_FOR_USER,
        }:
            raise ActionAuthorityError(f"Goal Agent cannot ask the user while Action Agent is {self.state}")
        question = str(question).strip()
        if not question:
            raise ValueError("Ask-User question is required")
        self.pending_ask = AskUserContext(
            ask_id=f"ask-{uuid4().hex}",
            goal_id=str(goal_id),
            report_id=str(report_id),
            explanation=str(explanation).strip(),
            question=question,
        )
        self.state = ActionHandoffState.WAITING_FOR_USER
        row = self.communications.for_report(report_id)
        if row:
            row["status"] = "awaiting_user"
        return self.pending_ask

    def record_user_reply(self, reply: str) -> AskUserContext:
        if self.state is not ActionHandoffState.WAITING_FOR_USER or self.pending_ask is None:
            raise ActionAuthorityError("Goal Agent is not waiting_for_user")
        reply = str(reply).strip()
        if not reply:
            raise ValueError("user reply is required")
        current = self.pending_ask
        self.pending_ask = AskUserContext(
            ask_id=current.ask_id,
            goal_id=current.goal_id,
            report_id=current.report_id,
            explanation=current.explanation,
            question=current.question,
            user_reply=reply,
        )
        return self.pending_ask

    def resume_goal_review(self) -> None:
        if self.state is not ActionHandoffState.WAITING_FOR_USER or self.pending_ask is None:
            raise ActionAuthorityError("Goal Agent is not waiting_for_user")
        self.pending_ask = None
        self.state = ActionHandoffState.WAITING_FOR_GOAL
        if self.latest_report:
            row = self.communications.for_report(self.latest_report.report_id)
            if row:
                row["status"] = "awaiting_goal"

    def terminate(self) -> None:
        for row in self.communications.rows:
            if row["status"] in {"awaiting_action", "awaiting_goal", "awaiting_user", "review_failed", "decision_ready"}:
                row["status"] = "terminated"
        self.active_authorization = None
        self.pending_ask = None
        self.state = ActionHandoffState.TERMINATED

    def complete(self) -> None:
        """Finish the current Root Goal and return the handoff to idle.

        ``latest_report`` remains available as audit history, but there is no
        active Action authorization.  Root completion ends a task, not the
        surrounding interactive session.
        """
        if self.latest_report:
            self.communications.reviewed(self.latest_report.report_id, "completed_root")
        self.active_authorization = None
        self.pending_ask = None
        self.state = ActionHandoffState.IDLE

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "current_goal_task": (
                self.active_authorization.to_dict() if self.active_authorization else None
            ),
            "latest_report": self.latest_report.to_dict() if self.latest_report else None,
            "pending_ask": self.pending_ask.to_dict() if self.pending_ask else None,
            "communications": self.communications.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "HandoffCoordinator":
        coordinator = cls()
        raw_state = str(value.get("state") or ActionHandoffState.IDLE)
        if raw_state == "authorized":
            raw_state = ActionHandoffState.CURRENT_GOAL
        coordinator.state = ActionHandoffState(raw_state)
        raw_authorization = value.get("current_goal_task") or value.get("active_task_lease")
        if isinstance(raw_authorization, Mapping):
            coordinator.active_authorization = CurrentGoalTask.from_dict(raw_authorization)
        raw_report = value.get("latest_report")
        if isinstance(raw_report, Mapping):
            coordinator.latest_report = ObservationReport.from_dict(raw_report)
        raw_ask = value.get("pending_ask")
        if isinstance(raw_ask, Mapping):
            coordinator.pending_ask = AskUserContext.from_dict(raw_ask)
        coordinator.communications = CommunicationLedger(value.get("communications"))
        # Old runs can deterministically correlate their one pending report.
        # Do not invent associations for older prose or disconnected messages.
        if coordinator.latest_report and coordinator.active_task:
            report = coordinator.latest_report
            row = coordinator.communications.for_report(report.report_id)
            if row is None:
                row = coordinator.communications.attach_report(
                    coordinator.active_task, report.report_id, str(report.extras.get("report_kind") or "handoff"),
                )
                if coordinator.state == ActionHandoffState.WAITING_FOR_USER:
                    row["status"] = "awaiting_user"
                elif coordinator.state in {ActionHandoffState.CURRENT_GOAL, ActionHandoffState.EXECUTING}:
                    row["status"] = "framework_resumed"
            coordinator.latest_report = replace(report, extras={**report.extras, "exchange_id": row["exchange_id"]})
        return coordinator


def nonempty(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()
