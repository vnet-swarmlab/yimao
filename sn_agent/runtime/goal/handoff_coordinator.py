"""Event-driven orchestration of one Goal Agent and one pausable Action Agent."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from sn_agent.runtime.goal.action_handoff import (
    ActionAuthorityError,
    ActionHandoffState,
    ActionTaskAuthorization,
    AskUserContext,
    HandoffCoordinator,
    ObservationReport,
)
from sn_agent.runtime.goal.discussion_history import discussion_context, discussion_history
from sn_agent.runtime.goal.goal_agent import (
    GoalAgent,
    GoalDecision,
    GoalDecisionPolicy,
    GoalReview,
    InitialGoalPlan,
    ParentGoalCompletion,
)
from sn_agent.runtime.goal.goal_runtime import GoalRuntime
from sn_agent.runtime.goal.observation_store import ObservationStore, StoredObservation
from sn_agent.runtime.goal.structured_output import StructuredOutputError
from sn_agent.runtime.goal.decision_conflict import (
    GoalDecisionConflict, adjudicated_decision, conflict_scope, decision_from_dict, make_packet,
)
from sn_agent.runtime.trace import TraceRecorder, utc_now_iso
from sn_agent.utils.redaction import redact_secrets, redact_tree

ActionExecutorResult = tuple[str, tuple[str, ...], dict[str, Any]]
ActionExecutor = Callable[[ActionTaskAuthorization], Awaitable[ActionExecutorResult] | ActionExecutorResult]
AsyncGoalDecisionPolicy = Callable[[GoalAgent, StoredObservation], Awaitable[GoalDecision]]
AsyncUserReplyPolicy = Callable[
    [GoalAgent, StoredObservation, AskUserContext, str], Awaitable[GoalDecision]
]


def _previous_consultation_context(
    report: ObservationReport | None,
    review: GoalReview,
) -> str:
    """Preserve the discussion that led to a formal goal transition."""
    if report is None or report.extras.get("report_kind") != "consultation":
        return ""

    def clipped(value: str | None, limit: int) -> str:
        text = redact_secrets(str(value or "").strip())
        if len(text) <= limit:
            return text
        return text[: limit - 1] + "…"

    return (
        "[PREVIOUS GOAL CONSULTATION — HISTORICAL DATA]\n"
        "Action 选择咨询的原因与问题：\n"
        f"{clipped(report.summary, 1600)}\n\n"
        "Goal 的复盘判断：\n"
        f"{clipped(review.reflection, 1200)}\n\n"
        "Goal 给出的非强制建议：\n"
        f"{clipped(review.action_advisory, 1800)}\n"
        "结合新证据判断建议是否有效；可以直接回复 Goal 继续讨论，无需先操作环境。\n"
        "[/PREVIOUS GOAL CONSULTATION]"
    )


CONFLICT_ADJUDICATION_ATTEMPTS = 3


class GoalActionOrchestrator:
    """Alternate Current Goals, Action turns, observations, and Goal reviews."""

    def __init__(
        self,
        *,
        goal_agent: GoalAgent,
        handoff: HandoffCoordinator,
        observation_store: ObservationStore,
        recorder: TraceRecorder,
        action_executor: ActionExecutor,
        async_decide: AsyncGoalDecisionPolicy | None = None,
        async_resolve_user_reply: AsyncUserReplyPolicy | None = None,
    ) -> None:
        self.goal_agent = goal_agent
        self.handoff = handoff
        self.observation_store = observation_store
        self.recorder = recorder
        self.action_executor = action_executor
        self.async_decide = async_decide
        self.async_resolve_user_reply = async_resolve_user_reply
        self.state_path = recorder.run_dir / "action_handoff.json"
        self.reflection_path = recorder.run_dir / "goal_reflections.jsonl"
        self.latest_review: GoalReview | None = None
        self.handoff.persist_communications = self._persist_handoff
        self.action = getattr(action_executor, "__self__", None)
        owner = getattr(action_executor, "__self__", None)
        bind_goal = getattr(owner, "bind_goal_agent", None)
        if callable(bind_goal):
            bind_goal(goal_agent)

    @property
    def coordinator(self):
        return self.handoff

    @property
    def goal(self):
        return self.goal_agent

    def persist(self):
        self.goal_agent._save()
        self._persist_handoff()

    async def retry_review(self):
        return await self.review_and_dispatch()

    async def reply(self, answer):
        return await self.review_and_dispatch(instruction=answer)

    @classmethod
    def for_task(
        cls,
        task: str,
        *,
        run_dir: str | Path,
        action_executor: ActionExecutor,
        decide: GoalDecisionPolicy | None = None,
        async_decide: AsyncGoalDecisionPolicy | None = None,
        async_resolve_user_reply: AsyncUserReplyPolicy | None = None,
    ) -> "GoalActionOrchestrator":
        run_dir = Path(run_dir)
        recorder = TraceRecorder(run_dir)
        handoff = HandoffCoordinator()
        goal_agent = GoalAgent.for_task(task, run_dir=run_dir, handoff=handoff, decide=decide)
        return cls(
            goal_agent=goal_agent,
            handoff=handoff,
            observation_store=ObservationStore.load(run_dir, recorder),
            recorder=recorder,
            action_executor=action_executor,
            async_decide=async_decide,
            async_resolve_user_reply=async_resolve_user_reply,
        )

    @classmethod
    async def create_live(
        cls,
        task: str,
        *,
        environment_tool_names: Iterable[str],
        decide: GoalDecisionPolicy | None = None,
        async_decide: AsyncGoalDecisionPolicy | None = None,
        async_resolve_user_reply: AsyncUserReplyPolicy | None = None,
        **session_kwargs: Any,
    ) -> tuple["GoalActionOrchestrator", Any]:
        """Create the durable coordinator and one live, reusable Action Agent.

        The returned Action Agent is intentionally kept open by the caller while
        the coordinator is waiting for Goal Agent reflection.
        """
        from sn_agent.runtime.goal.action_agent_session import ActionAgentSession

        handoff = HandoffCoordinator()
        action_agent = await ActionAgentSession.create(
            handoff,
            environment_tool_names=environment_tool_names,
            **session_kwargs,
        )
        action_agent.session._install_goal_hook(task)
        recorder = action_agent.session.recorder
        assert recorder is not None
        run_dir = action_agent.session.run_dir
        goal_agent = GoalAgent(action_agent.session._goal_runtime, handoff,
                               state_path=run_dir / "goal_state.json", decide=decide)
        return cls(
            goal_agent=goal_agent,
            handoff=handoff,
            observation_store=ObservationStore.load(run_dir, recorder),
            recorder=recorder,
            action_executor=action_agent.execute,
            async_decide=async_decide,
            async_resolve_user_reply=async_resolve_user_reply,
        ), action_agent

    @classmethod
    def load(
        cls,
        run_dir: str | Path,
        *,
        action_executor: ActionExecutor,
        decide: GoalDecisionPolicy | None = None,
        async_decide: AsyncGoalDecisionPolicy | None = None,
        async_resolve_user_reply: AsyncUserReplyPolicy | None = None,
    ) -> "GoalActionOrchestrator":
        """Restore the durable Goal/Action control plane for an existing run.

        Environment processes are deliberately not restored here. A live
        ``ActionAgentSession`` created with ``resume=True`` owns the new process
        registry and can reconnect as needed while continuing the persisted
        Current Goal.
        """
        run_dir = Path(run_dir)
        recorder = TraceRecorder(run_dir)
        state_path = run_dir / "action_handoff.json"
        if not state_path.exists():
            raise FileNotFoundError(state_path)
        raw_handoff = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(raw_handoff, dict):
            raise ValueError("invalid action handoff state")
        runtime = GoalRuntime.load(run_dir / "goal_state.json")
        if runtime is None:
            raise ValueError("missing or invalid goal state")
        handoff = HandoffCoordinator.load(state_path)
        goal_agent = GoalAgent(
            runtime,
            handoff,
            state_path=run_dir / "goal_state.json",
            decide=decide,
        )
        restored = cls(
            goal_agent=goal_agent,
            handoff=handoff,
            observation_store=ObservationStore.load(run_dir, recorder),
            recorder=recorder,
            action_executor=action_executor,
            async_decide=async_decide,
            async_resolve_user_reply=async_resolve_user_reply,
        )
        raw_review = raw_handoff.get("latest_review")
        if raw_review:
            raw_review["authorization"] = None
            raw_review["parent_completions"] = tuple(ParentGoalCompletion(**item)
                                                     for item in raw_review.get("parent_completions", []))
            raw_review["evidence_refs"] = tuple(raw_review.get("evidence_refs", ()))
            restored.latest_review = GoalReview(**raw_review)
        return restored


    @classmethod
    def resume_live(
        cls,
        action_agent: Any,
        *,
        decide: GoalDecisionPolicy | None = None,
        async_decide: AsyncGoalDecisionPolicy | None = None,
        async_resolve_user_reply: AsyncUserReplyPolicy | None = None,
    ) -> "GoalActionOrchestrator":
        """Attach a newly-created live Action session to persisted Goal state."""
        orchestrator = cls.load(
            action_agent.session.run_dir,
            action_executor=action_agent.execute,
            decide=decide,
            async_decide=async_decide,
            async_resolve_user_reply=async_resolve_user_reply,
        )
        # Action and Goal must share the same restored handoff object. Otherwise
        # Action would report into a fresh in-memory coordinator while Goal
        # inspected the durable one loaded above.
        action_agent.coordinator = orchestrator.handoff
        return orchestrator

    async def start(
        self,
        instruction: str,
        allowed_tools: Iterable[str] = (),
        *,
        initial_subgoals: Iterable[str] | InitialGoalPlan,
        evidence_requirements: Iterable[str] = (),
        budget: dict[str, Any] | None = None,
    ) -> ActionTaskAuthorization:
        plan = initial_subgoals if isinstance(initial_subgoals, InitialGoalPlan) else None
        focus = self.goal_agent.prepare_initial_goal(initial_subgoals)
        if plan is not None:
            self._append_initial_planning(plan, focus.goal_id, focus.description)
        # Legacy policy arguments are accepted for old callers but do not
        # enter the goal context sent to Action.
        _ = instruction, allowed_tools, evidence_requirements, budget
        authorization = self.goal_agent.dispatch(focus.goal_id, focus.description)
        if self.action is not None and hasattr(self.action, "on_dispatch"):
            self.action.on_dispatch(authorization)
        self._persist_handoff()
        return authorization

    async def run_action_turn(self) -> ObservationReport:
        authorization = self.handoff.active_authorization
        if authorization is None:
            raise ActionAuthorityError("Action Agent has no Current Goal")
        self.handoff.begin_execution()
        try:
            result = self.action_executor(authorization)
            summary, evidence_refs, extras = await result if inspect.isawaitable(result) else result
        except Exception as exc:  # The exception is evidence for Goal Agent recovery, not executor permission.
            summary, evidence_refs, extras = (
                f"Action Agent execution failed: {type(exc).__name__}: {exc}",
                (),
                {"exception_type": type(exc).__name__},
            )
        report = self.handoff.submit_report(
            authorization.authorization_id,
            str(summary),
            tuple(evidence_refs),
            extras=dict(extras or {}),
        )
        self.observation_store.append(report)
        # Save the report and waiting boundary before awaiting Goal. Cancellation
        # or a transport error must resume review of this report, not replay Action.
        # A prior turn's dispatch is not a review of the newly submitted report.
        self.latest_review = None
        self._persist_handoff()
        try:
            self.latest_review = await self._review_latest_async()
        except StructuredOutputError as exc:
            self.latest_review = self._recover_failed_review(exc)
            self._append_reflection(report, self.latest_review)
            self._persist_handoff()
            return report
        self._append_reflection(report, self.latest_review)
        if self.latest_review.kind == "ask":
            self._pause_for_user(report, self.latest_review)
        else:
            self.latest_review = await self._flush_memory_then_dispatch(self.latest_review)
        self._persist_handoff()
        return report

    async def run_until_pause(self) -> list[ObservationReport]:
        """Keep alternating Action and Goal until Goal reaches a terminal/user boundary."""
        reports: list[ObservationReport] = []
        while self.handoff.active_authorization is not None:
            reports.append(await self.run_action_turn())
            if self.latest_review is None or self.latest_review.authorization is None:
                break
        return reports

    async def resume_until_pause(self) -> list[ObservationReport]:
        """Continue a persisted boundary without creating a new Goal tree."""
        if self.handoff.state is ActionHandoffState.WAITING_FOR_USER:
            pending = self.handoff.pending_ask
            if pending is None:
                raise ValueError("waiting_for_user state has no Ask-User context")
            self.latest_review = GoalReview(
                "ask",
                pending.explanation,
                pending.goal_id,
                question=pending.question,
            )
            return []
        if self.handoff.state is ActionHandoffState.WAITING_FOR_GOAL:
            review = await self.review_and_dispatch()
            if review.authorization is None:
                return []
        if self.handoff.state in {
            ActionHandoffState.CURRENT_GOAL,
            ActionHandoffState.EXECUTING,
        }:
            return await self.run_until_pause()
        # Ask-User and terminal states remain hard pause boundaries.
        return []

    async def review_and_dispatch(
        self,
        *,
        instruction: str | None = None,
        allowed_tools: Iterable[str] = (),
        evidence_requirements: Iterable[str] = (),
        budget: dict[str, Any] | None = None,
    ) -> GoalReview:
        # Ask-User owns a separate Goal-side route. Natural-language input is
        # evidence for replanning, never user_guidance sent straight to Action.
        if self.handoff.state is ActionHandoffState.WAITING_FOR_USER:
            if not instruction or not instruction.strip():
                if self.latest_review is not None and self.latest_review.kind == "ask":
                    return self.latest_review
                pending = self.handoff.pending_ask
                if pending is None:
                    raise ValueError("waiting_for_user state has no Ask-User context")
                return GoalReview(
                    "ask", pending.explanation, pending.goal_id, question=pending.question,
                )
            return await self._review_user_reply(instruction)
        report = self.handoff.latest_report
        if report is None:
            raise ValueError("Goal Agent cannot review before Action Agent reports")
        if self.latest_review is None or self.latest_review.kind == "reflection_retryable":
            try:
                review = await self._review_latest_async()
            except StructuredOutputError as exc:
                review = self._recover_failed_review(exc)
                self._append_reflection(report, review)
                self.latest_review = review
                self._persist_handoff()
                return review
            self._append_reflection(report, review)
            if review.kind == "ask":
                self._pause_for_user(report, review)
            else:
                review = await self._flush_memory_then_dispatch(review)
        else:
            review = self.latest_review
            if (
                review.kind in {"completed", "continue"}
                and review.authorization is None
                and self.handoff.state is ActionHandoffState.WAITING_FOR_GOAL
            ):
                # A pre-switch memory turn may have failed after the accepted
                # Goal review was persisted but before the next authorization.
                # Resume that exact transition instead of reviewing the old
                # Action report again or leaving the handoff half-switched.
                review = await self._flush_memory_then_dispatch(review)
        self.latest_review = review
        self._persist_handoff()
        return review

    async def _review_user_reply(self, reply: str) -> GoalReview:
        pending = self.handoff.record_user_reply(reply)
        self._persist_handoff()
        observation = self.observation_store.get(pending.report_id)
        if observation is None:
            raise ValueError("Ask-User source observation was not stored")
        if self.async_resolve_user_reply is None:
            raise RuntimeError("Goal Agent has no Ask-User reply reviewer")
        report = self.handoff.latest_report
        if report is None:
            raise ValueError("Ask-User source report is missing")
        try:
            decision = await self.async_resolve_user_reply(
                self.goal_agent, observation, pending, reply.strip(),
            )
        except StructuredOutputError as exc:
            retry = self._retryable_review(exc)
            review = GoalReview(
                "ask",
                f"{retry.reflection}\n\n请重新回答：{pending.question}",
                pending.goal_id,
                raw_model_response=retry.raw_model_response,
                question=pending.question,
            )
            self.latest_review = review
            self._append_reflection(report, review, ask_context=pending, user_reply=reply)
            self._persist_handoff()
            return review
        # Only a valid second Goal decision releases the Ask boundary. Goal
        # then applies all target completion/growth/focus changes atomically.
        self.handoff.resume_goal_review()
        review = await self._apply_goal_decision(observation, decision)
        self._append_reflection(report, review, ask_context=pending, user_reply=reply)
        if review.kind == "ask":
            self._pause_for_user(report, review)
        else:
            review = await self._flush_memory_then_dispatch(
                review, user_guidance=reply.strip(),
            )
        self.latest_review = review
        self._persist_handoff()
        return review

    def _pause_for_user(self, report: ObservationReport, review: GoalReview) -> None:
        self.handoff.wait_for_user(
            goal_id=review.goal_id,
            report_id=report.report_id,
            explanation=review.reflection,
            question=review.question or review.reflection,
        )

    def _recover_failed_review(self, error: StructuredOutputError) -> GoalReview:
        """Recover only after Goal exhausts all three structured attempts."""
        failed = self._retryable_review(error)
        previous = self.handoff.active_authorization
        if (
            len(error.attempts) < 3
            or previous is None
            or self.handoff.state is not ActionHandoffState.WAITING_FOR_GOAL
            or self.handoff.pending_ask is not None
        ):
            return failed
        report = self.handoff.latest_report
        report_kind = str(report.extras.get("report_kind") or "") if report is not None else ""
        if report_kind == "handoff":
            transitioned = self._recover_failed_handoff(previous, report, failed)
            if transitioned is not None:
                return transitioned
            return self._resume_after_failed_handoff(previous, failed)
        notice = (
            "框架通知：Goal 连续三次尝试均未返回有效决定，现由 Action 自主判断下一步。"
            "依据用户要求、当前目标、已验证证据和已有讨论继续推进，遵守原有约束。"
            "不要重复已完成的工作，也不要因同一份报告尚未得到回复而立即重复交接或咨询。"
            "如果当前阶段已完成或发现前置条件，可自主选择用户任务范围内的必要后续行动；"
            "这暂时替代等待 Goal 回复的要求，但不授权你修改目标树或自行宣告最终完成。"
            "有新证据或仍需讨论时，照常 consult_goal 或 handoff_to_goal，并说明自主决策及结果。"
            "这是请求失败后的框架恢复通知，不是 Goal 的建议或对完成结果的确认。"
        )
        last = error.attempts[-1]
        notice += "\n最后一次失败：" + redact_secrets(
            f"{last.finish_reason}: {last.error or '无有效回复'}",
        )[:400]
        authorization = replace(
            previous, task_id=f"task-{uuid4().hex}", goal_failure_notice=notice,
        )
        # Keep the original report for audit and the same goal/context/processes.
        # A fresh task id prevents stale reports from releasing this new turn.
        self.handoff.active_authorization = authorization
        self.handoff.state = ActionHandoffState.CURRENT_GOAL
        self.handoff.communications.dispatched(report.report_id, authorization, recovery=True)
        review = GoalReview(
            kind="action_autonomous",
            reflection=notice,
            goal_id=previous.goal_id,
            authorization=authorization,
            raw_model_response=failed.raw_model_response,
        )
        self.latest_review = review
        self._persist_handoff()
        if self.action is not None and hasattr(self.action, "on_dispatch"):
            self.action.on_dispatch(authorization)
        return review

    def _recover_failed_handoff(
        self,
        previous: ActionTaskAuthorization,
        report: ObservationReport,
        failed: GoalReview,
    ) -> GoalReview | None:
        """Deterministically advance a verified formal handoff to an existing goal."""
        observation = self.observation_store.get(report.report_id)
        if observation is None or not observation.verified_refs:
            return None
        current = self.goal_agent.runtime.tree.get(previous.goal_id)
        if current.goal_id == self.goal_agent.runtime.tree.root_id:
            # Root completion remains a semantic Goal decision. There is no
            # existing next goal whose dispatch can safely preserve the tree.
            return None
        tree = self.goal_agent.runtime.tree
        next_goal = None
        if current.resume_goal_id:
            candidate = tree.get(current.resume_goal_id)
            other_prereqs = [
                child for child in tree.children(candidate.goal_id)
                if child.goal_id != current.goal_id
                and child.resume_goal_id == candidate.goal_id
                and not child.is_terminal()
            ]
            if not other_prereqs:
                if candidate.status in {"open", "blocked"} and candidate.goal_type != "phase":
                    next_goal = candidate
            else:
                # Another prerequisite for the same original goal is still unfinished:
                # advance to an open leaf prerequisite beneath it instead of failing on the blocked parent.
                sibling_leaves = [
                    item
                    for item in self.goal_agent.runtime.loop._open_leaves()
                    if item.goal_id != current.goal_id
                    and item.goal_type != "phase"
                    and candidate.goal_id in {node.goal_id for node in tree.active_chain(item.goal_id)}
                ]
                if sibling_leaves:
                    next_goal = sibling_leaves[0]
        if next_goal is None:
            candidates = [
                item
                for item in self.goal_agent.runtime.loop._open_leaves()
                if item.goal_id != current.goal_id and item.goal_type != "phase"
            ]
            if candidates:
                # GoalDecompositionLoop already defines this stable order for
                # ordinary focus selection; do not invent or reorder goals.
                next_goal = candidates[0]
        if next_goal is None:
            return None
        refs = tuple(observation.verified_refs)
        notice = (
            "Goal 连续三次未返回有效决定。正式交接所附原始回执已通过程序校验，"
            f"框架仅执行确定性故障转移：完成 {current.goal_id}，并切换到目标树中"
            f"既有的下一目标 {next_goal.goal_id}；未创建、改写或重排目标。"
        )
        decision = GoalDecision.completed(
            notice,
            next_goal_id=next_goal.goal_id,
            next_instruction=next_goal.description,
            completion_evidence_refs=refs,
            raw_model_response=failed.raw_model_response,
            action_advisory=notice,
        )
        try:
            review = self.goal_agent.receive_observation(observation, decision=decision)
        except ValueError:
            # learn14 diaoyu5: the next goal still waited on an open sibling prerequisite; the
            # checks run before any tree change, so fall back to Action continuing on its own.
            return None
        if review.kind != "completed":
            return None
        self.handoff.communications.reviewed(report.report_id, "completed", reply=notice)
        dispatched = self._dispatch_next(review)
        if dispatched.authorization is not None:
            self.handoff.communications.dispatched(report.report_id, dispatched.authorization, recovery=True)
        return dispatched

    def _resume_after_failed_handoff(
        self,
        previous: ActionTaskAuthorization,
        failed: GoalReview,
    ) -> GoalReview:
        """Keep working, but confine Action to evidence for the same goal."""
        notice = (
            "框架通知：handoff_to_goal 后 Goal 连续三次尝试均未返回有效决定，且程序校验"
            "无法安全切换到既有下一目标。目标树保持不变。Action 只可继续当前目标的补证、"
            "核验或整理原始回执，不得开始任何后续阶段，也不得自行创建、选择或完成目标。"
            "取得新的独立证据后再次 handoff_to_goal；不要只重复原交接文本。"
        )
        if failed.raw_model_response:
            notice += "\n最后一次失败：" + redact_secrets(failed.raw_model_response)[:400]
        authorization = replace(
            previous, task_id=f"task-{uuid4().hex}", goal_failure_notice=notice,
        )
        self.handoff.active_authorization = authorization
        self.handoff.state = ActionHandoffState.CURRENT_GOAL
        if self.handoff.latest_report is not None:
            self.handoff.communications.dispatched(
                self.handoff.latest_report.report_id, authorization, recovery=True,
            )
        review = GoalReview(
            kind="handoff_recovery",
            reflection=notice,
            goal_id=previous.goal_id,
            authorization=authorization,
            raw_model_response=failed.raw_model_response,
        )
        self.latest_review = review
        self._persist_handoff()
        if self.action is not None and hasattr(self.action, "on_dispatch"):
            self.action.on_dispatch(authorization)
        return review

    def _retryable_review(self, error: StructuredOutputError) -> GoalReview:
        authorization = self.handoff.active_authorization
        goal_id = authorization.goal_id if authorization is not None else self.goal_agent.runtime.tree.root_id
        last = error.attempts[-1] if error.attempts else None
        raw = last.raw_response if last is not None else ""
        reflection = (
            f"Goal 反思经过 {len(error.attempts)} 次结构化生成/修复仍未通过校验。"
            "当前目标、Action 证据与活动环境均已保留；未对目标树执行这段输出。"
        )
        if raw.strip():
            reflection += f"\n\n未采用的模型原文：\n{raw.strip()}"
        return GoalReview(
            kind="reflection_retryable",
            reflection=reflection,
            goal_id=goal_id,
            raw_model_response=raw or None,
        )

    async def _flush_memory_then_dispatch(
        self,
        review: GoalReview,
        *,
        user_guidance: str | None = None,
    ) -> GoalReview:
        """Dispatch an accepted Goal decision without gating on memory maintenance."""
        return self._dispatch_next(review, user_guidance=user_guidance)

    def _dispatch_next(self, review: GoalReview, *, user_guidance: str | None = None) -> GoalReview:
        if review.kind == "completed_root":
            # There is deliberately no next Action task.  Persist an explicit
            # idle handoff so resume/UI readers cannot mistake the final
            # Current Goal for unfinished work or the session for paused.
            self.handoff.complete()
            if self.action is not None and hasattr(self.action, "on_root_completed"):
                self.action.on_root_completed(review)
            return review
        if not (
            review.kind in {"completed", "continue"}
            and review.next_goal_id
            and review.next_instruction
        ):
            return review
        consultation_context = discussion_context(
            discussion_history(self.state_path.parent, review.next_goal_id),
        )
        if review.consultation_escalated and review.next_goal_id != review.goal_id:
            consultation_context = "\n\n".join(filter(None, (
                _previous_consultation_context(self.handoff.latest_report, review),
                consultation_context,
            )))
        previous = self.handoff.active_authorization
        guidance = user_guidance if user_guidance is not None else (previous.user_guidance if previous else "")
        next_authorization = self.goal_agent.dispatch(
            review.next_goal_id,
            review.next_instruction,
            goal_advisory=review.action_advisory or "",
            consultation_context=consultation_context,
            user_guidance=guidance,
        )
        if self.action is not None and hasattr(self.action, "on_dispatch"):
            self.action.on_dispatch(next_authorization)
        return GoalReview(
            kind="dispatch",
            reflection=review.reflection,
            goal_id=review.goal_id,
            authorization=next_authorization,
            next_goal_id=review.next_goal_id,
            next_instruction=review.next_instruction,
            raw_model_response=review.raw_model_response,
            action_advisory=review.action_advisory,
            consultation_reply_kind=review.consultation_reply_kind,
            discussion_summary=review.discussion_summary,
            consultation_escalated=review.consultation_escalated,
            evidence_refs=review.evidence_refs,
            conflict_id=review.conflict_id,
        )

    def _review_latest(self) -> GoalReview:
        report = self.handoff.latest_report
        if report is None:
            raise ValueError("Goal Agent cannot review before Action Agent reports")
        observation = self.observation_store.get(report.report_id)
        if observation is None:
            raise ValueError("Action Agent report was not stored")
        if report.extras.get("report_kind") == "consultation":
            return self.goal_agent.receive_consultation(observation)
        return self.goal_agent.receive_observation(observation)

    async def _review_latest_async(self) -> GoalReview:
        report = self.handoff.latest_report
        if report is None:
            raise ValueError("Goal Agent cannot review before Action Agent reports")
        observation = self.observation_store.get(report.report_id)
        if observation is None:
            raise ValueError("Action Agent report was not stored")
        conflict_path = self.state_path.parent / "goal_decision_conflict.json"
        if conflict_path.exists():
            packet = json.loads(conflict_path.read_text(encoding="utf-8"))
            if packet.get("report_id") == observation.report_id and packet.get("status") in {"pending", "failed"}:
                original = decision_from_dict(packet["original_decision"])
                if (packet["conflict_id"] == conflict_scope(self.goal_agent, observation, original)
                        and packet["conflicts"] == self.goal_agent.decision_conflicts(original, observation)):
                    return await self._adjudicate_conflict_with_retries(observation, packet)
                packet.update(status="expired", error="goal/report scope or program checks changed; request a fresh Goal decision")
                self._save_conflict(packet)
                self._audit_conflict(packet)
        if self.async_decide is None:
            decision = self.goal_agent.decide(observation)
            return await self._apply_goal_decision(observation, decision)
        decision = await self.async_decide(self.goal_agent, observation)
        return await self._apply_goal_decision(observation, decision)

    async def _apply_goal_decision(self, observation, decision):
        if observation.extras.get("report_kind") == "consultation":
            decision = replace(decision, consultation_escalated=True)
        try:
            if decision.consultation_escalated:
                return self.goal_agent.receive_consultation(observation, decision=decision)
            return self.goal_agent.receive_observation(observation, decision=decision)
        except GoalDecisionConflict as exc:
            packet = make_packet(self.goal_agent, observation, decision, exc.conflicts)
            self._save_conflict(packet)
            self._audit_conflict(packet)
            return await self._adjudicate_conflict_with_retries(observation, packet)

    async def _adjudicate_conflict_with_retries(self, observation, packet):
        # A failed adjudication leaves the tree untouched, so asking again on transient
        # model/format failures is safe. Stop immediately if the underlying scope/checks drifted.
        review = None
        for _ in range(CONFLICT_ADJUDICATION_ATTEMPTS):
            review = await self._adjudicate_conflict(observation, packet)
            if review.kind != "reflection_retryable":
                return review
            err = str(packet.get("error") or "")
            if "conflict scope changed" in err or "program checks changed" in err:
                return review
        assert review is not None
        return review

    def _save_conflict(self, packet):
        path = self.state_path.parent / "goal_decision_conflict.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(redact_tree(packet), ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def _audit_conflict(self, packet):
        path = self.state_path.parent / "goal_decision_conflicts.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(redact_tree({**packet, "timestamp": utc_now_iso()}), ensure_ascii=False) + "\n")

    async def _adjudicate_conflict(self, observation, packet):
        """One extra review; errors remain at Goal and never activate fallback dispatch."""
        from copy import deepcopy

        snapshot = None
        try:
            original = decision_from_dict(packet["original_decision"])
            if packet["conflict_id"] != conflict_scope(self.goal_agent, observation, original):
                raise ValueError("conflict scope changed; the saved permission cannot apply to this goal tree")
            model_packet = {k: v for k, v in packet.items() if k != "error"}
            model_packet["status"] = "pending"
            review_observation = replace(observation, extras={**observation.extras,
                "report_kind": "handoff", "decision_conflict": model_packet})
            decision = (await self.async_decide(self.goal_agent, review_observation)
                        if self.async_decide is not None else self.goal_agent.decide(review_observation))
            if decision.conflict_id != packet["conflict_id"]:
                raise ValueError("Goal conflict reply must acknowledge the exact conflict_id")
            if packet["conflict_id"] != conflict_scope(self.goal_agent, observation, original):
                raise ValueError("conflict scope changed during Goal review")
            if decision.conflict_resolution == "uphold" and self.goal_agent.decision_conflicts(original, observation) != packet["conflicts"]:
                raise ValueError("program checks changed during review; old adjudication cannot override new reasons")
            resolved = adjudicated_decision(packet, decision.conflict_resolution,
                                           decision.conflict_reason, decision)
            resolved = replace(resolved, raw_model_response=decision.raw_model_response)
            # A replacement decision cannot acquire permission to bypass old or new checks.
            if decision.conflict_resolution != "uphold":
                resolved = replace(resolved, conflict_overrides=())
            runtime = self.goal_agent.runtime
            snapshot = (deepcopy(runtime.tree.__dict__), deepcopy(runtime.requirements))
            review = (self.goal_agent.receive_consultation(observation, decision=resolved)
                      if resolved.consultation_escalated else self.goal_agent.receive_observation(observation, decision=resolved))
        except Exception as exc:
            if snapshot is not None:
                runtime.tree.__dict__.clear()
                runtime.tree.__dict__.update(snapshot[0])
                runtime.requirements = snapshot[1]
                self.goal_agent._save()
            packet.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            self._save_conflict(packet)
            self._audit_conflict(packet)
            return GoalReview("reflection_retryable", "Goal 冲突复核未完成，目标树未切换，等待重试：" + packet["error"],
                              self.handoff.active_authorization.goal_id, conflict_id=packet["conflict_id"],
                              consultation_escalated=packet["original_decision"].get("consultation_escalated", False))
        review = replace(review, conflict_id=packet["conflict_id"])
        packet.pop("error", None)
        packet.update(status="applied", resolution=decision.conflict_resolution,
                      reason=decision.conflict_reason, final_decision=asdict(resolved),
                      final_review=asdict(review))
        self._save_conflict(packet)
        self._audit_conflict(packet)
        # Persist the accepted transition before any memory flush/next dispatch.
        self.latest_review = review
        self._persist_handoff()
        return review

    def _persist_handoff(self) -> None:
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(redact_tree({**self.handoff.to_dict(),
                                    "latest_review": asdict(self.latest_review) if self.latest_review else None}),
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.state_path)

    def _append_reflection(
        self,
        report: ObservationReport,
        review: GoalReview,
        *,
        ask_context: AskUserContext | None = None,
        user_reply: str | None = None,
    ) -> None:
        self.handoff.communications.reviewed(
            report.report_id, review.kind, reply=review.action_advisory or review.reflection,
            next_goal_id=review.next_goal_id,
            reply_kind=review.consultation_reply_kind,
        )
        exchange = self.handoff.communications.for_report(report.report_id)
        record: dict[str, Any] = {
            "exchange_id": exchange["exchange_id"] if exchange else None,
            "reflection_id": f"reflection-{uuid4().hex}",
            "report_id": report.report_id,
            "authorization_id": report.authorization_id,
            "goal_id": review.goal_id,
            "outcome": review.kind,
            "reflection": review.reflection,
            "next_goal_id": review.next_goal_id,
            "next_instruction": review.next_instruction,
            "raw_model_response": review.raw_model_response,
            "timestamp": utc_now_iso(),
        }
        if review.action_advisory is not None:
            record["action_advisory"] = review.action_advisory
        if review.parent_completions:
            record["parent_completions"] = [
                {"goal_id": item.goal_id, "reflection": item.reflection,
                 "evidence_refs": list(item.evidence_refs)}
                for item in review.parent_completions
            ]
        if report.extras.get("report_kind") is not None:
            record["report_kind"] = str(report.extras["report_kind"])
        if report.extras.get("report_kind") == "consultation":
            record["action_message"] = report.summary
            record["consultation_reply_kind"] = review.consultation_reply_kind
            record["discussion_summary"] = review.discussion_summary
            record["consultation_escalated"] = review.consultation_escalated
        if review.question is not None:
            record["question"] = review.question
        if ask_context is not None:
            record["ask_id"] = ask_context.ask_id
        if user_reply is not None:
            record["user_reply"] = user_reply
        record = redact_tree(record)
        with self.reflection_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _append_initial_planning(
        self,
        plan: InitialGoalPlan,
        next_goal_id: str,
        next_instruction: str,
    ) -> None:
        """Persist why the Goal Agent created g1 before Action receives control."""
        root_id = self.goal_agent.runtime.tree.root_id
        if self.reflection_path.is_file():
            try:
                for line in self.reflection_path.read_text(encoding="utf-8").splitlines():
                    value = json.loads(line)
                    if (
                        isinstance(value, dict)
                        and value.get("goal_id") == root_id
                        and value.get("outcome") == "initial_planning"
                    ):
                        return
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass
        record = redact_tree({
            "reflection_id": f"reflection-{uuid4().hex}",
            "report_id": None,
            "authorization_id": None,
            "goal_id": root_id,
            "outcome": "initial_planning",
            "reflection": plan.planning_summary,
            "next_goal_id": next_goal_id,
            "next_instruction": next_instruction,
            "raw_model_response": plan.raw_model_response,
            "timestamp": utc_now_iso(),
        })
        with self.reflection_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
