"""Production entry point with one budget across all Action dispatches."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import replace
from types import SimpleNamespace

from sn_agent.runtime.goal.action_agent_session import ActionAgentSession
from sn_agent.runtime.goal.action_handoff import ActionHandoffState, HandoffCoordinator, nonempty
from sn_agent.runtime.goal.goal_agent import GoalAgent, GoalReview, ParentGoalCompletion
from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
from sn_agent.runtime.goal.initial_planning import plan_initial_subgoals
from sn_agent.runtime.goal.model_goal_reviewer import (
    review_goal_with_model,
    review_user_reply_with_model,
)
from sn_agent.runtime.goal.model_transport import MeteredGoalProvider
from sn_agent.runtime.goal.observation_store import ObservationStore
from sn_agent.runtime.goal.structured_output import StructuredOutputError
from sn_agent.runtime.message_origin import human_message, is_human_message
from sn_agent.runtime.native_channel import NativeChannel, NativeHostError
from sn_agent.runtime.providers import factory
from sn_agent.runtime.trace import utc_now_iso
from sn_agent.utils.redaction import redact_secrets


class GoalBudgetError(RuntimeError):
    pass


_INITIAL_GREETING = re.compile(
    r"^(?:你好|您好|嗨|哈喽|hello|hi|hey)[!！。,.，、\s]*$", re.IGNORECASE,
)
_INITIAL_THANKS = re.compile(
    r"^(?:谢谢|多谢|谢了|感谢|thanks|thank you)[!！。,.，、\s]*$", re.IGNORECASE,
)
_INITIAL_CAPABILITY_QUESTION = re.compile(
    r"^(?:你是谁|你能做什么|你会做什么|你可以做什么|help)[?？!！。,.，、\s]*$",
    re.IGNORECASE,
)


def _initial_conversation_reply(text: str) -> str | None:
    """Handle unmistakable chat locally before Goal planning.

    Planning must begin with a confirmed task.  The classifier intentionally
    recognizes only short, unambiguous chat; every other input is a task so a
    real request can never disappear behind a heuristic.
    """
    normalized = " ".join(text.split())
    if _INITIAL_GREETING.fullmatch(normalized):
        return "你好！请告诉我想完成的任务。"
    if _INITIAL_THANKS.fullmatch(normalized):
        return "不客气。需要继续时，请告诉我想完成的任务。"
    if _INITIAL_CAPABILITY_QUESTION.fullmatch(normalized):
        return "我可以协助分析、检查和执行具体任务。请告诉我希望完成的结果。"
    return None


class GoalSessionDriver:
    def __init__(self, session):
        self.session = session
        self.orchestrator = None
        self.usage = {}
        self._lock = asyncio.Lock()
        goal_config = factory.goal_model_config(session.config)
        self._owned_provider = (
            factory.make_provider(goal_config) if goal_config is not session.config else None
        )
        if self._owned_provider is not None:
            try:
                self._owned_provider.usage_monitor = getattr(session, "_usage_monitor", None)
            except Exception:  # noqa: BLE001 - 用量监控是可选旁路
                pass
        self.model_session = SimpleNamespace(
            _provider=MeteredGoalProvider(self._owned_provider or session._provider, self),
            config=goal_config, run_dir=session.run_dir,
            _ledger=getattr(session, "_ledger", None),
            _ledger_step=lambda: session.recorder.max_step_number(),
        )

    async def aclose(self):
        provider, self._owned_provider = self._owned_provider, None
        if provider is not None and provider is not self.session._provider:
            await provider.aclose()

    def _consume_usage(self, usage):
        for key, value in usage.items():
            self.usage[key] = self.usage.get(key, 0) + value

    def _remaining_tokens(self):
        limit = self.session.config.agents.budget.max_total_tokens
        if limit is None:
            return None
        return max(0, limit - self.usage.get("prompt_tokens", 0) - self.usage.get("completion_tokens", 0))

    def _check_budget(self):
        if self._remaining_tokens() == 0:
            raise GoalBudgetError("Goal–Action token budget exhausted")

    async def _plan_initial_subgoals(self, user_text, *, conversation=None):
        memory = None
        world = getattr(self.session, "_world_memory", None)
        if world is not None:
            # Long-term world memory feeds initial planning (memory-v1 §5.9).
            try:
                world.bind(user_text)
                content = world.knowledge(user_text, max_facts=30, timing="startup")
                content += world.procedures_text(user_text)
                memory = {"source": "world_memory", "status": "succeeded", "query": user_text,
                          "content": content or "没有相关记忆。"}
            except Exception as exc:  # noqa: BLE001 - planning goes on without memory
                memory = {"source": "world_memory", "status": "failed", "query": user_text,
                          "content": "", "error": f"{type(exc).__name__}: {exc}"}
        return await plan_initial_subgoals(
            self.model_session, user_text, conversation=conversation, memory_reference=memory,
        )

    def _completed_goal_cycle(self) -> bool:
        """Whether this session is idle after a verified Root Goal."""
        if self.orchestrator is not None:
            review = self.orchestrator.latest_review
            return bool(review is not None and review.kind == "completed_root")
        if not self.session._resume:
            return False
        path = self.session.run_dir / "action_handoff.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            return False
        review = payload.get("latest_review")
        return isinstance(review, dict) and review.get("kind") == "completed_root"

    def _begin_next_goal_cycle(self, user_text: str) -> None:
        """Rebase derived task state while retaining append-only run history."""
        s = self.session
        for key in (
            "finalized_at",
            "terminal_outcome",
            "terminal_report",
            "terminal_evidence_refs",
            "finished_at",
            "task_outcome",
            "final_content",
            "error",
        ):
            s._session_meta.pop(key, None)
        s._session_meta.update(status="running", run_status="running", updated_at=utc_now_iso())
        s._start_task_epoch(
            user_text,
            memory_rebase=(
                "上一用户目标已经完成。以下输入是同一会话中的新目标；"
                "旧目标、计划和完成状态仅作为历史，不得当作当前任务。\n"
                f"当前用户目标：{redact_secrets(user_text) or user_text}"
            ),
            reason="goal_completed_new_goal",
            preserve_controlled_goal=False,
        )
        self.orchestrator = None

    def _initialize(self, user_text):
        s = self.session
        goal_path, handoff_path = s.run_dir / "goal_state.json", s.run_dir / "action_handoff.json"
        if s._resume and not s._session_meta.get("goal_entry_pending"):
            if not goal_path.exists() or not handoff_path.exists():
                raise ValueError(
                    "Goal resume requires both goal_state.json and action_handoff.json. "
                    "旧单 Agent run 没有交接状态，不能直接按新框架续跑；请新建 session。"
                )
            from sn_agent.runtime.goal_runtime import GoalRuntime
            if GoalRuntime.load(goal_path) is None:
                raise ValueError("cannot resume invalid goal state")
            coordinator = HandoffCoordinator.load(handoff_path)
        else:
            coordinator = HandoffCoordinator()
        s._goal_controlled = True
        s._session_meta["goal_handoff"] = True
        s.recorder.write_session_meta(s._session_meta)
        if not s._goal_installed:
            s._install_goal_hook(user_text)
        s._goal_runtime.save(goal_path)
        action = ActionAgentSession(s, coordinator)
        self.orchestrator = GoalActionOrchestrator(
            goal_agent=GoalAgent(s._goal_runtime, coordinator, state_path=goal_path),
            handoff=coordinator, action_executor=action.execute, recorder=s.recorder,
            observation_store=ObservationStore.load(s.run_dir, s.recorder),
            async_decide=lambda goal, observation: review_goal_with_model(self.model_session, goal, observation),
            async_resolve_user_reply=lambda goal, observation, ask, reply: review_user_reply_with_model(
                self.model_session, goal, observation, ask, reply),
        )
        if s._resume and handoff_path.exists():
            raw = json.loads(handoff_path.read_text(encoding="utf-8")).get("latest_review")
            if raw:
                raw["authorization"] = None
                raw["parent_completions"] = tuple(ParentGoalCompletion(**item)
                                                    for item in raw.get("parent_completions", []))
                raw["evidence_refs"] = tuple(raw.get("evidence_refs", ()))
                self.orchestrator.latest_review = GoalReview(**raw)

    def _conversation_result(self, user_text, reply):
        from sn_agent.runtime.agent import TaskResult

        s = self.session
        s._turns += 1
        s.messages.extend([human_message(user_text), {"role": "assistant", "content": reply}])
        if s._context_engine is not None:
            s._context_engine.sync_history(s.messages, step=s.recorder.max_step_number())
        s.transcript.write("user", user_text)
        s.transcript.write("final", reply)
        result = TaskResult(
            reply, s.session_id, s.run_dir, s.recorder.max_step_number(),
            "conversation_reply", "unverified", usage=dict(self.usage),
        )
        s._session_meta.update(
            status=result.stop_reason, run_status="idle", task_outcome=result.task_outcome,
            finished_at=utc_now_iso(), final_content=reply, error=None,
            usage=result.usage, steps=result.steps, turns=s._turns, goal_handoff=False,
        )
        s.recorder.write_session_meta(s._session_meta)
        return result

    def _result(self, reason, content, *, error=None):
        from sn_agent.runtime.agent import TaskResult

        s = self.session
        from sn_agent.runtime.action_outcome import task_outcome_from_terminal

        review = self.orchestrator.latest_review if self.orchestrator else None
        completed = reason == "goal_completed" or (review is not None and review.kind == "completed_root")
        if completed and self.orchestrator is not None:
            # Idempotently repair both fresh and resumed runs.  Older runs may
            # already have a completed Goal tree while retaining a stale
            # waiting_for_goal handoff.
            handoff_was_completed = (
                self.orchestrator.handoff.state is ActionHandoffState.IDLE
                and self.orchestrator.handoff.active_authorization is None
            )
            self.orchestrator.handoff.complete()
            action = self.orchestrator.action
            if (
                not handoff_was_completed
                and action is not None
                and hasattr(action, "on_root_completed")
                and review is not None
            ):
                action.on_root_completed(review)
            self.orchestrator.persist()
            root = self.orchestrator.goal.tree.get(self.orchestrator.goal.tree.root_id)
            summary = redact_secrets(str(content or "").strip())
            content = "任务已完成。\n\n用户目标：\n" + root.description.strip()
            if summary:
                content += "\n\n完成汇报：\n" + summary
        if reason in {"goal_completed", "goal_blocked", "goal_waiting_for_user"}:
            ledger_hook = getattr(s, "_ledger_hook", None)
            if ledger_hook is not None and hasattr(ledger_hook, "sync_goals"):
                ledger_hook.sync_goals(s.recorder.max_step_number())
        outcome = task_outcome_from_terminal("success" if completed else None,
                                             stop_reason=reason, error=error)
        if reason == "goal_reflection_retryable" and review and review.conflict_id:
            outcome = "incomplete"
        result = TaskResult(content, s.session_id, s.run_dir, s.recorder.max_step_number(),
                            reason, outcome, error, dict(self.usage))
        s._session_meta.update(status=reason, run_status="idle" if completed else "paused",
                               task_outcome=outcome, steps=result.steps, finished_at=utc_now_iso(),
                               final_content=content, usage=result.usage, error=error,
                               goal_handoff=True)
        if self.orchestrator:
            tree = self.orchestrator.goal.tree
            s._session_meta["task"] = tree.get(tree.root_id).description
            s._session_meta["task_requirements"] = self.orchestrator.goal.runtime.requirements.to_dict()
            if completed:
                first_finalization = not s._session_meta.get("finalized_at")
                finalized_at = s._session_meta.get("finalized_at") or utc_now_iso()
                s._session_meta.update(
                    terminal_outcome="success",
                    finalized_at=finalized_at,
                    terminal_report=content,
                    terminal_evidence_refs=list(review.evidence_refs if review else ()),
                )
                history = s._session_meta.setdefault("completed_goal_history", [])
                history_entry = {
                    "goal": tree.get(tree.root_id).description,
                    "report": content,
                    "evidence_refs": list(review.evidence_refs if review else ()),
                    "finalized_at": finalized_at,
                }
                if not any(
                    isinstance(item, dict)
                    and item.get("goal") == history_entry["goal"]
                    and item.get("report") == history_entry["report"]
                    for item in history
                ):
                    history.append(history_entry)
                # Goal's final report is produced outside the ordinary Action
                # runner, so persist it explicitly for transcript consumers.
                if first_finalization:
                    s.transcript.write("final", content)
        s.recorder.write_session_meta(s._session_meta)
        return result

    async def send(self, user_text, *, force_task: bool = False, **callbacks):
        async with self._lock:
            return await self._send(user_text, force_task=force_task, **callbacks)

    async def _send(self, user_text, *, force_task: bool = False, **callbacks):
        user_text = nonempty(user_text, "user input")
        self.usage = {}
        s = self.session
        original_max = s._max_steps
        s._goal_send_callbacks = callbacks
        try:
            plan = None
            if self._completed_goal_cycle():
                if not force_task and (reply := _initial_conversation_reply(user_text)) is not None:
                    return self._conversation_result(user_text, reply)
                conversation = [
                    {"role": message["role"], "content": message["content"]}
                    for message in s.messages
                    if is_human_message(message) or message.get("role") == "assistant"
                ]
                plan = await self._plan_initial_subgoals(
                    user_text,
                    conversation=conversation,
                )
                self._begin_next_goal_cycle(user_text)
            if self.orchestrator is None:
                if plan is None and (not s._resume or s._session_meta.get("goal_entry_pending")):
                    if not force_task and (reply := _initial_conversation_reply(user_text)) is not None:
                        # Preserve the pre-goal marker so a later task entered
                        # after a chat-only turn can initialize normally, even
                        # across a session resume.
                        s._session_meta["goal_entry_pending"] = True
                        s.recorder.write_session_meta(s._session_meta)
                        return self._conversation_result(user_text, reply)
                    # Persist the pre-goal phase so interrupted planning and chat-only
                    # sessions can resume without fabricating a goal/handoff pair.
                    s._session_meta["goal_entry_pending"] = True
                    s.recorder.write_session_meta(s._session_meta)
                    conversation = [
                        {"role": message["role"], "content": message["content"]}
                        for message in s.messages
                        if is_human_message(message) or message.get("role") == "assistant"
                    ]
                    plan = await self._plan_initial_subgoals(
                        user_text,
                        conversation=conversation,
                    )
                self._initialize(user_text)
            o, c = self.orchestrator, self.orchestrator.coordinator
            # P-6: the user's own words become anchor entries verbatim.
            ledger = getattr(s, "_ledger", None)
            if ledger is not None:
                from sn_agent.runtime.ledger.hook import register_anchor

                register_anchor(ledger, user_text, step=s.recorder.max_step_number(),
                                kind="task" if c.state == "idle" else "correction")
            if c.active_task and c.state in {"current_goal", "executing", "waiting_for_goal"}:
                if user_text != c.active_task.root_goal:
                    # 新引导必须连同投递标记一起重置，否则上一条已投递的记录会把
                    # 这一条也判成「投过了」而永远不下发。
                    c.active_authorization = replace(
                        c.active_task,
                        user_guidance=user_text,
                        user_guidance_delivered_step=0,
                    )
                    o.persist()
            async with NativeChannel("goal") as host:
                return await self._drive(host, user_text, plan)
        except NativeHostError as exc:
            if self.orchestrator:
                self.orchestrator.persist()
            return self._result("runtime_host_failed", str(exc), error=str(exc))
        except StructuredOutputError as exc:
            if self.orchestrator:
                self.orchestrator.persist()
            return self._result("goal_planning_failed", str(exc), error=str(exc))
        except GoalBudgetError as exc:
            if self.orchestrator:
                self.orchestrator.persist()
            return self._result("token_budget_exhausted", str(exc))
        except asyncio.CancelledError:
            if self.orchestrator:
                self.orchestrator.persist()
            s._session_meta.update(status="cancelled", run_status="interrupted",
                                   task_outcome="incomplete", finished_at=utc_now_iso(),
                                   steps=s.recorder.max_step_number())
            s.recorder.write_session_meta(s._session_meta)
            raise
        finally:
            s._max_steps = original_max
            s._goal_token_remaining = None
            s._goal_send_callbacks = {}

    async def _drive(self, host, user_text, plan):
        """Service Rust scheduling commands using the current persisted Goal and Action."""
        s = self.session
        o = self.orchestrator
        c = o.coordinator
        event = {"event": "open", "budget": s._max_steps or s.config.agents.defaults.max_tool_iterations}
        report = None
        action_error = None
        while True:
            review = o.latest_review
            event.update(state=c.state, review=review.kind if review else None)
            command = json.loads(await host.exchange(json.dumps(event)))
            operation = command["command"]
            event = {"event": "ready"}
            if operation == "start":
                if plan is None:
                    plan = await self._plan_initial_subgoals(user_text)
                await o.start(user_text, initial_subgoals=plan)
                s._session_meta.pop("goal_entry_pending", None)
                s.recorder.write_session_meta(s._session_meta)
            elif operation == "reply":
                await o.reply(user_text)
            elif operation == "retry_review":
                await o.retry_review()
            elif operation == "run_action":
                root = o.goal.tree.get(o.goal.tree.root_id).description
                old_root = s._session_meta.get("task")
                if old_root and old_root != root:
                    # Rebase before checking the budget so a pause persists the new criteria.
                    s._start_task_epoch(
                        root, reason="goal_root_revision",
                        memory_rebase="用户已通过 Goal 修订终极目标：" + root + "\n当前观察：\n" +
                        s.store.observational_view())
                s._session_meta["task"] = root
                self._check_budget()
                s._max_steps = command["budget"]
                s._goal_token_remaining = self._remaining_tokens()
                s._last_action_iterations = 0
                report = await o.run_action_turn()
                action_error = o.action.last_result.error if o.action.last_result else None
                o.action.last_result = None
                event = {"event": "report", "steps": s._last_action_iterations,
                         "reason": report.extras.get("stop_reason", "")}
            elif operation == "finish_action":
                reason = report.extras.get("stop_reason", "")
                return self._result(reason, report.summary,
                                    error=report.summary if reason == "action_exception" else action_error)
            elif operation == "finish":
                reason = command["reason"]
                if reason == "goal_waiting_for_user":
                    return self._result(reason, c.pending_ask.question)
                if reason == "goal_reflection_retryable":
                    return self._result(reason, review.reflection, error=review.reflection)
                if reason in {"goal_completed", "goal_blocked"}:
                    return self._result(reason, review.reflection)
                if reason == "goal_terminated":
                    return self._result(reason, "Goal coordinator terminated")
                if reason == "max_iterations":
                    return self._result(reason, "本轮 Action 总步数预算已用完，交接状态已保存，可继续恢复。")
                raise RuntimeError(f"Unknown Rust Goal stop reason {reason!r}")
            else:
                raise RuntimeError(f"Unknown Rust Goal command {operation!r}")
