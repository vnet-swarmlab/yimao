import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.decision_postprocess import ActionRejected
from sn_agent.runtime.goal.action_agent_session import ActionAgentSession, ActionReviewHook
from sn_agent.runtime.goal.action_contract import GOAL_GUIDANCE_POLICY
from sn_agent.runtime.goal.discussion_history import discussion_history
from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
from sn_agent.runtime.goal.model_goal_reviewer import review_goal_with_model
from sn_agent.runtime.goal.proactive_message import GoalTrajectoryObserver, _ProgressReply
from sn_agent.runtime.hook import AgentHookContext
from sn_agent.runtime.providers import factory
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.trace import AgentStep, TraceRecorder, utc_now_iso
from sn_agent.runtime.working_memory import WorkingMemoryStore
from sn_agent.tools.registry import ToolRegistry


def response(mode="silent", message="", review_request=None, issue_fingerprint=""):
    payload = {
        "mode": mode, "message": message, "review_request": review_request,
    }
    if issue_fingerprint:
        payload["issue_fingerprint"] = issue_fingerprint
    return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


def call_context(step, name="probe", arguments=None):
    return AgentHookContext(
        iteration=step - 1, step_number=step, messages=[],
        tool_calls=[ToolCallRequest(id=f"call-{step}", name=name, arguments=arguments or {})],
        tool_results=["observed"], tool_events=[{"name": name, "status": "success"}],
    )


async def record(observer, session, step, name="probe", result="observed", arguments=None):
    session.recorder.append_step(AgentStep(
        step=step, timestamp=utc_now_iso(),
        action=json.dumps([{"tool": name, "arguments": arguments or {}}]),
        reasoning="", working_memory="", environment_response=result, action_status="success",
    ))
    await observer.after_iteration(call_context(step, name, arguments))


@pytest.fixture
async def setup(tmp_path, monkeypatch):
    observers = []

    async def build(chat, *, goals=None):
        provider = SimpleNamespace(chat_stream_with_retry=chat, aclose=AsyncMock())
        monkeypatch.setattr(factory, "make_provider", lambda config: provider)
        session = SimpleNamespace(
            run_dir=tmp_path, recorder=TraceRecorder(tmp_path), store=WorkingMemoryStore(tmp_path),
            config=Config(), _provider=object(),
        )
        orchestrator = GoalActionOrchestrator.for_task(
            "进入目的地", run_dir=tmp_path, action_executor=AsyncMock(),
        )
        await orchestrator.start("开始", initial_subgoals=goals or ["找到入口"])
        observer = GoalTrajectoryObserver()
        observer.bind(session, orchestrator.goal_agent)
        await observer.start(orchestrator.handoff.active_authorization)
        observers.append(observer)
        return observer, session, orchestrator, provider

    yield build
    for observer in observers:
        await observer.close()


@pytest.mark.asyncio
async def test_observer_uses_goal_model_and_provider_without_changing_action(setup, monkeypatch):
    requests, configs = [], []
    async def chat(messages, **kwargs):
        requests.append(kwargs)
        return response()
    observer, session, _, provider = await setup(chat)
    session.config.agents.goal.llm.model = "background-goal-model"
    session.config.agents.goal.llm.provider = "custom"
    session.config.agents.goal.llm.api_base = "https://goal.example/v1"
    before = session.config.model_dump()
    def make(config):
        configs.append(config)
        return provider
    monkeypatch.setattr(factory, "make_provider", make)
    await record(observer, session, 1)
    await observer._task
    assert requests[0]["model"] == "background-goal-model"
    assert configs[0].get_provider_name() == "custom"
    assert configs[0].get_api_base() == "https://goal.example/v1"
    assert session.config.model_dump() == before
    assert requests[0]["max_tokens"] == session.config.agents.defaults.goal_reflection_max_tokens


@pytest.mark.asyncio
async def test_trace_triggers_without_memory_or_twenty_step_wait_and_does_not_block(setup):
    entered, release = asyncio.Event(), asyncio.Event()
    requests = []

    async def chat(messages, **kwargs):
        requests.append((messages, kwargs))
        entered.set()
        await release.wait()
        return response()

    observer, session, _, _ = await setup(chat)
    await record(observer, session, 1)
    await asyncio.wait_for(entered.wait(), 1)
    # Further tool boundaries complete while Goal is waiting.
    await asyncio.wait_for(observer.before_execute_tools(call_context(2)), 0.2)
    context = json.loads(requests[0][0][1]["content"])
    assert context["context_kind"] == "trajectory_observation"
    assert context["current_goal"]["description"] == "找到入口"
    assert "goal_tree" not in context and "observation" not in context
    assert [r["step"] for r in context["action_trajectory"]["steps"]] == [1]
    assert requests[0][1]["max_tokens"] == session.config.agents.defaults.goal_reflection_max_tokens == 32768
    release.set()
    await asyncio.wait_for(observer._task, 1)


@pytest.mark.asyncio
async def test_lightweight_observer_does_not_consume_working_memory(setup):
    requests = []

    async def chat(messages, **kwargs):
        requests.append(json.loads(messages[1]["content"]))
        return response()

    observer, session, _, _ = await setup(chat)
    session.store.update("当前状态：旧入口", step=1)
    before = session.store.memory_path.read_bytes()
    await record(observer, session, 5, result="发现另一条路径")
    await observer._task

    context = requests[0]
    assert context["context_kind"] == "trajectory_observation"
    assert "goal_tree" not in context and "observation" not in context
    assert "working_memory_excerpt" not in context
    assert session.store.memory_path.read_bytes() == before




@pytest.mark.asyncio
async def test_observer_serialized_input_has_shared_evidence_policy_and_original_middle(setup):
    requests = []

    async def chat(messages, **kwargs):
        requests.append(json.loads(messages[1]["content"]))
        return response()

    observer, session, orch, _ = await setup(chat)
    session.store.update("已验证事实：\n[g1 已完成·已验证]\n账号已创建。", step=1)
    memory_before = session.store.memory_path.read_bytes()
    tree_before = orch.goal_agent.runtime.tree.to_dict()
    original = "找到入口的前提是已经取得钥匙，否则无法通过。"
    body = "无关背景" * 300 + "\n\n" + original + "\n\n" + "无关背景" * 300
    await record(observer, session, 5, name="write_stdin", arguments={"chars": "help gate\n"},
                 result=json.dumps({"status": "running", "output": body}))
    await observer._task
    request = requests[0]
    assert "帮助中的条件句不是针对当前角色的检测" in request["evidence_policy"]
    assert original in request["action_trajectory"]["steps"][0]["observation_excerpt"]
    assert "artifact_read" in request["action_trajectory"]["steps"][0]["evidence_kind"]
    assert "working_memory_excerpt" not in request
    assert session.store.memory_path.read_bytes() == memory_before
    assert orch.goal_agent.runtime.tree.to_dict() == tree_before


@pytest.mark.asyncio
async def test_inflight_updates_coalesce_into_latest_twenty_steps(setup):
    entered, release = asyncio.Event(), asyncio.Event()
    windows = []
    active = maximum = 0

    async def chat(messages, **kwargs):
        nonlocal active, maximum
        active += 1
        maximum = max(active, maximum)
        window = json.loads(messages[1]["content"])["action_trajectory"]
        windows.append([r["step"] for r in window["steps"]])
        try:
            if len(windows) == 1:
                entered.set()
                await release.wait()
            return response()
        finally:
            active -= 1

    observer, session, _, _ = await setup(chat)
    await record(observer, session, 1)
    await asyncio.wait_for(entered.wait(), 1)
    for step in range(2, 31):
        await record(observer, session, step)
    assert len(windows) == 1
    release.set()
    await asyncio.wait_for(observer._task, 1)
    assert windows == [[1], list(range(11, 31))]
    assert maximum == 1
    # Repeated hooks with no new persisted trace do not create more calls.
    await observer.before_iteration(call_context(31))
    assert len(windows) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["message", "consult", "silent"])
async def test_extra_metadata_does_not_drop_valid_reply_or_change_its_mode(setup, mode):
    message = "目标已达成，请交接。" if mode != "silent" else ""
    payload = {
        "mode": mode, "message": message, "reply_kind": "suggestion",
        "title": "g1 已达成，建议交接", "next_goal_id": "g0",
    }
    raw = json.dumps(payload, ensure_ascii=False)
    chat = AsyncMock(return_value=LLMResponse(content=raw))
    observer, session, orch, _ = await setup(chat)
    before = orch.goal_agent.runtime.tree.to_dict()
    auth = orch.handoff.active_authorization

    await record(observer, session, 1)
    await observer._task
    ctx = call_context(2)
    await observer.before_iteration(ctx)

    assert chat.await_count == 1  # Local tolerance must not request another generation.
    assert '"additionalProperties":false' in chat.await_args.args[0][0]["content"]
    assert orch.goal_agent.runtime.tree.to_dict() == before
    assert orch.handoff.active_authorization == auth
    audit = json.loads((session.run_dir / "goal_model_attempts.jsonl").read_text().splitlines()[-1])
    assert audit["success"] is True
    assert audit["raw_response"] == raw  # Preserve discarded metadata for diagnosis.
    history = discussion_history(session.run_dir, auth.goal_id)["recent_exchanges"]
    if mode == "silent":
        assert "goal_trajectory_notice" not in ctx.context_items
        assert "goal.memory_reminder" not in ctx.context_items
        assert history == []
    else:
        assert message in ctx.context_items["goal_trajectory_notice"].content
        assert "next_goal_id" not in ctx.context_items["goal_trajectory_notice"].content
        assert history[0]["goal_reply"] == message
        assert history[0]["consultation_requested"] is (mode == "consult")
        assert "goal.memory_reminder" not in ctx.context_items
        assert "记忆工具提醒" not in history[0]["goal_reply"]
    if mode == "consult":
        with pytest.raises(ActionRejected):
            await observer.before_execute_tools(call_context(2))
        with pytest.raises(ActionRejected):
            await observer.before_execute_tools(call_context(2, "mcp_pi_memory_mem_query"))
        await observer.before_execute_tools(call_context(2, "consult_goal"))
    else:
        await observer.before_execute_tools(call_context(2))


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [
    {"message": "缺少模式"},
    {"mode": "finish", "message": "错误模式"},
    {"mode": "message"},
    {"mode": "consult", "message": "   "},
    {"mode": "silent", "message": "不能静默发送正文"},
    {"mode": "message", "message": {"text": "错误类型"}},
    {"mode": "message", "message": "超长" * 1001},
    {"mode": "message", "message": "正文", "reply_kind": "command"},
])
async def test_extra_metadata_does_not_mask_invalid_reply(setup, payload):
    chat = AsyncMock(return_value=LLMResponse(content=json.dumps({"title": "标题", **payload})))
    observer, session, orch, _ = await setup(chat)
    await record(observer, session, 1)
    await observer._task
    ctx = call_context(2)
    await observer.before_iteration(ctx)

    assert chat.await_count == 1
    assert "goal_trajectory_notice" not in ctx.context_items
    assert observer.completion_guard() is None
    assert discussion_history(session.run_dir, orch.handoff.active_authorization.goal_id)["recent_exchanges"] == []
    row = json.loads((session.run_dir / "goal_reflections.jsonl").read_text().splitlines()[-1])
    assert row["outcome"] == "progress_error"


@pytest.mark.asyncio
async def test_advisory_delivered_once_without_mutating_goal_or_gating_tools(setup):
    async def chat(messages, **kwargs):
        return response("message", "检查过侧门吗？")

    observer, session, orch, _ = await setup(chat)
    before = orch.goal_agent.runtime.tree.to_dict()
    auth = orch.handoff.active_authorization
    await record(observer, session, 1)
    await observer._task
    assert discussion_history(session.run_dir, auth.goal_id)["recent_exchanges"] == []
    ctx = call_context(2)
    action_hook = ActionReviewHook(session, orch.handoff)
    await action_hook.before_iteration(ctx)
    await observer.before_iteration(ctx)
    assert "检查过侧门" in ctx.context_items["goal_trajectory_notice"].content
    assert GOAL_GUIDANCE_POLICY in ctx.context_items["goal_trajectory_notice"].content
    await observer.before_execute_tools(ctx)
    assert observer.completion_guard() is None
    assert orch.goal_agent.runtime.tree.to_dict() == before
    assert orch.handoff.active_authorization == auth
    history = discussion_history(session.run_dir, auth.goal_id)["recent_exchanges"]
    assert len(history) == 1 and history[0]["initiator"] == "goal"
    second = call_context(2)
    await action_hook.before_iteration(second)
    await observer.before_iteration(second)
    assert "goal_trajectory_notice" not in second.context_items
    assert "goal.memory_reminder" not in second.context_items
    assert "检查过侧门" in second.context_items["action.current_goal"].content


@pytest.mark.asyncio
async def test_repeated_message_fingerprint_waits_for_action_response_steps(setup):
    replies = [
        response("message", "step:1 停在普通密码提示，请输入普通密码。", issue_fingerprint="register_password"),
        response("message", "step:2 仍是普通密码提示，请输入普通密码。", issue_fingerprint="register_password"),
        response("message", "step:3 还是普通密码提示，请输入普通密码。", issue_fingerprint="register_password"),
        response("message", "step:4 仍未处理普通密码提示，请输入普通密码。", issue_fingerprint="register_password"),
    ]
    chat = AsyncMock(side_effect=replies)
    observer, session, orch, _ = await setup(chat)
    observer.OBSERVE_INTERVAL_STEPS = 1  # isolate the cooldown from the cadence
    auth = orch.handoff.active_authorization

    await record(observer, session, 1)
    await observer._task
    first = call_context(2)
    await observer.before_iteration(first)
    assert "step:1 停在普通密码提示" in first.context_items["goal_trajectory_notice"].content

    await record(observer, session, 2)
    await observer._task
    second = call_context(3)
    await observer.before_iteration(second)
    assert "goal_trajectory_notice" not in second.context_items

    await record(observer, session, 3)
    await observer._task
    third = call_context(4)
    await observer.before_iteration(third)
    assert "goal_trajectory_notice" not in third.context_items

    await record(observer, session, 4)
    await observer._task
    fourth = call_context(5)
    await observer.before_iteration(fourth)
    assert "step:4 仍未处理普通密码提示" in fourth.context_items["goal_trajectory_notice"].content

    rows = [json.loads(line) for line in (session.run_dir / "goal_reflections.jsonl").read_text().splitlines()]
    assert [row["outcome"] for row in rows] == [
        "message", "message_cooldown", "message_cooldown", "message",
    ]
    history = discussion_history(session.run_dir, auth.goal_id)["recent_exchanges"]
    assert [row["goal_reply"] for row in history] == [
        "step:1 停在普通密码提示，请输入普通密码。",
        "step:4 仍未处理普通密码提示，请输入普通密码。",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True])
async def test_lost_condition_consult_creates_recovery_and_returns_after_verification(setup, structured):
    observer, session, orch, _ = await setup(AsyncMock(return_value=response(
        "consult", "访问会话已失效，当前任务无法继续；先讨论恢复目标。",
        {"reason": "condition_lost", "evidence_refs": ["step:1"]} if structured else None,
    )))
    original = orch.handoff.active_authorization
    await record(observer, session, 1, result="服务确认访问会话已失效，拒绝执行请求")
    await observer._task
    with pytest.raises(ActionRejected):
        await observer.before_execute_tools(call_context(2))
    if not structured:
        await observer.before_execute_tools(call_context(2, "consult_goal"))
    background = observer.take_review_request() if structured else None

    replies = [
        {"outcome": "continue", "current_goal_status": "needs_more_evidence",
         "reflection": "先恢复原任务所需访问条件",
         "new_subgoals": [{"description": "恢复有效访问会话并验证可继续请求",
                           "parent_id": original.goal_id, "resume_goal_id": original.goal_id,
                           "relation": "requires", "local_id": "recovery", "goal_type": "current"}]},
        {"outcome": "completed", "current_goal_status": "satisfied",
         "reflection": "访问会话已恢复且服务确认可继续", "completion_evidence_refs": ["step:2"]},
    ]
    session._provider = SimpleNamespace(chat_stream_with_retry=AsyncMock(side_effect=[
        LLMResponse(content=json.dumps(item, ensure_ascii=False)) for item in replies
    ]))

    async def decide(goal, observation):
        return await review_goal_with_model(session, goal, observation)

    orch.async_decide = decide
    orch.action_executor = AsyncMock(return_value=(
        "必要访问条件失效，建议先恢复", ("step:1",),
        {"report_kind": "handoff", "background_review": background} if structured
        else {"report_kind": "consultation"},
    ))
    await orch.run_action_turn()
    await observer.after_iteration(call_context(2, "consult_goal"))
    recovery = orch.handoff.active_authorization
    tree = orch.goal_agent.runtime.tree
    assert recovery.goal_id != original.goal_id
    assert tree.get(recovery.goal_id).resume_goal_id == original.goal_id
    assert tree.get(original.goal_id).status == "blocked"
    assert orch.latest_review.consultation_escalated is (not structured)
    assert orch.action_executor.await_count == 1  # No extra Action handoff to escalate.
    assert session._provider.chat_stream_with_retry.await_count == 1

    orch.recorder.append_step(AgentStep(
        step=2, timestamp=utc_now_iso(), action="恢复访问会话", reasoning="", working_memory="",
        environment_response="服务确认会话有效，可继续请求", action_status="success",
    ))
    orch.action_executor = AsyncMock(return_value=(
        "已恢复并验证访问条件", ("step:2",), {"report_kind": "handoff"},
    ))
    await orch.run_action_turn()
    assert tree.get(recovery.goal_id).status == "completed"
    assert tree.get(original.goal_id).status == "open"
    assert orch.handoff.active_authorization.goal_id == original.goal_id
    assert orch.handoff.active_authorization.instruction == original.instruction
    assert len(tree.all_goals()) == 3


@pytest.mark.asyncio
async def test_consult_arriving_during_generation_blocks_next_batch_but_allows_handoff(setup):
    entered, release = asyncio.Event(), asyncio.Event()

    async def chat(messages, **kwargs):
        entered.set()
        await release.wait()
        return response("consult", "发现未讨论的经验门槛，请先交流补齐方案。")

    observer, session, orch, _ = await setup(chat)
    auth = orch.handoff.active_authorization
    await record(observer, session, 1)
    await entered.wait()
    ctx = call_context(2)
    await observer.before_iteration(ctx)  # No reply when Action starts generating.
    release.set()
    await observer._task
    with pytest.raises(ActionRejected, match="经验门槛"):
        await observer.before_execute_tools(ctx)
    assert observer.completion_guard()
    await observer.before_execute_tools(call_context(2, "consult_goal"))
    await observer.before_execute_tools(call_context(2, "handoff_to_goal"))
    batch = call_context(2, "consult_goal")
    batch.tool_calls.append(ToolCallRequest(id="extra", name="probe", arguments={}))
    with pytest.raises(ActionRejected):
        await observer.before_execute_tools(batch)
    # Failed/rejected attempts cannot acknowledge the request.
    batch.tool_events = [{"status": "rejected"}]
    await observer.after_iteration(batch)
    assert observer.completion_guard()
    await observer.after_iteration(call_context(2, "consult_goal"))
    assert observer.completion_guard() is None
    assert orch.handoff.active_authorization == auth  # Existing orchestrator owns transfer.


@pytest.mark.asyncio
async def test_running_tool_finishes_before_consult_gate_takes_effect(setup):
    entered, release = asyncio.Event(), asyncio.Event()

    async def chat(messages, **kwargs):
        entered.set()
        await release.wait()
        return response("consult", "请讨论新条件")

    observer, session, _, _ = await setup(chat)
    await record(observer, session, 1)
    await entered.wait()
    await observer.before_execute_tools(call_context(2))
    # Simulate the already-dispatched tool continuing while Goal replies.
    release.set()
    await observer._task
    await record(observer, session, 2, result="tool finished normally")
    assert session.recorder.max_step_number() == 2
    with pytest.raises(ActionRejected):
        await observer.before_execute_tools(call_context(3))


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [None, "bad", "invalid", "timeout"])
async def test_failed_check_does_not_gate_or_retry_without_new_trace(setup, reply):
    calls = []

    async def chat(messages, **kwargs):
        calls.append(1)
        if reply == "timeout":
            raise TimeoutError()
        if reply == "invalid":
            return response("consult", "")
        return LLMResponse(content=reply)

    observer, session, _, _ = await setup(chat)
    await record(observer, session, 1)
    await observer._task
    await observer.before_iteration(call_context(2))
    await observer.before_execute_tools(call_context(2))
    assert observer.completion_guard() is None and len(calls) == 1
    rows = [json.loads(line) for line in (session.run_dir / "goal_reflections.jsonl").read_text().splitlines()]
    assert rows[-1]["outcome"] == "progress_error"
    await record(observer, session, 2)
    await observer._task
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_observer_continues_after_user_guidance_delivery(setup):
    chat = AsyncMock(side_effect=[response("message", "step:1 出现新证据，请核对。"), response()])
    observer, session, orch, _ = await setup(chat)
    task = replace(orch.handoff.active_authorization, user_guidance="继续")
    orch.handoff.active_authorization = task
    session.messages = [{"role": "system", "content": "sys"}]
    session.registry = ToolRegistry()
    action = ActionAgentSession(session, orch.handoff)
    # Match execute(): delivery updates the coordinator before start receives
    # the original immutable task envelope.
    action._prepare_goal_context(task)
    assert orch.handoff.active_authorization.user_guidance_delivered_step > 0
    assert task.user_guidance_delivered_step == 0
    await observer.start(task)

    await record(observer, session, 1)
    assert observer._task is not None
    await observer._task
    context = call_context(2)
    await observer.before_iteration(context)
    assert "step:1 出现新证据" in context.context_items["goal_trajectory_notice"].content
    assert discussion_history(session.run_dir, task.goal_id)["recent_exchanges"][-1]["goal_reply"] == (
        "step:1 出现新证据，请核对。"
    )
    for step in range(2, 2 + observer.OBSERVE_INTERVAL_STEPS):
        await record(observer, session, step)
    await observer._task
    assert chat.await_count == 2


@pytest.mark.asyncio
async def test_notice_consumption_does_not_discard_inflight_observation(setup):
    entered, release = asyncio.Event(), asyncio.Event()

    async def chat(messages, **kwargs):
        entered.set()
        await release.wait()
        return response("consult", "step:1 已完成，请验收。", {
            "reason": "completion", "evidence_refs": ["step:1"],
        })

    observer, session, orch, _ = await setup(chat)
    task = replace(orch.handoff.active_authorization, goal_failure_notice="恢复通知")
    orch.handoff.active_authorization = task
    await observer.start(task)
    await record(observer, session, 1)
    await asyncio.wait_for(entered.wait(), 1)
    hook = ActionReviewHook(session, orch.handoff)
    hook._consume_goal_failure_notice(task)
    assert orch.handoff.active_authorization.goal_failure_notice == ""
    release.set()
    await observer._task
    request = observer.take_review_request()
    assert request is not None
    assert request["authorization_id"] == task.task_id


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["redispatch", "goal", "revoke"])
async def test_changed_task_discards_inflight_observation(setup, change):
    entered, release = asyncio.Event(), asyncio.Event()

    async def chat(messages, **kwargs):
        entered.set()
        await release.wait()
        return response("consult", "旧任务的问题")

    observer, session, orch, _ = await setup(chat)
    await record(observer, session, 1)
    await asyncio.wait_for(entered.wait(), 1)
    task = orch.handoff.active_authorization
    if change == "redispatch":
        orch.handoff.authorize(task.goal_id, task.instruction)
    elif change == "goal":
        orch.handoff.active_authorization = replace(task, goal_id="another-goal")
    else:
        orch.handoff.active_authorization = None
    release.set()
    await observer._task
    context = call_context(2)
    await observer.before_iteration(context)
    assert "goal_trajectory_notice" not in context.context_items
    assert observer.completion_guard() is None
    rows = [json.loads(line) for line in (session.run_dir / "goal_reflections.jsonl").read_text().splitlines()]
    assert rows[-1]["outcome"] == "stale"


@pytest.mark.asyncio
async def test_goal_change_discards_late_reply_and_close_cancels_provider(setup):
    entered, release = asyncio.Event(), asyncio.Event()
    cancelled = asyncio.Event()

    async def chat(messages, **kwargs):
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return response("consult", "旧目标的问题")

    observer, session, orch, provider = await setup(chat)
    await record(observer, session, 1)
    await entered.wait()
    # Rebinding means even a response to an otherwise equal lease is stale.
    observer.bind(session, SimpleNamespace(handoff=orch.handoff))
    release.set()
    await observer._task
    assert observer._pending is None
    assert observer.completion_guard() is None
    observer.bind(session, orch.goal_agent)
    await observer.start(orch.handoff.active_authorization)
    entered.clear()
    release.clear()
    await record(observer, session, 2)
    await entered.wait()
    await observer.close()
    assert cancelled.is_set()
    provider.aclose.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["completion", "condition_lost", "prerequisite_unmet"])
@pytest.mark.parametrize("mode", ["silent", "message", "consult"])
async def test_structured_review_overrides_mode_and_includes_newer_evidence(setup, reason, mode):
    chat = AsyncMock(return_value=response(mode, "step:1 存在关键证据，请正式复盘。", {
        "reason": reason, "evidence_refs": ["step:1"], "title": "可容忍的附加字段",
    }))
    observer, session, orch, _ = await setup(chat)
    auth = orch.handoff.active_authorization
    before = orch.goal_agent.runtime.tree.to_dict()
    await record(observer, session, 1, result="触发时的原始回执")
    await observer._task
    # A tool already in flight completes before control is reclaimed.
    await record(observer, session, 2, result="新的回执推翻旧判断，条件已变化")
    with pytest.raises(ActionRejected):
        await observer.before_execute_tools(call_context(3))
    request = observer.take_review_request()
    assert request["reason"] == reason
    assert request["observed_through_step"] == 1
    assert request["handoff_through_step"] == 2
    assert request["trigger_observations"][0]["observation_excerpt"] == "触发时的原始回执"
    assert request["latest_observations"][-1]["observation_excerpt"] == "新的回执推翻旧判断，条件已变化"
    assert observer.take_review_request() is None
    assert orch.handoff.active_authorization == auth
    assert orch.goal_agent.runtime.tree.to_dict() == before
    assert chat.await_count == 1


@pytest.mark.asyncio
async def test_stale_review_cannot_transfer_a_new_lease(setup):
    observer, session, orch, _ = await setup(AsyncMock(return_value=response(
        "message", "step:1 已完成，请验收。",
        {"reason": "completion", "evidence_refs": ["step:1"]},
    )))
    await record(observer, session, 1)
    await observer._task
    orch.handoff.authorize(orch.handoff.active_authorization.goal_id, "重新派发")
    assert observer.take_review_request() is None
    await observer.before_execute_tools(call_context(2))


@pytest.mark.asyncio
@pytest.mark.parametrize("review_signal", [
    {"reason": "invented", "evidence_refs": ["step:1"]},
    {"reason": "verification_conflict", "evidence_refs": ["step:1"]},
    {"reason": "completion", "evidence_refs": []},
    {"reason": "completion", "evidence_refs": ["step:2"]},
    {"reason": "completion", "evidence_refs": ["step:1 extra text"]},
    {"reason": "prerequisite_unmet", "evidence_refs": []},
    {"reason": "prerequisite_unmet", "evidence_refs": ["step:2"]},
])
async def test_invalid_review_signal_cannot_take_control(setup, review_signal):
    observer, session, _, _ = await setup(AsyncMock(return_value=response("message", "请求验收", review_signal)))
    await record(observer, session, 1)
    await observer._task
    assert observer.take_review_request() is None
    await observer.before_execute_tools(call_context(2))


@pytest.mark.asyncio
@pytest.mark.parametrize("already_satisfied", [False, True])
async def test_new_prerequisite_review_grows_tree_and_resumes_original_goal(setup, already_satisfied):
    async def observe(messages, **kwargs):
        prompt = messages[0]["content"]
        assert "必须填写 review_request reason=prerequisite_unmet" in prompt
        assert "同时引用条件规则与当前未达标状态" in prompt
        assert "仅有条件规则而无当前未满足的证据" in prompt
        # Reproduce the failure's ordinary-message mode, now carrying the
        # explicit structural transition signal rather than waiting on Action.
        return response("message", "step:2 裁缝活需要500经验，step:1 当前经验0，先补齐前置。", {
            "reason": "prerequisite_unmet", "evidence_refs": ["step:1", "step:2"],
        }, issue_fingerprint="sewing_experience")

    observer, session, orch, _ = await setup(observe, goals=["领取针线活并完成二十件", "领取报酬"])
    original = orch.handoff.active_authorization
    tree = orch.goal_agent.runtime.tree
    before = tree.to_dict()
    # A repeated advisory must not suppress the formal prerequisite request.
    observer._last_message_fingerprint = "sewing_experience"
    observer._last_message_step = 1
    session.recorder.append_step(AgentStep(
        step=1, timestamp=utc_now_iso(), action="score", reasoning="", working_memory="",
        environment_response="女性，悟性22，实战经验0", action_status="success",
    ))
    await record(observer, session, 2, name="help", result="裁缝工作要求：女性，悟性二十点，经验五百点。")
    await observer._task
    assert tree.to_dict() == before  # The background observer cannot mutate the tree.
    if already_satisfied:
        # An in-flight action may finish before the next safe boundary.
        session.recorder.append_step(AgentStep(
            step=3, timestamp=utc_now_iso(), action="score", reasoning="", working_memory="",
            environment_response="实战经验510", action_status="success",
        ))
    hook = ActionReviewHook(session, orch.handoff)
    hook.observer = observer
    assert hook.dispatch_guard(ToolCallRequest("next", "probe", {})) is not None
    stop_reason, report = hook.boundary_stop()
    assert stop_reason == "goal_handoff"
    request = hook.background_review
    assert request["reason"] == "prerequisite_unmet"
    assert request["evidence_refs"] == ["step:1", "step:2"]
    assert tree.to_dict() == before

    async def formal_reply(messages, **kwargs):
        assert kwargs["caller"] == "goal_reflection"
        assert "prerequisite_unmet 时核对前置条件规则和当前未达标状态" in messages[0]["content"]
        context = json.loads(messages[1]["content"])
        background = context["observation"]["extras"]["background_review"]
        assert background["reason"] == "prerequisite_unmet"
        assert "经验0" in background["trigger_observations"][0]["observation_excerpt"]
        assert "经验五百点" in background["trigger_observations"][1]["observation_excerpt"]
        reply = {
            "outcome": "continue", "current_goal_status": "needs_more_evidence",
            "reflection": "当前已达标，继续原目标" if already_satisfied else "确认经验不足，先补齐前置再恢复裁衣",
        }
        if already_satisfied:
            assert "实战经验510" in json.dumps(context, ensure_ascii=False)
            reply.update(next_goal_id=original.goal_id, next_instruction=original.instruction)
        else:
            reply["new_subgoals"] = [{
                "description": "将实战经验提升至至少500点并验证",
                "parent_id": original.goal_id, "relation": "requires",
                "resume_goal_id": original.goal_id, "local_id": "experience", "goal_type": "current",
            }]
        return LLMResponse(content=json.dumps(reply, ensure_ascii=False))

    session._provider = SimpleNamespace(chat_stream_with_retry=AsyncMock(side_effect=formal_reply))

    async def decide(goal, observation):
        return await review_goal_with_model(session, goal, observation)

    orch.async_decide = decide
    orch.action_executor = AsyncMock(return_value=(
        report, ("step:1", "step:2", "step:3") if already_satisfied else ("step:1", "step:2"),
        {"report_kind": "handoff", "background_review": request},
    ))
    await orch.run_action_turn()
    assert session._provider.chat_stream_with_retry.await_count == 1  # No fast consultation/completion shortcut.
    assert not orch.latest_review.consultation_escalated
    if already_satisfied:
        assert len(tree.all_goals()) == 3
        assert tree.get(original.goal_id).status == "open"
        assert orch.handoff.active_authorization.goal_id == original.goal_id
        return

    prerequisite = orch.handoff.active_authorization
    node = tree.get(prerequisite.goal_id)
    assert node.parent_id == node.resume_goal_id == original.goal_id
    assert node.relation == "requires"
    assert tree.get(original.goal_id).status == "blocked"
    assert len(tree.all_goals()) == 4
    persisted = json.loads(orch.goal_agent.state_path.read_text())["tree"]
    assert persisted["focused_goal_id"] == prerequisite.goal_id
    assert any(item["goal_id"] == prerequisite.goal_id for item in persisted["nodes"])

    orch.recorder.append_step(AgentStep(
        step=3, timestamp=utc_now_iso(), action="score", reasoning="", working_memory="",
        environment_response="实战经验510", action_status="success",
    ))
    session._provider.chat_stream_with_retry = AsyncMock(return_value=LLMResponse(content=json.dumps({
        "outcome": "completed", "current_goal_status": "satisfied",
        "reflection": "经验已达标，返回原裁衣目标", "completion_evidence_refs": ["step:3"],
    }, ensure_ascii=False)))
    orch.action_executor = AsyncMock(return_value=("经验已达标", ("step:3",), {"report_kind": "handoff"}))
    await orch.run_action_turn()
    assert tree.get(prerequisite.goal_id).status == "completed"
    assert tree.get(original.goal_id).status == "open"
    assert orch.handoff.active_authorization.goal_id == original.goal_id
    assert orch.handoff.active_authorization.instruction == original.instruction
    assert len(tree.all_goals()) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", [False, True])
async def test_formal_completion_review_accepts_or_requests_specific_evidence(setup, conflict):
    observer, session, orch, _ = await setup(AsyncMock(return_value=response(
        "message", "step:1 经验已达标，请正式核对验收。",
        {"reason": "completion", "evidence_refs": ["step:1"]},
    )), goals=["达到500经验", "领取下一项任务"])
    original = orch.handoff.active_authorization
    session.recorder.append_step(AgentStep(
        step=1, timestamp=utc_now_iso(), action="score", reasoning="", working_memory="",
        environment_response="实战经验510。历史记录：你最后一次是被毒蛇杀死了。",
        action_status="error" if conflict else "success", failure_category="fatal" if conflict else None,
    ))
    await observer.after_iteration(call_context(1))
    await observer._task
    request = observer.take_review_request()
    tree = orch.goal_agent.runtime.tree
    assert tree.get(original.goal_id).status == "open"

    async def formal_reply(messages, **kwargs):
        # This must be a formal review call, with the original receipt still
        # available even when the step's verification status is a failure.
        context = json.loads(messages[1]["content"])
        evidence = context["observation"]["extras"]["background_review"]["trigger_observations"][0]
        assert "实战经验510" in evidence["observation_excerpt"]
        assert tree.get(original.goal_id).status == "open"
        return LLMResponse(content=json.dumps({
            "outcome": "continue" if conflict else "completed",
            "current_goal_status": "needs_more_evidence" if conflict else "satisfied",
            "reflection": "核对状态标签冲突，保留已达标数值" if conflict else "证据已满足500经验要求",
            "completion_evidence_refs": [] if conflict else ["step:1"],
            "next_goal_id": original.goal_id if conflict else "g2",
            "next_instruction": "达到500经验" if conflict else "领取下一项任务",
            "action_advisory": "只补一次当前存活状态回执，无须继续刷经验" if conflict else None,
        }, ensure_ascii=False))

    session._provider = SimpleNamespace(chat_stream_with_retry=AsyncMock(side_effect=formal_reply))
    async def decide(goal, observation):
        return await review_goal_with_model(session, goal, observation)
    orch.async_decide = decide
    orch.action_executor = AsyncMock(return_value=(
        "框架收到正式复盘请求", ("step:1",), {"report_kind": "handoff", "background_review": request},
    ))
    report = await orch.run_action_turn()
    assert session._provider.chat_stream_with_retry.await_count == 1
    assert orch.handoff.active_authorization.goal_id == (original.goal_id if conflict else "g2")
    assert tree.get(original.goal_id).status == ("open" if conflict else "completed")
    if conflict:
        assert orch.handoff.active_authorization.goal_advisory == "只补一次当前存活状态回执，无须继续刷经验"
        assert orch.observation_store.get(report.report_id).verified_refs == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("timing", ["generation", "tool", "batch"])
@pytest.mark.parametrize("reason", ["completion", "condition_lost", "prerequisite_unmet"])
async def test_real_runner_returns_review_without_action_handoff_and_keeps_process(
    tmp_path, monkeypatch, timing, reason,
):
    from sn_agent.tools.base import Tool

    entered, release = asyncio.Event(), asyncio.Event()
    executed, requests, instances = [], [], []

    class Probe(Tool):
        name = "probe"
        description = "Read a simulated state."
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            executed.append("probe")
            if len(executed) == 2:
                await entered.wait()
                release.set()
                await action._observer._task
                return "较新回执：状态已改变，应重新判断"
            return "触发回执：需要正式核对"

    async def action_chat(*, messages, **kwargs):
        requests.append(messages)
        assert len(requests) <= 2, "Review must not require another Action generation"
        if len(requests) == 2:
            await entered.wait()
            if timing == "generation":
                release.set()
                await action._observer._task
        calls = [ToolCallRequest(f"call-{len(requests)}", "probe", {})]
        if len(requests) == 2 and timing == "batch":
            calls.append(ToolCallRequest("undispatched", "probe", {}))
        return LLMResponse(content="", tool_calls=calls,
                           usage={"prompt_tokens": 10, "completion_tokens": 2})

    async def goal_chat(messages, **kwargs):
        entered.set()
        await release.wait()
        return response("message", "step:1 需要正式核对，暂停并复盘。", {
            "reason": reason, "evidence_refs": ["step:1"],
        })

    action_provider = SimpleNamespace(chat_with_retry=action_chat, aclose=AsyncMock())
    goal_provider = SimpleNamespace(chat_stream_with_retry=goal_chat, aclose=AsyncMock())

    def make_provider(config):
        provider = action_provider if not instances else goal_provider
        instances.append(provider)
        return provider

    monkeypatch.setattr(factory, "make_provider", make_provider)
    monkeypatch.chdir(tmp_path)
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    orch, action = await GoalActionOrchestrator.create_live(
        "核对实际状态", environment_tool_names={"probe"}, config=config, session_id="forced-review",
    )
    action.session.registry.register(Probe())
    try:
        # Real persistent stdin process: the control transfer must leave it open.
        proc = await action.session.registry.get("exec").execute(
            command="cat", yield_time_ms=1, stdin_open=True,
        )
        auth = await orch.start("开始", initial_subgoals=["核对当前状态"])
        report, refs, extras = await asyncio.wait_for(action.execute(auth), 8)
        assert "working_memory" not in extras
        assert extras["report_kind"] == "handoff"
        assert extras["stop_reason"] == "goal_handoff"
        assert extras["background_review"]["reason"] == reason
        assert len(executed) == (1 if timing == "generation" else 2)
        assert len(requests) == 2
        assert action.last_result.usage["prompt_tokens"] == 20
        assert orch.handoff.active_authorization == auth  # Still awaiting formal validation.
        assert orch.goal_agent.runtime.tree.get(auth.goal_id).status == "open"
        assert extras["environment_session_state"] == "live"
        assert proc["process_id"] in [p["process_id"] for p in extras["active_environment_resources"]]
        assert not any(s.action.find('"tool": "handoff_to_goal"') >= 0
                       for s in action.session.recorder.read_steps())
        if timing in {"tool", "batch"}:
            assert extras["background_review"]["handoff_through_step"] == 2
            latest = extras["background_review"]["latest_observations"][-1]
            if timing == "batch":
                assert latest["evidence_kind"] == "separate_call_results"
                latest = latest["calls"][0]
            assert "状态已改变" in latest["observation_excerpt"]
        from sn_agent.runtime.goal.model_context import build_goal_context
        stored = orch.observation_store.append(orch.handoff.submit_report(auth.task_id, report, refs, extras=extras))
        assert stored.extras["exchange_id"] == extras["background_review"]["exchange_id"] == 1
        for compact in [False, True]:
            context = json.loads(build_goal_context(orch.goal_agent, stored, compact=compact))
            assert context["observation"]["extras"]["background_review"]["reason"] == reason
    finally:
        await action.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True])
async def test_restart_preserves_unanswered_exchange_until_report_is_processed(setup, structured):
    async def chat(messages, **kwargs):
        return response("consult", "旧检查结果", {
            "reason": "completion", "evidence_refs": ["step:1"],
        } if structured else None)

    observer, session, orch, _ = await setup(chat)
    auth = orch.handoff.active_authorization
    await record(observer, session, 1)
    await observer._task
    first_notice = observer.completion_guard()  # Delivered but not yet answered.
    assert "交流 #1" in first_notice
    await observer.start(auth)
    assert observer.completion_guard() == first_notice
    report = orch.handoff.submit_report(auth.task_id, "已回应", ())
    assert report.extras["exchange_id"] == 1
    next_task = orch.handoff.authorize(auth.goal_id, "继续核对")
    await observer.start(next_task)
    assert observer.completion_guard() is None
    assert orch.handoff.communications.get(1)["status"] == "redispatched"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["message", "consult"])
async def test_real_runner_delivers_background_reply_and_preserves_existing_consultation(
    tmp_path, monkeypatch, mode,
):
    from sn_agent.tools.base import Tool

    executed, requests, provider_instances = [], [], []
    entered, release = asyncio.Event(), asyncio.Event()

    class Probe(Tool):
        name = "probe"
        description = "Observe a simulated environment."
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            executed.append("probe")
            return "需要先补齐资格才能进入"

    async def action_chat(*, messages, **kwargs):
        requests.append(messages)
        turn = len(requests)
        if turn == 1:
            name, args = "probe", {}
        elif turn == 2:
            await asyncio.wait_for(entered.wait(), 1)
            release.set()
            await asyncio.wait_for(action._observer._task, 1)
            # Goal responds after model-context preparation but before dispatch.
            name, args = "probe", {}
        else:
            assert "资格" in json.dumps(messages, ensure_ascii=False)
            assert "GOAL 后台观察" in json.dumps(messages, ensure_ascii=False)
            if mode == "consult" and turn == 3:
                # A natural-language final also cannot bypass the consult request.
                return LLMResponse(content="继续操作即可。")
            name, args = "consult_goal", {"request": "确认了资格前置条件，我建议先完成资格工作。"}
        return LLMResponse(content="", tool_calls=[ToolCallRequest(
            id=f"call-{turn}", name=name, arguments=args,
        )])

    async def goal_chat(messages, **kwargs):
        entered.set()
        await release.wait()
        return response(mode, "资格是新的前置条件，请交流执行方案。")

    action_provider = SimpleNamespace(chat_with_retry=action_chat, aclose=AsyncMock())
    goal_provider = SimpleNamespace(chat_stream_with_retry=goal_chat, aclose=AsyncMock())

    def make_provider(config):
        provider = action_provider if not provider_instances else goal_provider
        provider_instances.append(provider)
        return provider

    monkeypatch.setattr(factory, "make_provider", make_provider)
    monkeypatch.chdir(tmp_path)
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    orch, action = await GoalActionOrchestrator.create_live(
        "进入目的地", environment_tool_names={"probe"}, config=config, session_id="observer",
    )
    action.session.registry.register(Probe())
    try:
        auth = await orch.start("开始", initial_subgoals=["找到入口"])
        report, _, extras = await asyncio.wait_for(action.execute(auth), 5)
        assert "working_memory" not in extras
        assert "资格前置条件" in report
        assert extras["report_kind"] == "consultation"
        assert executed == ["probe"] * (1 if mode == "consult" else 2)
        assert orch.handoff.active_authorization == auth
        assert action._observer._task is None
        assert len(provider_instances) == 2
        stored_report = orch.handoff.submit_report(auth.task_id, report, (), extras=extras)
        exchange_id = 1 if mode == "consult" else 2
        assert stored_report.extras["exchange_id"] == exchange_id
        next_task = orch.handoff.authorize(auth.goal_id, "继续核验", goal_advisory="讨论已处理，请核验")
        context = call_context(action.session.recorder.max_step_number() + 1)
        action.review.dispatch(next_task)
        await action.review.before_iteration(context)
        lease = json.loads(context.context_items["action.current_goal"].content.split("\n", 1)[1])
        assert "communications" not in lease
        assert f"交流 #{exchange_id}" in context.context_items["action.goal_advisory"].content
        if mode == "consult":
            rejected = [row for row in action.session.recorder.read_steps()
                        if any(event.get("status") == "rejected" for event in row.tool_events)]
            assert rejected and "交流 #1" in rejected[0].environment_response
        history = discussion_history(action.session.run_dir, auth.goal_id)["recent_exchanges"]
        assert history[0]["initiator"] == "goal"
        assert len(history) == 1
        goal_provider.aclose.assert_not_awaited()
        action_provider.aclose.assert_not_awaited()
    finally:
        await action.close()
    goal_provider.aclose.assert_awaited_once()
    action_provider.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_context_notice_carries_structured_correction_and_observation_age(setup):
    async def chat(messages, **kwargs):
        return response("consult", "旧记录不能作为当前状态的证据", issue_fingerprint="stale_source")
    observer, session, orch, _ = await setup(chat)
    await record(observer, session, 10)
    await observer._task
    await record(observer, session, 25)
    context = call_context(26)
    await observer.before_iteration(context)
    item = context.context_items["goal_trajectory_notice"]
    metadata = item.metadata["sort_guidance"]
    assert metadata["task_id"] == orch.handoff.active_authorization.task_id
    assert metadata["issue"] == "stale_source" and metadata["mode"] == "consult"
    assert metadata["observed_step"] == 10 and metadata["received_step"] == 26
    assert "coverage ends at step:10; received for step:26" in item.content
    assert "立即单独调用 consult_goal" in item.content
    await record(observer, session, 27)
    later = call_context(28)
    await observer.before_iteration(later)
    assert later.context_items["goal_trajectory_notice"].metadata["sort_guidance"] == metadata


@pytest.mark.asyncio
async def test_observer_runs_every_interval_or_on_a_ledger_event(setup):
    """每 8 步观察一次；判据刚达成或同一失败重复时立即观察，每个事件只触发一次。"""
    chat = AsyncMock(return_value=response())
    observer, session, _, _ = await setup(chat)
    interval = observer.OBSERVE_INTERVAL_STEPS

    await record(observer, session, 1)  # first step of a lease
    await observer._task
    for step in range(2, 1 + interval):
        await record(observer, session, step)
    assert chat.await_count == 1
    await record(observer, session, 1 + interval)
    await observer._task
    assert chat.await_count == 2

    ledger = session.run_dir / "ledger.json"
    ledger.write_text(json.dumps({"readings": {}, "failures": [{"id": "X1", "count": 2, "last_step": 10}]}))
    await record(observer, session, 2 + interval)
    await observer._task
    assert chat.await_count == 3
    await record(observer, session, 3 + interval)  # the same repeat does not fire again
    assert observer._task.done() and chat.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("reason,expected", [
    ("completion", "当前目标已有完成证据（step:1）"),
    ("condition_lost", "必要执行条件已确认失效（step:1）"),
    ("prerequisite_unmet", "新前置条件已确认但尚未满足（step:1）"),
])
async def test_silent_review_request_without_message_is_completed_not_discarded(setup, reason, expected):
    """真实 run 里模型按提示给出「silent + 空留言 + 完成请求」，曾被整条丢弃 10 次；现在补留言放行。"""
    chat = AsyncMock(return_value=response("silent", "", {"reason": reason, "evidence_refs": ["step:1"]}))
    observer, session, orch, _ = await setup(chat)
    await record(observer, session, 1)
    await observer._task
    with pytest.raises(ActionRejected) as rejected:
        await observer.before_execute_tools(call_context(2))
    assert expected in str(rejected.value)
    request = observer.take_review_request()
    assert request["reason"] == reason
    assert request["message"].startswith(expected)
    journal = (session.run_dir / "goal_reflections.jsonl").read_text(encoding="utf-8")
    assert "progress_error" not in journal


@pytest.mark.asyncio
async def test_review_request_citing_future_step_is_still_rejected(setup):
    chat = AsyncMock(return_value=response("silent", "", {"reason": "completion", "evidence_refs": ["step:9"]}))
    observer, session, orch, _ = await setup(chat)
    await record(observer, session, 1)
    await observer._task
    assert observer.take_review_request() is None
    journal = (session.run_dir / "goal_reflections.jsonl").read_text(encoding="utf-8")
    assert "progress_error" in journal


def test_long_running_goal_requests_a_stalled_review():
    observer = GoalTrajectoryObserver()
    silent = json.loads(response().content)
    reply = _ProgressReply.model_validate(silent)
    assert observer._with_stall_request(reply, GoalTrajectoryObserver.STALL_STEPS - 1) is reply
    stalled = observer._with_stall_request(reply, GoalTrajectoryObserver.STALL_STEPS)
    assert stalled.mode == "consult" and stalled.review_request.reason == "stalled"
    assert stalled.review_request.evidence_refs == ["step:1", f"step:{GoalTrajectoryObserver.STALL_STEPS}"]
    assert observer._with_stall_request(reply, GoalTrajectoryObserver.STALL_STEPS + 1) is reply  # clock restarted


def test_stalled_notice_counts_repeated_stalls_of_the_same_goal():
    observer = GoalTrajectoryObserver()
    reply = _ProgressReply.model_validate(json.loads(response().content))
    first = observer._with_stall_request(reply, GoalTrajectoryObserver.STALL_STEPS)
    second = observer._with_stall_request(reply, GoalTrajectoryObserver.STALL_STEPS * 2)
    assert "第 1 次停滞" in first.message and "第 2 次停滞" in second.message
    assert "next_goal_id" in second.message and "至少两条性质不同的路线" in second.message


def test_stall_count_follows_the_goal_lineage_and_resets_on_another_branch():
    chains = {  # splitting a stalled goal gives the child a new id; a sibling branch is a fresh start
        "g3": ["g0", "g3"], "g4": ["g0", "g3", "g4"], "g9": ["g0", "g9"],
    }
    tree = SimpleNamespace(active_chain=lambda goal_id: [SimpleNamespace(goal_id=g) for g in chains[goal_id]])
    observer = GoalTrajectoryObserver()
    observer.goal = SimpleNamespace(runtime=SimpleNamespace(tree=tree))
    reply = _ProgressReply.model_validate(json.loads(response().content))

    def stall(goal_id, step):
        observer._stall_goal_id, observer._stall_since = goal_id, step - GoalTrajectoryObserver.STALL_STEPS
        return observer._with_stall_request(reply, step).message

    assert "第 1 次停滞" in stall("g3", 100)
    observer._stall_goal_id = None
    assert observer._descends_from_streak_goal("g4")  # child of the stalled goal keeps the count
    assert "第 2 次停滞" in stall("g4", 200)
    assert observer._descends_from_streak_goal("g4") is False  # the same goal is not a descendant of itself
    assert not observer._descends_from_streak_goal("g9")  # another branch starts over


def test_stalled_notice_asks_for_an_action_route_not_only_more_lookups():
    observer = GoalTrajectoryObserver()
    reply = _ProgressReply.model_validate(json.loads(response().content))
    message = observer._with_stall_request(reply, GoalTrajectoryObserver.STALL_STEPS).message
    assert "改变世界状态" in message and "查明" in message


def sent_messages(call):
    return call.args[0] if call.args else call.kwargs["messages"]


def write_ledger_facts(run_dir, *texts, start=1):
    facts = [{"id": f"F{start + i}", "text": text, "scope": "global", "status": "verified",
              "confirmed_step": start + i, "evidence_refs": [f"step:{start + i}"]} for i, text in enumerate(texts)]
    path = run_dir / "ledger.json"
    old = json.loads(path.read_text(encoding="utf-8"))["facts"] if path.exists() else []
    path.write_text(json.dumps({"facts": old + facts}, ensure_ascii=False), encoding="utf-8")


def pin_response(pin=(), unpin=()):
    return LLMResponse(content=json.dumps(
        {"mode": "silent", "message": "", "pin": list(pin), "unpin": list(unpin)}, ensure_ascii=False))


@pytest.mark.asyncio
async def test_observer_selects_ledger_facts_instead_of_writing_its_own(setup):
    replies = [pin_response(["F1", "F99", "不是编号"]), pin_response()]
    chat = AsyncMock(side_effect=lambda *a, **k: replies.pop(0))
    observer, session, orch, _ = await setup(chat)
    write_ledger_facts(session.run_dir, "ask butong about quest：周不通给出任务", "help closed：四项评价到宗师后晋级")
    await record(observer, session, 1)
    await observer._task

    saved = json.loads((session.run_dir / "observer_pins.json").read_text(encoding="utf-8"))
    goal_id = orch.handoff.active_authorization.goal_id
    assert saved["goals"][goal_id] == {"pins": ["F1"], "screened": [1, 2]}
    assert '"pins_applied"' in (session.run_dir / "goal_reflections.jsonl").read_text(encoding="utf-8")

    write_ledger_facts(session.run_dir, "新整理出的事实", start=3)
    for step in range(2, 2 + GoalTrajectoryObserver.OBSERVE_INTERVAL_STEPS):
        await record(observer, session, step)
        if observer._task is not None:
            await observer._task
    first, second = chat.call_args_list[0], chat.call_args_list[1]
    system, user = (m["content"] for m in sent_messages(first))
    first_ctx = json.loads(user)
    assert "ledger_pins 是账本里已验证的事实" in system and "notes 是你自己的便签" not in system
    assert "ledger_facts" not in first_ctx and "observer_notes" not in first_ctx
    assert [c["id"] for c in first_ctx["ledger_pins"]["candidates"]] == ["F1", "F2"]
    later = json.loads(sent_messages(second)[1]["content"])["ledger_pins"]
    assert [f["text"] for f in later["pinned"]] == ["ask butong about quest：周不通给出任务"]  # verbatim from the ledger
    assert [c["id"] for c in later["candidates"]] == ["F3"]  # only what is new since the last screening


@pytest.mark.asyncio
async def test_new_lease_drops_pins_of_a_finished_goal(setup):
    chat = AsyncMock(return_value=pin_response(["F1"]))
    observer, session, orch, _ = await setup(chat, goals=["找到入口", "进入内部"])
    write_ledger_facts(session.run_dir, "旧目标有用的事实")
    await record(observer, session, 1)
    await observer._task
    done = orch.handoff.active_authorization.goal_id
    assert json.loads((session.run_dir / "observer_pins.json").read_text(encoding="utf-8"))["goals"][done]["pins"] == ["F1"]
    orch.goal_agent.runtime.tree.complete(done, "已完成")

    await observer.start(orch.handoff.active_authorization)  # the next lease prunes finished goals
    assert json.loads((session.run_dir / "observer_pins.json").read_text(encoding="utf-8"))["goals"] == {}
