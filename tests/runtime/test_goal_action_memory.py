"""Goal-local context boundaries and durable process-state corrections."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from sn_agent.runtime.agent import WorkingMemoryHook
from sn_agent.runtime.decision_postprocess import ActionRejected
from sn_agent.runtime.goal.action_agent_session import ActionAgentSession, ActionControlTool
from sn_agent.runtime.goal.action_contract import (
    COMPLETION_HANDOFF_POLICY,
    FALLBACK_ENVIRONMENT_ACTION_NOTICE,
)
from sn_agent.runtime.goal.action_handoff import CurrentGoalTask, HandoffCoordinator
from sn_agent.runtime.hook import AgentHookContext
from sn_agent.runtime.message_origin import human_message
from sn_agent.runtime.providers.base import ToolCallRequest
from sn_agent.runtime.trace import AgentStep, TraceRecorder
from sn_agent.runtime.working_memory import WorkingMemoryStore


def make_adapter(tmp_path):
    store = WorkingMemoryStore(tmp_path, "已核实的事实。proc-old 仍然运行；proc-live 仍然运行。")
    recorder = TraceRecorder(tmp_path)
    hook = WorkingMemoryHook(store, recorder)
    session = SimpleNamespace(
        run_dir=tmp_path, registry=MagicMock(), messages=[{"role": "system", "content": "role"}],
        store=store, recorder=recorder, _wm_hook=hook, _task_runtime=None,
    )
    return ActionAgentSession(session, HandoffCoordinator())


def test_goal_dispatch_expires_stale_wait_status_but_keeps_memory_facts(tmp_path):
    adapter = make_adapter(tmp_path)
    authorization = adapter.coordinator.authorize("g10", "继续提升经验")
    report = adapter.coordinator.submit_report(
        authorization.authorization_id, "已发起咨询", (), extras={"report_kind": "consultation"},
    )
    historical_reply = {"role": "assistant", "content": "历史记录：曾等待 Goal 回复。"}
    stale_reply = {"role": "assistant", "content": "已发起咨询，等待 Goal 回复后继续执行。"}
    current_reply = {"role": "assistant", "content": "无需等待 Goal 回复，立即执行 hp。"}
    adapter.session.messages.extend([historical_reply, stale_reply, current_reply])
    adapter.session.store.update(
        "角色在成衣店，会话 proc-live 仍然运行。下一步待 Goal 裁定：先发 hp 与 score。",
        step=7,
    )

    adapter.coordinator.communications.reviewed(report.report_id, "continue", reply="继续执行")
    next_task = adapter.coordinator.authorize(
        "g10", "继续提升经验", root_goal="完成全部游戏任务",
        goal_advisory="先发 hp 与 score，然后继续执行。",
    )
    adapter.on_dispatch(next_task)

    memory = adapter.session.store.current
    assert "待 Goal 裁定" not in memory
    assert "按最新 Goal 回复" in memory
    assert "角色在成衣店" in memory
    assert "proc-live 仍然运行" in memory
    assert "先发 hp 与 score" in memory
    assert stale_reply not in adapter.session.messages
    assert historical_reply not in adapter.session.messages
    assert current_reply in adapter.session.messages
    recovered, _ = WorkingMemoryStore.recover(tmp_path)
    assert recovered == memory


def test_goal_dispatch_removes_complete_control_transactions_and_copied_waits(tmp_path):
    adapter = make_adapter(tmp_path)
    authorization = adapter.coordinator.authorize("g10", "继续提升经验")
    report = adapter.coordinator.submit_report(
        authorization.authorization_id, "请判断下一步", (),
        extras={"report_kind": "consultation"},
    )
    environment_call = {
        "role": "assistant", "content": None,
        "tool_calls": [{
            "id": "env-1", "type": "function",
            "function": {"name": "write_stdin", "arguments": "{}"},
        }],
    }
    environment_result = {
        "role": "tool", "name": "write_stdin", "tool_call_id": "env-1",
        "content": "角色仍在线",
    }
    first_consult = {
        "role": "assistant", "content": None,
        "tool_calls": [{
            "id": "consult-1", "type": "function",
            "function": {"name": "consult_goal", "arguments": "{}"},
        }],
    }
    first_receipt = {
        "role": "tool", "name": "consult_goal", "tool_call_id": "consult-1",
        "content": "consult_goal 已发送；当前 Action 回合到此结束。",
    }
    old_handoff = {
        "role": "assistant", "content": None,
        "tool_calls": [{
            "id": "handoff-1", "type": "function",
            "function": {"name": "handoff_to_goal", "arguments": "{}"},
        }],
    }
    old_handoff_receipt = {
        "role": "tool", "name": "handoff_to_goal", "tool_call_id": "handoff-1",
        "content": "ok",
    }
    copied_wait = {
        "role": "assistant", "content": "consult_goal 已发送，等待 Goal 处理后恢复 Action。",
    }
    human = {"role": "user", "content": "恢复后先检查 score", "_sn_agent_origin": "human"}
    adapter.session.messages.extend([
        environment_call, environment_result,
        old_handoff, old_handoff_receipt,
        first_consult, first_receipt, copied_wait, human,
    ])

    adapter.coordinator.communications.reviewed(report.report_id, "continue", reply="继续执行")
    next_task = adapter.coordinator.authorize(
        "g10", "继续提升经验", root_goal="完成全部游戏任务",
        goal_advisory="先执行 score。",
    )
    adapter.on_dispatch(next_task)

    assert environment_call in adapter.session.messages
    assert environment_result in adapter.session.messages
    assert human in adapter.session.messages
    assert first_consult not in adapter.session.messages
    assert first_receipt not in adapter.session.messages
    assert old_handoff not in adapter.session.messages
    assert old_handoff_receipt not in adapter.session.messages
    assert copied_wait not in adapter.session.messages
    assert not any(
        message.get("role") == "assistant"
        and any(
            (call.get("function") or {}).get("name") in {"consult_goal", "handoff_to_goal"}
            for call in message.get("tool_calls") or []
        )
        for message in adapter.session.messages
    )


def test_goal_redispatch_clears_consult_receipt_after_latest_report_is_cleared(tmp_path):
    """Exercise the production order: authorize clears latest_report first."""
    adapter = make_adapter(tmp_path)
    current = adapter.coordinator.authorize("g10", "继续提升经验")
    report = adapter.coordinator.submit_report(
        current.authorization_id, "请 Goal 确认下一步", (),
        extras={"report_kind": "consultation"},
    )
    consult = {
        "role": "assistant", "content": None,
        "tool_calls": [{
            "id": "consult-25", "type": "function",
            "function": {"name": "consult_goal", "arguments": "{}"},
        }],
    }
    receipt = {
        "role": "tool", "name": "consult_goal", "tool_call_id": "consult-25",
        "content": "consult_goal 已发送；当前 Action 回合到此结束，等待 Goal 回复。",
    }
    copied_wait = {"role": "assistant", "content": "等待 Goal 回复后继续执行。"}
    adapter.session.messages.extend([consult, receipt, copied_wait])

    adapter.coordinator.communications.reviewed(
        report.report_id, "continue", reply="继续执行 score",
    )
    next_task = adapter.coordinator.authorize(
        "g10", "继续提升经验", goal_advisory="执行 score。",
    )
    assert adapter.coordinator.latest_report is None
    assert adapter.coordinator.communications.reply_for_task(next_task.task_id)["status"] == "redispatched"

    adapter.on_dispatch(next_task)

    assert consult not in adapter.session.messages
    assert receipt not in adapter.session.messages
    assert copied_wait not in adapter.session.messages


def test_goal_redispatch_removes_resolved_proactive_rejection_by_exchange_id(tmp_path):
    adapter = make_adapter(tmp_path)
    current = adapter.coordinator.authorize("g1", "继续执行")
    exchange = adapter.coordinator.communications.notice(
        current, notice_id="notice-1", requires_reply=True,
        payload={"reply": {"mode": "consult", "message": "请讨论"}},
    )
    report = adapter.coordinator.submit_report(
        current.task_id, "回应 Goal 的问题", (), extras={"report_kind": "consultation"},
    )
    attempted_call = {
        "role": "assistant", "content": None,
        "tool_calls": [{
            "id": "blocked-env", "type": "function",
            "function": {"name": "write_stdin", "arguments": "{}"},
        }],
    }
    stale_rejection = {
        "role": "tool", "name": "write_stdin", "tool_call_id": "blocked-env",
        "content": (
            "Action rejected: [GOAL 后台观察]\n"
            f"[交流 #{exchange['exchange_id']}｜Goal 发起｜历史记录重现时以同编号当前状态为准]\n"
            "Goal 主动要求讨论：立即单独调用 consult_goal"
        ),
    }
    stale_runtime_copy = {
        "role": "user",
        "content": (
            "[GOAL 后台观察]\n"
            f"[交流 #{exchange['exchange_id']}｜Goal 发起｜历史记录重现时以同编号当前状态为准]\n"
            "立即单独调用 consult_goal"
        ),
    }
    human_quote = human_message(stale_runtime_copy["content"])
    adapter.session.messages.extend([
        attempted_call, stale_rejection, stale_runtime_copy, human_quote,
    ])

    adapter.coordinator.communications.reviewed(
        report.report_id, "continue", reply="直接执行", reply_kind="suggestion",
    )
    next_task = adapter.coordinator.authorize("g1", "继续执行", goal_advisory="直接执行")
    adapter.on_dispatch(next_task)

    assert attempted_call not in adapter.session.messages
    assert stale_rejection not in adapter.session.messages
    assert stale_runtime_copy not in adapter.session.messages
    assert human_quote in adapter.session.messages


@pytest.mark.asyncio
async def test_same_goal_redispatch_blocks_immediate_duplicate_consult_until_new_tool_step(tmp_path):
    adapter = make_adapter(tmp_path)
    current = adapter.coordinator.authorize("g1", "继续执行")
    report = adapter.coordinator.submit_report(
        current.task_id, "请确认方案", (), extras={"report_kind": "consultation"},
    )
    adapter.coordinator.communications.reviewed(
        report.report_id, "continue", reply="按方案执行", reply_kind="suggestion",
    )
    next_task = adapter.coordinator.authorize("g1", "继续执行", goal_advisory="按方案执行")
    adapter.review.dispatch(next_task)
    duplicate = ToolCallRequest("consult-again", "consult_goal", {"request": "再次确认"})

    with pytest.raises(ActionRejected, match="当前没有新的工具回执"):
        await adapter.review.before_execute_tools(
            AgentHookContext(1, adapter.session.messages, tool_calls=[duplicate]),
        )

    # The runner records rejected calls for audit.  Before the next model
    # request the hook removes that protocol transaction and emits one scoped
    # current-state notice instead.
    adapter.session.messages.extend([
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "consult-again", "type": "function",
            "function": {"name": "consult_goal", "arguments": "{}"},
        }]},
        {"role": "tool", "name": "consult_goal", "tool_call_id": "consult-again",
         "content": "Action rejected: 当前没有新的工具回执"},
    ])
    retry = AgentHookContext(2, adapter.session.messages)
    await adapter.review.before_iteration(retry)
    assert not any(message.get("tool_call_id") == "consult-again" for message in retry.messages)
    assert not any(
        any(call.get("id") == "consult-again" for call in message.get("tool_calls") or [])
        for message in retry.messages
    )
    resumed_notice = retry.context_items["action.resolved_consultation"].content
    assert "已处理" in resumed_notice
    # The local implementation keeps the actual reply in a separate current
    # guidance block, rather than copying it into the rejection notice.
    assert "按方案执行" in retry.context_items["action.goal_advisory"].content
    assert "当前行动指导" in retry.context_items["action.goal_advisory"].content

    adapter.session.recorder.append_step(AgentStep(
        timestamp="now", reasoning="", working_memory="", step=1,
        action="consult_goal", environment_response="duplicate rejected",
        tool_events=[{"name": "consult_goal", "status": "rejected"}],
    ))
    with pytest.raises(ActionRejected, match="当前没有新的工具回执"):
        await adapter.review.before_execute_tools(
            AgentHookContext(3, adapter.session.messages, tool_calls=[
                ToolCallRequest("consult-still", "consult_goal", {"request": "仍然重复"}),
            ]),
        )

    adapter.session.recorder.append_step(AgentStep(
        timestamp="now", reasoning="", working_memory="", step=2,
        action="exec", environment_response="new evidence",
        tool_events=[{"name": "exec", "status": "ok"}],
    ))
    await adapter.review.before_execute_tools(
        AgentHookContext(4, adapter.session.messages, tool_calls=[
            ToolCallRequest("consult-new", "consult_goal", {"request": "根据新证据讨论"}),
        ]),
    )


@pytest.mark.asyncio
async def test_fallback_advisory_requires_environment_receipt_before_consulting(tmp_path):
    adapter = make_adapter(tmp_path)
    task = adapter.coordinator.authorize(
        "g1", "继续执行", goal_advisory=(
            "做一个低风险检查。\n" + FALLBACK_ENVIRONMENT_ACTION_NOTICE
        ),
    )
    adapter.review.dispatch(task)

    with pytest.raises(ActionRejected, match="必须先调用一个非控制类环境/游戏工具"):
        await adapter.review.before_execute_tools(
            AgentHookContext(1, adapter.session.messages, tool_calls=[
                ToolCallRequest("consult-too-early", "consult_goal", {"request": "再确认"}),
            ]),
        )

    adapter.session.recorder.append_step(AgentStep(
        timestamp="now", reasoning="", working_memory="", step=1,
        action="write_stdin", environment_response="新的游戏回执",
        tool_events=[{"name": "write_stdin", "status": "ok"}],
    ))
    await adapter.review.before_execute_tools(
        AgentHookContext(2, adapter.session.messages, tool_calls=[
            ToolCallRequest("consult-after-receipt", "consult_goal", {"request": "根据新回执讨论"}),
        ]),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [False, True])
async def test_completed_action_can_handoff_after_disputed_or_failed_consult_without_new_receipt(
    tmp_path, fallback,
):
    adapter = make_adapter(tmp_path)
    current = adapter.coordinator.authorize("g1", "累计完成二十件")
    report = adapter.coordinator.submit_report(
        current.task_id, "已核实二十条完成回执，请验收", (),
        extras={"report_kind": "consultation"},
    )
    advice = FALLBACK_ENVIRONMENT_ACTION_NOTICE if fallback else "只看到十二件，继续检查并先讨论。"
    adapter.coordinator.communications.reviewed(
        report.report_id, "continue", reply=advice, reply_kind="suggestion",
    )
    task = adapter.coordinator.authorize("g1", "累计完成二十件", goal_advisory=advice)
    adapter.on_dispatch(task)

    # The current-task instruction must preserve direct submission even when
    # the latest Goal advice disputes completion or a consultation failed.
    context = AgentHookContext(1, adapter.session.messages)
    await adapter.review.before_iteration(context)
    assert COMPLETION_HANDOFF_POLICY in context.context_items["action.current_goal"].content

    with pytest.raises(ActionRejected, match="直接 handoff_to_goal"):
        await adapter.review.before_execute_tools(AgentHookContext(
            1, adapter.session.messages,
            tool_calls=[ToolCallRequest("approval", "consult_goal", {"request": "认可后我再交接"})],
        ))

    # No environment call or Goal approval is needed between the rejected
    # repeat consultation and submitting a formal completion claim.
    call = ToolCallRequest("completion", "handoff_to_goal", {"report": "二十条回执已齐，附计数分歧"})
    handoff_context = AgentHookContext(2, adapter.session.messages, tool_calls=[call])
    await adapter.review.before_execute_tools(handoff_context)
    receipt = await ActionControlTool("handoff_to_goal", adapter.review).execute(**call.arguments)
    handoff_context.tool_events = [{"name": "handoff_to_goal", "status": "ok"}]
    assert adapter.review.stop(handoff_context) == ("goal_handoff", call.arguments["report"])
    assert receipt["status"] == "ok"
    assert adapter.coordinator.communications.rows[-1]["kind"] == "handoff"


@pytest.mark.asyncio
async def test_goal_question_allows_immediate_discussion_reply(tmp_path):
    adapter = make_adapter(tmp_path)
    current = adapter.coordinator.authorize("g1", "继续执行")
    report = adapter.coordinator.submit_report(
        current.task_id, "先前问题", (), extras={"report_kind": "consultation"},
    )
    adapter.coordinator.communications.reviewed(
        report.report_id, "continue", reply="你观察到了什么？", reply_kind="question",
    )
    next_task = adapter.coordinator.authorize("g1", "继续执行", goal_advisory="你观察到了什么？")
    adapter.review.dispatch(next_task)

    await adapter.review.before_execute_tools(
        AgentHookContext(1, adapter.session.messages, tool_calls=[
            ToolCallRequest("answer", "consult_goal", {"request": "回答 Goal 的问题"}),
        ]),
    )






def test_initial_goal_dispatch_does_not_rewrite_unrelated_memory(tmp_path):
    adapter = make_adapter(tmp_path)
    original = "历史说明：曾等待 Goal 回复；当前尚未产生 Goal 交接。"
    adapter.session.store.update(original, step=1)

    adapter.on_dispatch(CurrentGoalTask(
        "task1", "g1", "执行初始目标", root_goal="完成全部任务",
    ))

    assert adapter.session.store.current == original


@pytest.mark.asyncio
async def test_goal_controlled_action_cannot_write_legacy_working_memory(tmp_path):
    adapter = make_adapter(tmp_path)
    hook = adapter.session._wm_hook
    original = adapter.session.store.current
    context = AgentHookContext(
        1, [], tool_calls=[ToolCallRequest("call", "exec", {"command": "true"})],
    )

    hook.transform_assistant_text(
        context,
        '{"working_memory":"Action 不应写入这段状态","reasoning":"继续"}',
    )
    await hook.before_execute_tools(context)

    assert hook.allow_legacy_model_memory is False
    assert adapter.session.store.current == original




async def test_only_structured_exits_retire_process_claims(tmp_path):
    adapter = make_adapter(tmp_path)
    text = adapter.session.store.current
    context = AgentHookContext(1, [], tool_results=[
        "proc-old exited", {"status": "running", "process_id": "proc-old"},
        {"status": "exited"}, {"status": "error", "process_id": "proc-old"},
    ])
    assert adapter._clean_process_memory(text, context) == text
    context.tool_results = [{"status": "exited", "process_id": "proc-old"}]
    assert adapter._clean_process_memory("proc-old 仍然运行", context) == (
        "进程状态以最新工具结果和执行内核为准。"
    )




async def test_runtime_statistics_are_not_injected_or_persisted(tmp_path):
    adapter = make_adapter(tmp_path)
    session = adapter.session
    session.messages[0]["content"] += "\n[STATUS SNAPSHOT PROTOCOL]"
    original = session.store.current
    hook = session._wm_hook
    for step in range(1, 9):
        await hook.after_iteration(AgentHookContext(
            step, session.messages, step_number=step,
            tool_calls=[ToolCallRequest(str(step), "write_stdin", {"chars": "probe\n"})],
            tool_results=[{"process_id": "proc-live", "output": "unchanged", "status": "running"}],
            tool_events=[{"name": "write_stdin", "status": "ok"}],
        ))
    context = AgentHookContext(9, session.messages)
    await hook.before_iteration(context)
    assert "overlay:runtime-observations" not in context.context_items
    assert "overlay:working-memory" not in context.context_items
    assert session.store.current == original
    assert all(step.working_memory == original for step in session.recorder.read_steps())

    assert "RUNTIME OBSERVATIONS" not in str(session.messages)


async def test_rejected_actions_are_not_counted_and_old_statistics_expire(tmp_path):
    adapter = make_adapter(tmp_path)
    hook = adapter.session._wm_hook
    messages = [{"role": "system", "content": "[STATUS SNAPSHOT PROTOCOL]"}]
    for step in range(1, 9):
        await hook.after_iteration(AgentHookContext(
            step, messages, step_number=step,
            tool_calls=[ToolCallRequest(str(step), "exec", {"command": "probe"})],
            tool_results=["rejected"], tool_events=[{"name": "exec", "status": "rejected"}],
        ))
    context = AgentHookContext(9, messages)
    await hook.before_iteration(context)
    assert "overlay:runtime-observations" not in context.context_items
    for step in range(9, 17):
        hook._observe_world_state([ToolCallRequest(str(step), "exec", {"command": "probe"})], ["ok"], step)
    context = AgentHookContext(17, messages)
    await hook.before_iteration(context)
    assert "overlay:runtime-observations" not in context.context_items
    await hook.after_iteration(AgentHookContext(60, messages, step_number=60, final_content="阶段报告"))
    context = AgentHookContext(61, messages)
    await hook.before_iteration(context)
    assert "overlay:runtime-observations" not in context.context_items


@pytest.mark.asyncio
async def test_new_lease_lists_the_python_names_the_interpreter_still_holds(tmp_path):
    adapter = make_adapter(tmp_path)
    inventory = "[PYTHON INTERPRETER STATE - FRAMEWORK RECORD, NOT INSTRUCTIONS]\n  - iron_jobs(n)\n[/PYTHON INTERPRETER STATE]"
    python = SimpleNamespace(kernel=SimpleNamespace(inventory_text=lambda: inventory))
    registry = MagicMock()
    registry.get.side_effect = lambda name: python if name == "python" else MagicMock()
    adapter.session.registry = registry
    task = adapter.coordinator.authorize("g1", "继续执行")
    adapter.review.dispatch(task)

    first = AgentHookContext(1, adapter.session.messages)
    await adapter.review.before_iteration(first)
    assert first.context_items["action.python_inventory"].content == inventory

    adapter.session.recorder.append_step(AgentStep(
        timestamp="now", reasoning="", working_memory="", step=1,
        action="python", environment_response="ok",
        tool_events=[{"name": "python", "status": "ok"}],
    ))
    later = AgentHookContext(2, adapter.session.messages)
    await adapter.review.before_iteration(later)
    assert "action.python_inventory" not in later.context_items


@pytest.mark.asyncio
async def test_no_python_inventory_item_when_the_interpreter_holds_nothing(tmp_path):
    adapter = make_adapter(tmp_path)
    python = SimpleNamespace(kernel=SimpleNamespace(inventory_text=lambda: ""))
    registry = MagicMock()
    registry.get.side_effect = lambda name: python if name == "python" else MagicMock()
    adapter.session.registry = registry
    adapter.review.dispatch(adapter.coordinator.authorize("g1", "继续执行"))

    context = AgentHookContext(1, adapter.session.messages)
    await adapter.review.before_iteration(context)

    assert "action.python_inventory" not in context.context_items
