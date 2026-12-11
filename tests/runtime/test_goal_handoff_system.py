"""Control-plane conformance and real AgentSession regression coverage."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.agent import AgentSession
from sn_agent.runtime.goal.action_agent_session import ActionReviewHook
from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.observation_store import ObservationStore
from sn_agent.runtime.hook import AgentHookContext
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.trace import AgentStep, TraceRecorder


def decision(**kwargs):
    return {"mode": "reflect", "outcome": "continue", "current_goal_status": "needs_more_evidence",
            "reflection": "需要继续获取实际观察", "next_instruction": "确认输出", **kwargs}
















def test_observation_rejects_forged_and_control_only_evidence(tmp_path):
    recorder = TraceRecorder(tmp_path)
    recorder.append_step(AgentStep(timestamp="now", reasoning="r", working_memory="wm", step=1, action="exec", environment_response="actual output"))
    recorder.append_step(AgentStep(timestamp="now", reasoning="r", working_memory="wm", step=2, action="handoff", environment_response="I succeeded",
                                  tool_events=[{"name": "handoff_to_goal", "status": "ok"}]))
    recorder.append_step(AgentStep(timestamp="now", reasoning="r", working_memory="wm", step=3, action="exec", environment_response="error", action_status="error"))
    c = HandoffCoordinator()
    task = c.authorize("g1", "测试")
    report = c.submit_report(task.task_id, "报告", ["step:1", "step:2", "step:3", "step:999", "step:1 junk"])
    store = ObservationStore(tmp_path, recorder)
    observation = store.append(report)
    assert observation.verified_refs == ("step:1",)
    assert store.append(report) is observation
    assert len(store.path.read_text().splitlines()) == 1


def make_review(tmp_path, c):
    session = SimpleNamespace(run_dir=tmp_path, registry=SimpleNamespace(interactive_session_tools=lambda: {"write_stdin"}))
    hook = ActionReviewHook(session, c)
    hook.dispatch(c.active_task)
    return hook


def response(payload):
    return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


def tool(name, **arguments):
    return LLMResponse(content='```json\n{"working_memory":"最新状态","reasoning":"执行当前验证"}\n```',
                       tool_calls=[ToolCallRequest("call-" + name, name, arguments)])


async def create_real_session(tmp_path, monkeypatch, responses, *, max_steps=20, resume=False):
    requests = []
    async def chat_with_retry(*, messages, **kwargs):
        requests.append((messages, kwargs))
        assert responses, "unexpected extra model call"
        return responses.pop(0)
    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    async def chat_stream_with_retry(messages, **kwargs):
        if kwargs.get("caller") == "goal_progress_reply":
            return response({"mode": "silent", "message": ""})
        return await chat_with_retry(messages=messages, **kwargs)
    provider.chat_stream_with_retry = chat_stream_with_retry
    provider.aclose = AsyncMock()
    from sn_agent.runtime.providers import factory
    monkeypatch.setattr(factory, "make_provider", lambda config: provider)
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    session = await AgentSession.create(config=config, session_id="goal-e2e", max_steps=max_steps, resume=resume)
    return session, requests


async def test_completion_handoff_after_failed_consult_reaches_formal_review_without_more_actions(
    tmp_path, monkeypatch,
):
    from sn_agent.runtime.goal.action_contract import COMPLETION_HANDOFF_POLICY

    responses = [
        response({"planning_summary": "核实实际输出", "subgoals": ["确认输出"]}),
        tool("exec", command="echo verified-result"),
        # Recover a legacy Action that consulted for completion approval.
        tool("consult_goal", request="输出已核实完成，是否同意交接？step:1"),
        LLMResponse(content="", finish_reason="length"),
        LLMResponse(content="invalid formal decision", finish_reason="stop"),
        LLMResponse(content="", finish_reason="stop"),
        tool("handoff_to_goal", report="当前目标已满足，提交 step:1 正式验收，无需先批准交接"),
        response(decision(
            outcome="root_completed", current_goal_status="satisfied",
            next_instruction=None, completion_evidence_refs=["step:1"],
            reflection="实际输出已经核实，用户要求已完成",
        )),
    ]
    session, requests = await create_real_session(tmp_path, monkeypatch, responses)
    try:
        result = await session.send("确认实际输出")
        assert result.stop_reason == "goal_completed", result
        assert result.task_outcome == "succeeded"
        assert not responses
        action_requests = [messages for messages, kwargs in requests if kwargs.get("tools")]
        assert len(action_requests) == 3  # Observe, legacy consult, direct handoff.
        resumed = json.dumps(action_requests[-1], ensure_ascii=False)
        assert COMPLETION_HANDOFF_POLICY in resumed
        assert "Goal 连续三次尝试均未返回有效决定" in resumed
        observations = [json.loads(line) for line in
                        (session.run_dir / "observations.jsonl").read_text().splitlines()]
        assert [row["extras"]["report_kind"] for row in observations] == ["consultation", "handoff"]
        assert any(messages for messages, kwargs in requests
                   if kwargs.get("caller") == "goal_reflection")
        handoff = json.loads((session.run_dir / "action_handoff.json").read_text())
        assert handoff["latest_review"]["kind"] == "completed_root"
    finally:
        await session.close()


@pytest.mark.parametrize("fails_again", [False, True])
async def test_generation_failure_honors_one_goal_recovery_then_stops_cycling(tmp_path, monkeypatch, fails_again):
    from tests.runtime.test_output_recovery import loop_text

    def failed():
        return LLMResponse(content=loop_text(), finish_reason="length", usage={"completion_tokens": 8192})

    responses = [
        response({"planning_summary": "先核实输出", "subgoals": ["确认输出"]}),
        tool("exec", command="echo first-evidence"),
        *(failed() for _ in range(4)),
        response(decision(next_goal_id="g1", action_advisory="保留已有结果，核对下一项事实")),
    ]
    if fails_again:
        responses += [*(failed() for _ in range(4)), response(decision(next_goal_id="g1"))]
    else:
        responses += [
            tool("exec", command="echo recovered-evidence"),
            tool("handoff_to_goal", report="已核实完整结果"),
            response(decision(outcome="root_completed", current_goal_status="satisfied",
                              next_instruction=None, reflection="实际输出已经完整核实")),
        ]
    session, requests = await create_real_session(tmp_path, monkeypatch, responses)
    try:
        result = await session.send("确认输出结果")
        assert not responses
        assert result.stop_reason == ("output_recovery_failed" if fails_again else "goal_completed")
        assert result.task_outcome == ("incomplete" if fails_again else "succeeded")
        assert result.usage["completion_tokens"] >= (65536 if fails_again else 32768)
        reviews = [messages for messages, kwargs in requests if kwargs.get("caller") == "goal_reflection"]
        assert "output_recovery_failed" in str(reviews[0])
        assert loop_text() not in str(reviews)
        steps = session.recorder.read_steps()
        assert sum("echo first-evidence" in step.action for step in steps) == 1
        assert sum("echo recovered-evidence" in step.action for step in steps) == (0 if fails_again else 1)
        if fails_again:
            state = json.loads((session.run_dir / "goal_state.json").read_text())
            assert state["tree"]["nodes"][0]["status"] != "completed"
    finally:
        await session.close()


@pytest.mark.parametrize("boundary", ["ask", "budget", "invalid_goal"])
async def test_generation_recovery_respects_goal_and_budget_boundaries(tmp_path, monkeypatch, boundary):
    from tests.runtime.test_output_recovery import loop_text

    responses = [
        response({"planning_summary": "先核实输出", "subgoals": ["确认输出"]}),
        *(LLMResponse(content=loop_text(), finish_reason="length") for _ in range(4)),
    ]
    if boundary == "ask":
        responses.append(response(decision(outcome="ask_user", question="在哪个环境核实？")))
    elif boundary == "budget":
        responses.append(response(decision(next_goal_id="g1")))
    else:
        responses.extend(LLMResponse(content="invalid decision") for _ in range(3))
    session, _ = await create_real_session(
        tmp_path, monkeypatch, responses, max_steps=4 if boundary == "budget" else 20,
    )
    try:
        result = await session.send("确认输出结果")
        assert not responses
        assert result.stop_reason == {
            "ask": "goal_waiting_for_user", "budget": "max_iterations",
            "invalid_goal": "output_recovery_failed",
        }[boundary]
        assert result.task_outcome != "failed"
        assert session._goal_runtime.tree.get("g0").status != "completed"
    finally:
        await session.close()


@pytest.mark.parametrize("transfer", ["consult_goal", "handoff_to_goal"])
async def test_three_failed_goal_replies_return_control_to_action(tmp_path, monkeypatch, transfer):
    responses = [
        response({"planning_summary": "先核实输出", "subgoals": ["确认输出"]}),
        tool("exec", command="echo first-evidence"),
        tool(transfer, **({"request": "讨论下一步"} if transfer == "consult_goal" else {"report": "核实完成"})),
        LLMResponse(content="", finish_reason="length"),
        LLMResponse(content="Error calling LLM: stream interrupted", finish_reason="error"),
        LLMResponse(content="", finish_reason="stop"),
        tool("exec", command="echo autonomous-evidence"),
        tool("consult_goal", request="自主核实了新证据，请继续讨论"),
        response({"mode": "reflect", "outcome": "continue", "current_goal_status": "needs_more_evidence", "next_instruction": "确认输出", "reflection": "证据已充分", "action_advisory": "提交完成证据"}),
        tool("exec", command="echo verified-final-evidence"),
        tool("handoff_to_goal", report="已核实全部结果"),
        response(decision(
            outcome="root_completed",
            current_goal_status="satisfied",
            next_instruction=None,
            reflection="最终输出已确认，用户要求的全部结果已经完成",
        )),
    ]
    session, requests = await create_real_session(tmp_path, monkeypatch, responses)
    try:
        result = await session.send("确认输出结果")
        assert result.stop_reason == "goal_completed", result
        assert not responses
        records = [json.loads(line) for line in (session.run_dir / "goal_reflections.jsonl").read_text().splitlines()]
        expected_fallback = "action_autonomous" if transfer == "consult_goal" else "handoff_recovery"
        fallback = [r for r in records if r.get("outcome") == expected_fallback]
        assert len(fallback) == 1
        assert fallback[0]["exchange_id"] == 1
        assert "三次" in fallback[0]["reflection"]
        assert session._goal_driver.orchestrator.handoff.communications.get(1)["status"] == "framework_resumed"
        action_requests = [messages for messages, kwargs in requests if kwargs.get("tools")]
        resumed_context = json.dumps(action_requests[2], ensure_ascii=False)
        if transfer == "consult_goal":
            assert "现由 Action 自主判断下一步" in resumed_context
        else:
            assert "框架通知：handoff_to_goal 后 Goal 连续三次" in resumed_context
            assert "只可继续当前目标的补证" in resumed_context
        assert session._goal_driver.orchestrator.handoff.active_authorization is None
        assert session._goal_driver.orchestrator.handoff.state.value == "idle"
        assert all(n.status == "completed" for n in session._goal_runtime.tree.all_goals())
    finally:
        await session.close()


async def test_three_failed_handoff_replies_use_verified_existing_next_goal(tmp_path):
    from sn_agent.runtime.goal.goal_agent import InitialGoalPlan
    from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
    from sn_agent.runtime.goal.structured_output import StructuredAttempt, StructuredOutputError
    from sn_agent.runtime.trace import AgentStep

    attempts = tuple(
        StructuredAttempt(index, "stop", "", None, "no valid Goal response")
        for index in range(1, 4)
    )

    async def failed_goal(_goal, _observation):
        raise StructuredOutputError("goal_reflection", attempts)

    async def action(_authorization):
        orchestrator.recorder.append_step(AgentStep(
            step=1,
            timestamp="2026-09-18T00:00:00Z",
            action="exec",
            reasoning="",
            working_memory="",
            environment_response="第一阶段的结果已经由环境确认",
            action_status="success",
        ))
        return "第一阶段完成，正式交接", ("step:1",), {"report_kind": "handoff"}

    orchestrator = GoalActionOrchestrator.for_task(
        "依次完成两个阶段",
        run_dir=tmp_path,
        action_executor=action,
        async_decide=failed_goal,
    )
    await orchestrator.start(
        "依次完成两个阶段",
        initial_subgoals=InitialGoalPlan("按顺序推进", ("完成第一阶段", "完成第二阶段"), "{}"),
    )

    await orchestrator.run_action_turn()

    tree = orchestrator.goal_agent.runtime.tree
    assert tree.get("g1").status == "completed"
    assert tree.get("g1").verification_status == "verified"
    assert orchestrator.latest_review.kind == "dispatch"
    assert orchestrator.handoff.active_authorization.goal_id == "g2"
    assert "确定性故障转移" in orchestrator.latest_review.reflection
    assert "Goal 连续三次" in orchestrator.handoff.active_authorization.goal_advisory


async def test_three_failed_handoff_replies_fall_back_when_next_goal_is_rejected(tmp_path):
    """learn14 diaoyu5: failover picked a goal still waiting on an open sibling and the run crashed."""
    from sn_agent.runtime.goal.goal_agent import InitialGoalPlan
    from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
    from sn_agent.runtime.goal.structured_output import StructuredAttempt, StructuredOutputError
    from sn_agent.runtime.trace import AgentStep

    attempts = tuple(StructuredAttempt(index, "stop", "", None, "invalid") for index in range(1, 4))

    async def failed_goal(_goal, _observation):
        raise StructuredOutputError("goal_reflection", attempts)

    async def action(_authorization):
        orchestrator.recorder.append_step(AgentStep(
            step=1, timestamp="2026-11-16T00:00:00Z", action="exec", reasoning="", working_memory="",
            environment_response="第一阶段的结果已经由环境确认", action_status="success",
        ))
        return "第一阶段完成，正式交接", ("step:1",), {"report_kind": "handoff"}

    orchestrator = GoalActionOrchestrator.for_task(
        "依次完成两个阶段", run_dir=tmp_path, action_executor=action, async_decide=failed_goal,
    )
    await orchestrator.start(
        "依次完成两个阶段",
        initial_subgoals=InitialGoalPlan("按顺序推进", ("完成第一阶段", "完成第二阶段"), "{}"),
    )

    def rejected(*_args, **_kwargs):
        raise ValueError("next goal still waits on an open prerequisite")

    orchestrator.goal_agent.receive_observation = rejected
    await orchestrator.run_action_turn()

    assert orchestrator.latest_review.kind == "handoff_recovery"
    assert orchestrator.goal_agent.runtime.tree.get("g1").status != "completed"
    assert orchestrator.handoff.active_authorization.goal_id == "g1"


async def test_three_failed_handoff_replies_do_not_advance_without_verified_evidence(tmp_path):
    from sn_agent.runtime.goal.goal_agent import InitialGoalPlan
    from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
    from sn_agent.runtime.goal.structured_output import StructuredAttempt, StructuredOutputError

    attempts = tuple(
        StructuredAttempt(index, "stop", "", None, "no valid Goal response")
        for index in range(1, 4)
    )

    async def failed_goal(_goal, _observation):
        raise StructuredOutputError("goal_reflection", attempts)

    async def action(_authorization):
        return "只有完成声明，没有原始回执", (), {"report_kind": "handoff"}

    orchestrator = GoalActionOrchestrator.for_task(
        "依次完成两个阶段",
        run_dir=tmp_path,
        action_executor=action,
        async_decide=failed_goal,
    )
    await orchestrator.start(
        "依次完成两个阶段",
        initial_subgoals=InitialGoalPlan("按顺序推进", ("完成第一阶段", "完成第二阶段"), "{}"),
    )

    await orchestrator.run_action_turn()

    tree = orchestrator.goal_agent.runtime.tree
    assert tree.get("g1").status == "open"
    assert tree.get("g2").status == "open"
    assert orchestrator.latest_review.kind == "handoff_recovery"
    assert orchestrator.handoff.active_authorization.goal_id == "g1"
    assert "只可继续当前目标的补证" in orchestrator.handoff.active_authorization.goal_failure_notice
    assert "不得开始任何后续阶段" in orchestrator.handoff.active_authorization.goal_failure_notice


@pytest.mark.parametrize("separate_goal", [False, True])
@pytest.mark.parametrize("unbounded", [False, True])
async def test_real_executor_two_goals_and_consultation(tmp_path, monkeypatch, separate_goal, unbounded):
    responses = [
        response({"planning_summary": "先核实输出", "subgoals": ["确认输出", "不应预建"]}),
        tool("exec", command="echo observed-first"),
        tool("consult_goal", request="需要建议"),
        response({"mode": "reflect", "outcome": "continue", "current_goal_status": "needs_more_evidence", "next_instruction": "确认输出", "reflection": "继续确认", "action_advisory": "按已有输出验证"}),
        tool("exec", command="echo observed-again"),
        tool("handoff_to_goal", report="第一阶段完成；没有失败"),
        response(decision(outcome="completed", current_goal_status="satisfied", new_subgoals=[{
            "description": "确认最终输出", "parent_id": "g0", "relation": "follows", "local_id": "next",
            "goal_type": "current"}])),
        tool("exec", command="echo observed-final"),
        tool("handoff_to_goal", report="最终输出已确认"),
        response(decision(
            outcome="root_completed",
            current_goal_status="satisfied",
            next_instruction=None,
            reflection="最终输出已确认，用户要求的全部结果已经完成",
        )),
    ]
    session, requests = await create_real_session(tmp_path, monkeypatch, responses)
    if unbounded:
        session._max_steps = None
        session.config.agents.defaults.max_tool_iterations = None
    if separate_goal:
        from sn_agent.runtime.providers import factory
        session.config.agents.goal.llm.model = "goal-only-model"
        session.config.agents.goal.llm.provider = "custom"
        goal_provider = SimpleNamespace(
            chat_stream_with_retry=session._provider.chat_stream_with_retry, aclose=AsyncMock(),
        )
        monkeypatch.setattr(factory, "make_provider", lambda config: goal_provider)
    try:
        result = await session.send("确认实际输出的全部结果")
        assert result.stop_reason == "goal_completed", result
        assert result.task_outcome == "succeeded"
        assert "任务已完成" in result.final_content
        assert "用户目标" in result.final_content
        assert "确认实际输出的全部结果" in result.final_content
        assert "最终输出已确认" in result.final_content
        assert not responses
        tree = session._goal_runtime.tree
        assert [n.goal_id for n in tree.all_goals()] == ["g0", "g1", "g2"]
        assert all(n.status == "completed" for n in tree.all_goals())
        records = [json.loads(line) for line in (session.run_dir / "observations.jsonl").read_text().splitlines()]
        assert len({r["authorization_id"] for r in records}) == 3
        assert [r["extras"]["exchange_id"] for r in records] == [1, 2, 3]
        assert records[0]["extras"]["report_kind"] == "consultation"
        assert all(not e["verified"] for r in records for e in r["evidence"] if e["reference"] in {"step:2", "step:4", "step:6"})
        assert len([r for r in requests if r[1]["tools"]]) == 6
        assert all(not r[1]["tools"] for r in requests if not r[1]["tools"])
        goal_requests = [kwargs for _, kwargs in requests if kwargs.get("caller") in {
            "goal_initial_planner", "goal_reflection",
        }]
        assert {kwargs["caller"] for kwargs in goal_requests} == {
            "goal_initial_planner", "goal_reflection",
        }
        assert all(
            kwargs["max_tokens"] == 32768
            for kwargs in goal_requests
        )
        expected_goal_model = "goal-only-model" if separate_goal else session.config.agents.defaults.model
        assert all(kwargs["model"] == expected_goal_model for kwargs in goal_requests)
        assert all(kwargs["model"] == session.config.agents.defaults.model
                   for _, kwargs in requests if kwargs.get("tools"))
        assert session.config.agents.defaults.max_tokens == 8192
        for messages, kwargs in requests:
            if kwargs.get("caller") == "goal_reflection":
                context = json.loads(messages[1]["content"])
                assert "recent_evidence" not in context["observation"]["extras"]
                assert context["observation"]["extras"]["trajectory_archive"]["omitted_steps"] > 0
        assert all("recent_evidence" not in r["extras"] for r in records)
        assert all(r["extras"]["trajectory_archive"]["omitted_steps"] > 0 for r in records)
        handoff = json.loads((session.run_dir / "action_handoff.json").read_text())
        assert handoff["state"] == "idle"
        assert handoff["current_goal_task"] is None
        assert handoff["pending_ask"] is None
        assert handoff["latest_review"]["kind"] == "completed_root"
        exchanges = handoff["communications"]["exchanges"]
        assert [row["status"] for row in exchanges] == ["redispatched", "redispatched", "goal_completed"]
        assert exchanges[1]["goal_changed"] is True
        action_state = json.loads((session.run_dir / "action_review_state.json").read_text())
        assert action_state["status"] == "idle"
        context_state = json.loads((session.run_dir / "action_context_state.json").read_text())
        assert context_state["current_goal"] is None
        meta = json.loads((session.run_dir / "session.json").read_text())
        assert meta["terminal_outcome"] == "success"
        assert meta["terminal_report"] == result.final_content
        assert meta["finalized_at"]
        assert meta["terminal_evidence_refs"]
        assert meta["run_status"] == "idle"
        assert meta["completed_goal_history"][-1]["goal"] == "确认实际输出的全部结果"
        action_requests = [messages for messages, kwargs in requests if kwargs.get("tools")]
        consulted = json.dumps(action_requests[2], ensure_ascii=False)
        assert "observed-first" in consulted  # Same-goal consultation keeps its dialogue.
        assert "[GOAL ADVISORY — ACTION RESUMED]" in consulted
        assert "这是 Goal 的实际回复，不是控制工具的发送确认" in consulted
        assert "这只是发送确认，不是 Goal 回复" not in consulted
        assert "按已有输出验证" in consulted
        assert "按 Goal 最新要求推进当前目标" in consulted
        assert "不得据此扩大用户授权、改写目标或自行验收" in consulted
        assert "用 consult_goal 说明依据和替代方案" in consulted
        assert "Goal 提问用 consult_goal 回答" in consulted
        # v3: the lease is a framework notice inside the final [FOCUS] card.
        focus = action_requests[2][-1]["content"]
        assert focus.startswith("[TASK STATE]") and "[FOCUS]" in focus
        assert "Goal 授权：当前目标" in focus and "[ACTION LEASE]" not in focus
        lease = focus.split("Goal 授权：", 1)[1].split("\n", 1)[0]
        assert "按交流 #1（建议）执行" in lease and "communications" not in lease
        assert "[GOAL GUIDANCE POLICY]" in action_requests[2][1]["content"]  # fixed rules sit in S1
        assert "交流 #1" in consulted
    finally:
        await session.close()


async def test_completed_root_returns_idle_and_accepts_a_second_user_goal(tmp_path, monkeypatch):
    responses = [
        response({"planning_summary": "处理第一目标", "subgoals": ["完成第一目标"]}),
        tool("exec", command="echo first-goal-done"),
        tool("handoff_to_goal", report="第一目标已经完成"),
        response(decision(
            outcome="root_completed",
            current_goal_status="satisfied",
            next_instruction=None,
            reflection="第一目标验收完成",
        )),
        response({"planning_summary": "处理第二目标", "subgoals": ["完成第二目标"]}),
        tool("exec", command="echo second-goal-done"),
        tool("handoff_to_goal", report="第二目标已经完成"),
        response(decision(
            outcome="root_completed",
            current_goal_status="satisfied",
            next_instruction=None,
            reflection="第二目标验收完成",
        )),
    ]
    session, _ = await create_real_session(tmp_path, monkeypatch, responses)
    try:
        first = await session.send("用户的第一目标")
        assert first.stop_reason == "goal_completed"
        assert session._goal_driver.orchestrator.handoff.state.value == "idle"
        assert session._session_meta["run_status"] == "idle"

        second = await session.send("用户的第二目标")
        assert second.stop_reason == "goal_completed"
        assert "用户的第二目标" in second.final_content
        assert "第二目标验收完成" in second.final_content
        assert session._goal_runtime.tree.get(session._goal_runtime.tree.root_id).description == "用户的第二目标"
        assert session._goal_driver.orchestrator.handoff.state.value == "idle"
        assert session._session_meta["run_status"] == "idle"
        history = session._session_meta["completed_goal_history"]
        assert [item["goal"] for item in history] == ["用户的第一目标", "用户的第二目标"]
        assert not responses
    finally:
        await session.close()


async def test_resumed_completed_session_waits_idle_then_accepts_a_new_goal(tmp_path, monkeypatch):
    first_responses = [
        response({"planning_summary": "处理旧目标", "subgoals": ["完成旧目标"]}),
        tool("exec", command="echo old-goal-done"),
        tool("handoff_to_goal", report="旧目标已经完成"),
        response(decision(
            outcome="root_completed",
            current_goal_status="satisfied",
            next_instruction=None,
            reflection="旧目标验收完成",
        )),
    ]
    first_session, _ = await create_real_session(tmp_path, monkeypatch, first_responses)
    try:
        assert (await first_session.send("旧目标")).stop_reason == "goal_completed"
    finally:
        await first_session.close()

    second_responses = [
        response({"planning_summary": "处理新目标", "subgoals": ["完成新目标"]}),
        tool("exec", command="echo new-goal-done"),
        tool("handoff_to_goal", report="新目标已经完成"),
        response(decision(
            outcome="root_completed",
            current_goal_status="satisfied",
            next_instruction=None,
            reflection="新目标验收完成",
        )),
    ]
    resumed, _ = await create_real_session(
        tmp_path, monkeypatch, second_responses, resume=True,
    )
    try:
        result = await resumed.send("恢复会话后的新目标")
        assert result.stop_reason == "goal_completed"
        assert "恢复会话后的新目标" in result.final_content
        assert resumed._goal_driver.orchestrator.handoff.state.value == "idle"
        assert [
            item["goal"] for item in resumed._session_meta["completed_goal_history"]
        ] == ["旧目标", "恢复会话后的新目标"]
        assert not second_responses
    finally:
        await resumed.close()


async def test_goal_revises_premature_root_completion_before_dispatching_remaining_goal(tmp_path):
    calls = []

    async def action(_task):
        calls.append(_task.goal_id)
        orchestrator.recorder.append_step(AgentStep(
            timestamp="now", reasoning="", working_memory="", step=1,
            action="exec", environment_response="first done", action_status="success",
        ))
        return "first done", ("step:1",), {}

    async def premature_root(_goal, _observation):
        from dataclasses import replace

        from sn_agent.runtime.goal.goal_agent import GoalDecision
        if packet := _observation.extras.get("decision_conflict"):
            assert packet["conflicts"][0]["code"] == "unfinished_goals"
            return replace(GoalDecision.completed("只完成了当前阶段", completion_evidence_refs=("step:1",),
                                                  next_goal_id="g2", next_instruction="第二阶段"),
                           conflict_id=packet["conflict_id"], conflict_resolution="revise", conflict_reason="还有第二阶段")
        return GoalDecision.root_completed(
            "当前阶段完成",
            completion_evidence_refs=("step:1",),
        )

    from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator

    orchestrator = GoalActionOrchestrator.for_task(
        "完成两个阶段",
        run_dir=tmp_path,
        action_executor=action,
        async_decide=premature_root,
    )
    await orchestrator.start("完成两个阶段", initial_subgoals=["第一阶段", "第二阶段"])
    await orchestrator.run_action_turn()

    assert calls == ["g1"]
    assert orchestrator.latest_review.kind == "dispatch"
    assert orchestrator.handoff.state.value == "current_goal"
    assert orchestrator.handoff.active_task.goal_id == "g2"
    assert orchestrator.goal_agent.runtime.tree.get("g0").status == "open"
    assert orchestrator.goal_agent.runtime.tree.get("g1").status == "completed"
    assert orchestrator.goal_agent.runtime.tree.get("g2").status == "open"


async def test_real_executor_reuses_pending_stage_and_checkpoints_previous_goal(tmp_path, monkeypatch):
    responses = [
        response({"planning_summary": "分阶段验证完整输出", "new_subgoals": [
            {"description": "完整输出验收", "parent_id": "g0", "local_id": "phase", "goal_type": "phase"},
            {"description": "确认第一项输出", "parent_id": "phase", "local_id": "first", "goal_type": "current"},
            {"description": "确认最终输出", "parent_id": "phase", "local_id": "last", "goal_type": "pending"},
        ]}),
        tool("exec", command="echo stage-one-observed"),
        tool("handoff_to_goal", report="第一项已验证"),
        response(decision(outcome="completed", current_goal_status="satisfied", next_goal_id="g3",
                          next_instruction="确认最终输出", completion_evidence_refs=["step:1"])),
        tool("exec", command="echo stage-two-observed"),
        tool("handoff_to_goal", report="完整输出已经验证"),
        response(decision(outcome="root_completed", current_goal_status="satisfied", next_instruction=None,
                          completion_evidence_refs=["step:3"], parent_completions=[{
                              "goal_id": "g1", "reflection": "两项输出覆盖父任务完整标准",
                              "evidence_refs": ["step:3"],
                          }])),
    ]
    session, requests = await create_real_session(tmp_path, monkeypatch, responses)
    try:
        result = await session.send("验收完整输出")
        assert result.stop_reason == "goal_completed"
        assert not responses
        tree = session._goal_runtime.tree
        assert len(tree.all_goals()) == 4
        assert tree.get("g1").goal_type == "phase"
        assert all(node.status == "completed" for node in tree.all_goals())
        assert json.loads((session.run_dir / "task_plan.json").read_text())["focus_id"] == "g3"
        # Switching goals retains a bounded result, not the previous raw tool dialogue.
        action_requests = [messages for messages, kwargs in requests if kwargs.get("tools")]
        assert not any(
            "stage-one-observed" in json.dumps(message, ensure_ascii=False)
            for message in action_requests[-1] if message.get("role") in {"assistant", "tool"}
        )
        last_context = json.dumps(action_requests[-1], ensure_ascii=False)
        # v3: continuity across goals comes from the ledger and the archive index.
        assert "[ARCHIVE INDEX]" in last_context and "[TASK STATE]" in last_context
        assert "stage-one-observed" in last_context  # readable via the archive line for that step
        assert "stage-one-observed" in (session.run_dir / "history.jsonl").read_text()
        from sn_agent.runtime.goal.action_agent_session import ACTION_RULES
        for messages in action_requests:
            assert messages[0]["role"] == "system"
            assert messages[0]["content"].count(ACTION_RULES) == 1
            assert all("You are the Action Agent." not in str(m.get("content"))
                       for m in messages if m.get("role") != "system")

        journal = [json.loads(line) for line in (session.run_dir / "goal_reflections.jsonl").read_text().splitlines()]
        assert journal[-1]["parent_completions"][0]["goal_id"] == "g1"
    finally:
        await session.close()


@pytest.mark.parametrize("text,reply", [
    ("你好", "你好！请告诉我想完成的任务。"),
    ("谢谢", "不客气。需要继续时，请告诉我想完成的任务。"),
])
async def test_conversation_reply_does_not_create_goal_or_execute(tmp_path, monkeypatch, text, reply):
    session, requests = await create_real_session(tmp_path, monkeypatch, [])
    try:
        result = await session.send(text)
        assert result.stop_reason == "conversation_reply"
        assert result.final_content == reply
        assert result.steps == 0
        assert session._goal_driver.orchestrator is None
        assert not session._goal_installed
        assert not session.recorder.read_steps()
        assert not (session.run_dir / "goal_state.json").exists()
        assert not (session.run_dir / "action_handoff.json").exists()
        assert not requests
        meta = json.loads((session.run_dir / "session.json").read_text())
        assert "task" not in meta
        assert meta["goal_handoff"] is False
        assert meta["goal_entry_pending"] is True
        assert text in session.transcript.path.read_text()
        assert reply in session.transcript.path.read_text()
    finally:
        await session.close()


@pytest.mark.parametrize("resume", [False, True])
async def test_task_after_chat_creates_its_own_goal(tmp_path, monkeypatch, resume):
    responses = []
    session, requests = await create_real_session(tmp_path, monkeypatch, responses)
    await session.send("你好")
    if resume:
        await session.close()
        session, requests = await create_real_session(tmp_path, monkeypatch, responses, resume=True)
    responses.extend([
        response({"mode": "task", "planning_summary": "验证实际输出", "subgoals": ["确认输出"]}),
        tool("exec", command="echo verified"),
        tool("handoff_to_goal", report="实际输出已确认"),
        response(decision(outcome="root_completed", current_goal_status="satisfied", next_instruction=None)),
    ])
    try:
        result = await session.send("你好，帮我确认实际输出")
        assert result.stop_reason == "goal_completed", result
        assert session._goal_runtime.tree.get("g0").description == "你好，帮我确认实际输出"
        assert not session._session_meta.get("goal_entry_pending")
        assert not responses
        planning = [messages for messages, kwargs in requests
                    if kwargs.get("caller") == "goal_initial_planner"][-1]
        assert {"role": "user", "content": "你好"} in planning
        assert {"role": "assistant", "content": "你好！请告诉我想完成的任务。"} in planning
    finally:
        await session.close()


async def test_failed_initial_plan_never_executes(tmp_path, monkeypatch):
    responses = [response({"planning_summary": "", "subgoals": []}) for _ in range(3)]
    session, requests = await create_real_session(tmp_path, monkeypatch, responses)
    try:
        result = await session.send("确认输出")
        assert result.stop_reason == "goal_planning_failed"
        assert not session.recorder.read_steps()
        assert all(not item[1]["tools"] for item in requests)
    finally:
        await session.close()


async def test_budget_across_dispatches_and_saved_resume(tmp_path, monkeypatch):
    responses = [response({"planning_summary": "先核实", "subgoals": ["确认输出"]}),
                 tool("consult_goal", request="需要建议"),
                 response({"mode": "reflect", "outcome": "continue", "current_goal_status": "needs_more_evidence", "next_instruction": "确认输出", "reflection": "继续核实", "reply_kind": "question",
                           "message": "先读输出；还需要 Goal 补充哪一项？", "action_advisory": "先读输出"}),
                 tool("consult_goal", request="仍需建议"),
                 response({"mode": "reflect", "outcome": "continue", "current_goal_status": "needs_more_evidence", "next_instruction": "确认输出", "reflection": "按证据核实", "reply_kind": "question",
                           "message": "查现状，恢复后请说明还缺什么。", "action_advisory": "查现状"})]
    session, _ = await create_real_session(tmp_path, monkeypatch, responses, max_steps=2)
    try:
        result = await session.send("确认实际输出")
        assert result.stop_reason == "max_iterations"
        assert len(session.recorder.read_steps()) == 2
        saved_id = session._goal_driver.orchestrator.coordinator.active_task.task_id
        # Goal has already replied; keep the prior control transaction across
        # resume under the legacy report-based cleanup condition.
        session.messages.extend([
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "legacy-consult",
                    "type": "function",
                    "function": {"name": "consult_goal", "arguments": "{}"},
                }],
            },
            {
                "role": "tool",
                "name": "consult_goal",
                "tool_call_id": "legacy-consult",
                "content": "consult_goal 已发送；这只是发送确认，不是 Goal 回复。",
            },
        ])
        session._context_engine.sync_history(
            session.messages,
            step=session.recorder.max_step_number(),
            task_epoch=1,
        )
    finally:
        await session.close()
    responses = [tool("consult_goal", request="恢复后确认下一步"),
                 response({"mode": "reflect", "outcome": "continue", "current_goal_status": "needs_more_evidence", "next_instruction": "确认输出", "reflection": "继续核实", "action_advisory": "恢复后执行验证"}),
                 tool("exec", command="echo resumed"),
                 tool("consult_goal", request="恢复后已有输出，请确认验证范围"),
                 response({"mode": "reflect", "outcome": "continue", "current_goal_status": "needs_more_evidence", "next_instruction": "确认输出", "reflection": "输出已收集", "action_advisory": "交回验证结果"}),
                 tool("exec", command="echo resumed-final-verification"),
                 tool("handoff_to_goal", report="验证完成"),
                 response(decision(outcome="root_completed", current_goal_status="satisfied", next_instruction=None))]
    session, requests = await create_real_session(tmp_path, monkeypatch, responses, resume=True)
    try:
        result = await session.send("继续")
        assert result.stop_reason == "goal_completed"
        first_task = session._goal_driver.orchestrator.observation_store._observations
        assert any(r.authorization_id == saved_id for r in first_task.values())
        assert len(requests) == 8  # no initial planning on resume
        resumed_action = json.dumps(requests[0][0], ensure_ascii=False)
        assert "查现状" in resumed_action
        assert "这只是发送确认，不是 Goal 回复" not in resumed_action
        action_requests = [messages for messages, kwargs in requests if kwargs.get("tools")]
        for messages in action_requests:
            assert not any(message.get("tool_call_id") == "legacy-consult" for message in messages)
        after_reply = json.dumps(action_requests[1], ensure_ascii=False)
        assert "恢复后确认下一步" not in after_reply
        assert "恢复后执行验证" in after_reply
        after_second_reply = json.dumps(action_requests[3], ensure_ascii=False)
        assert "恢复后已有输出，请确认验证范围" not in after_second_reply
        assert "交回验证结果" in after_second_reply
        exchanges = session._goal_driver.orchestrator.handoff.communications.rows
        assert [row["exchange_id"] for row in exchanges] == [1, 2, 3, 4, 5]
        assert exchanges[-1]["status"] == "goal_completed"
        assert not responses
    finally:
        await session.close()


async def test_saved_user_pause_resumes_goal_action_consultation_loop(tmp_path, monkeypatch):
    responses = [
        response({"planning_summary": "核实输出", "subgoals": ["确认输出"]}),
        tool("handoff_to_goal", report="需要用户指定验证内容"),
        response(decision(outcome="ask_user", question="验证什么内容？")),
    ]
    session, _ = await create_real_session(tmp_path, monkeypatch, responses)
    try:
        assert (await session.send("确认实际输出")).stop_reason == "goal_waiting_for_user"
        assert not responses
    finally:
        await session.close()

    responses = [
        response(decision(next_goal_id="g1", next_instruction="确认输出", action_advisory="验证指定内容")),
        tool("consult_goal", request="恢复后确认验证方式"),
        response({"mode": "reflect", "outcome": "continue", "current_goal_status": "needs_more_evidence", "next_instruction": "确认输出", "reflection": "按指定方式验证", "action_advisory": "执行并交回结果"}),
        tool("exec", command="echo verified-after-user-reply"),
        tool("handoff_to_goal", report="指定内容已验证"),
        response(decision(outcome="root_completed", current_goal_status="satisfied", next_instruction=None)),
    ]
    session, requests = await create_real_session(tmp_path, monkeypatch, responses, resume=True)
    try:
        result = await session.send("请验证指定内容，继续执行")
        assert result.stop_reason == "goal_completed", result
        assert not responses
        assert not requests[0][1].get("tools")  # Goal handles the user reply first.
        assert not any(kwargs.get("caller") == "goal_initial_planner" for _, kwargs in requests)
        action_requests = [messages for messages, kwargs in requests if kwargs.get("tools")]
        assert len(action_requests) == 3
        after_reply = json.dumps(action_requests[1], ensure_ascii=False)
        assert "恢复后确认验证方式" not in after_reply
        assert "这只是发送确认，不是 Goal 回复" not in after_reply
        assert "执行并交回结果" in after_reply
        exchanges = session._goal_driver.orchestrator.handoff.communications.rows
        assert [row["exchange_id"] for row in exchanges] == [1, 2, 3]
        assert exchanges[0]["status"] == "redispatched"
        assert exchanges[0]["report_kind"] == "handoff"
    finally:
        await session.close()




async def test_action_continues_past_twenty_steps_and_can_still_consult(tmp_path, monkeypatch):
    responses = [response({"planning_summary": "验证", "subgoals": ["确认输出"]})]
    responses.extend(tool("exec", command=f"echo observation-{i}") for i in range(22))
    responses.append(LLMResponse(content="交接和额外操作", tool_calls=[
        ToolCallRequest("handoff", "handoff_to_goal", {"report": "最新状态"}),
        ToolCallRequest("exec", "exec", {"command": "echo MUST-NOT-EXECUTE"})]))
    responses.extend([
        tool("consult_goal", request="观察结果已收集，请共同判断下一步"),
        response({"mode": "reflect", "outcome": "continue", "current_goal_status": "needs_more_evidence", "next_instruction": "确认输出", "reflection": "需要指定环境", "action_advisory": "报告缺少的环境信息"}),
        tool("handoff_to_goal", report="需要指定环境"),
        response(decision(outcome="ask_user", question="选择哪个环境？")),
    ])
    session, requests = await create_real_session(tmp_path, monkeypatch, responses, max_steps=30)
    try:
        result = await session.send("确认实际输出")
        assert result.stop_reason == "goal_waiting_for_user", result
        assert not responses
        steps = session.recorder.read_steps()
        assert sum("observation-" in step.action and step.action_status != "rejected"
                   for step in steps) == 22
        mixed = [step for step in steps if "MUST-NOT-EXECUTE" in step.action]
        assert len(mixed) == 1
        assert all(event["status"] == "rejected" for event in mixed[0].tool_events)
        assert not session.registry.has("review_action")
        action_requests = [messages for messages, kwargs in requests if kwargs.get("tools")]
        assert all("十步复盘" not in str(messages) for messages in action_requests)
        assert any(kwargs.get("caller") == "goal_reflection" for _, kwargs in requests)
        assert not any(kwargs.get("caller") == "goal_consultation" for _, kwargs in requests)
    finally:
        await session.close()


async def test_live_process_survives_consultation_and_ask(tmp_path, monkeypatch):
    responses = [response({"planning_summary": "先启动交互连接", "subgoals": ["确认连接可交互"]}),
                 tool("exec", command="cat", yield_time_ms=1, stdin_open=True),
                 tool("consult_goal", request="连接已经建立，下一步验证方式？"),
                 response({"mode": "reflect", "outcome": "continue", "current_goal_status": "needs_more_evidence", "next_instruction": "确认输出", "reflection": "验证已有连接", "action_advisory": "发送一行内容"})]
    session, _ = await create_real_session(tmp_path, monkeypatch, responses, max_steps=2)
    try:
        result = await session.send("确认交互连接并保持可用")
        assert result.stop_reason == "max_iterations"
        kernel = session.registry.get("exec").kernel
        process = kernel.list()["processes"][0]
        assert process["status"] == "running"
        process_id = process["process_id"]
        stored = next(iter(session._goal_driver.orchestrator.observation_store._observations.values()))
        assert stored.extras["environment_session_state"] == "live"
        assert stored.extras["active_environment_resources"][0]["process_id"] == process_id
        responses.extend([tool("write_stdin", process_id=process_id, chars="handoff-alive\n", wait_ms=100),
                          tool("handoff_to_goal", report="已验证连接，请确认是否保持"),
                          response(decision(outcome="ask_user", question="需要保持连接多久？"))])
        result = await session.send("继续验证同一连接")
        assert result.stop_reason == "goal_waiting_for_user"
        assert kernel.list()["processes"][0]["status"] == "running"
        assert any("handoff-alive" in step.environment_response for step in session.recorder.read_steps())
        assert session._goal_driver.orchestrator.coordinator.pending_ask
    finally:
        await session.close()
    assert kernel.list()["processes"] == []


async def test_token_cap_pauses_before_goal_review_and_resumes_saved_report(tmp_path, monkeypatch):
    planning = response({"planning_summary": "验证", "subgoals": ["确认输出"]})
    planning.usage = {"prompt_tokens": 3, "completion_tokens": 2}
    action = tool("handoff_to_goal", report="需要更多证据")
    action.usage = {"prompt_tokens": 3, "completion_tokens": 2}
    responses = [planning, action]
    session, requests = await create_real_session(tmp_path, monkeypatch, responses)
    session.config.agents.budget.max_total_tokens = 10
    try:
        result = await session.send("确认输出")
        assert result.stop_reason == "token_budget_exhausted"
        assert session._goal_driver.orchestrator.coordinator.state == "waiting_for_goal"
        assert result.usage["prompt_tokens"] == 6
        assert len(requests) == 2
        responses.append(response(decision(outcome="ask_user", question="需要哪个结果？")))
        result = await session.send("继续")
        assert result.stop_reason == "goal_waiting_for_user"
        assert len(session.recorder.read_steps()) == 1
    finally:
        await session.close()


async def test_goal_resume_rejects_missing_handoff(tmp_path, monkeypatch):
    responses = [response({"planning_summary": "验证", "subgoals": ["确认输出"]}),
                 tool("handoff_to_goal", report="缺少信息"),
                 response(decision(outcome="ask_user", question="哪个环境？"))]
    session, _ = await create_real_session(tmp_path, monkeypatch, responses)
    try:
        await session.send("确认输出")
        handoff = session.run_dir / "action_handoff.json"
    finally:
        await session.close()
    handoff.unlink()
    session, requests = await create_real_session(tmp_path, monkeypatch, [], resume=True)
    try:
        with pytest.raises(ValueError, match="both"):
            await session.send("继续")
        assert not requests
    finally:
        await session.close()


async def test_task_plan_retains_execution_but_cannot_mutate_goal_tree(tmp_path, monkeypatch):
    responses = [response({"planning_summary": "验证", "subgoals": ["确认输出"]}),
                 tool("task_plan", steps=[{"step": "行动计划", "status": "in_progress"}]),
                 tool("handoff_to_goal", report="计划已建立，需要环境信息"),
                 response(decision(outcome="ask_user", question="在哪执行？"))]
    session, _ = await create_real_session(tmp_path, monkeypatch, responses)
    try:
        result = await session.send("确认输出")
        assert result.stop_reason == "goal_waiting_for_user"
        assert len(session._goal_runtime.tree.all_goals()) == 2
        assert all(n.status == "open" for n in session._goal_runtime.tree.all_goals())
        assert session.registry.get("task_plan").steps[0]["step"] == "行动计划"
        plan = json.loads((session.run_dir / "task_plan.json").read_text())
        assert plan["focus_id"] == "g1"
    finally:
        await session.close()






async def test_real_goal_waits_when_external_guard_adjudication_has_no_reply(tmp_path, monkeypatch):
    responses = [response({"planning_summary": "验证", "subgoals": ["确认输出"]}),
                 tool("exec", command="echo observed"), tool("handoff_to_goal", report="宣称最终完成"),
                 response(decision(outcome="root_completed", current_goal_status="satisfied", next_instruction=None))]
    session, _ = await create_real_session(tmp_path, monkeypatch, responses, max_steps=2)
    monkeypatch.setattr(session.registry.external_tasks, "completion_guard_message", lambda: "外部长任务尚未结束")
    try:
        result = await session.send("确认输出")
        assert result.stop_reason == "goal_reflection_retryable"
        assert result.task_outcome == "incomplete"
        assert session._goal_runtime.tree.get("g0").status == "open"
        packet = json.loads((session.run_dir / "goal_decision_conflict.json").read_text())
        assert packet["status"] == "failed"
        assert "外部长任务" in packet["conflicts"][0]["reason"]
    finally:
        await session.close()


def test_goal_is_mandatory_in_cli_and_legacy_config():
    from sn_agent.cli import _build_parser
    parser = _build_parser()
    assert parser.parse_args(["run", "x"]).task == "x"
    assert parser.parse_args(["--goal-handoff", "run", "x"]).goal_handoff is True
    assert parser.parse_args(["run", "--goal-handoff", "x"]).goal_handoff is True
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--no-goal-handoff", "x"])
    config = Config.model_validate({"agents": {"defaults": {"goalHandoff": False}}})
    assert "goal_handoff" not in config.agents.defaults.model_dump()


def test_cli_resume_does_not_fabricate_an_ask_reply(tmp_path, monkeypatch, capsys):
    import sn_agent.runtime.agent as agent_module
    from sn_agent.cli import _build_parser, _run
    run_dir = tmp_path / "runs" / "waiting"
    run_dir.mkdir(parents=True)
    (run_dir / "action_handoff.json").write_text(json.dumps({"state": "waiting_for_user",
        "pending_ask": {"question": "请选择实际环境"}}))
    def unexpected(*args, **kwargs):
        raise AssertionError("resume without an answer must not invoke Action or Goal")
    monkeypatch.setattr(agent_module, "run_task", unexpected)
    args = _build_parser().parse_args(["run", "--resume", "--session", "waiting", "--data-dir", str(tmp_path)])
    assert _run(args, Config()) == 0
    assert "请选择实际环境" in capsys.readouterr().out


async def test_verified_outcome_is_independent_of_action_budget_stop(tmp_path, monkeypatch):
    responses = [response({"planning_summary": "验证", "subgoals": ["确认输出"]}),
                 tool("exec", command="echo observed-final"),
                 response(decision(outcome="root_completed", current_goal_status="satisfied", next_instruction=None))]
    session, _ = await create_real_session(tmp_path, monkeypatch, responses, max_steps=1)
    try:
        result = await session.send("确认输出")
        assert result.stop_reason == "max_iterations"
        assert result.task_outcome == "succeeded"
        assert session._goal_runtime.tree.get("g0").status == "completed"
        assert session._session_meta["run_status"] == "idle"
    finally:
        await session.close()


async def test_root_revision_rebases_core_state_before_budget_pause(tmp_path, monkeypatch):
    responses = [response({"planning_summary": "验证", "subgoals": ["确认输出"]}),
                 tool("handoff_to_goal", report="需要澄清"),
                 response(decision(outcome="ask_user", question="是否更换终极目标？"))]
    session, _ = await create_real_session(tmp_path, monkeypatch, responses)
    try:
        assert (await session.send("确认输出")).stop_reason == "goal_waiting_for_user"
        old_tree = session._goal_runtime.tree
        session._session_meta["completion_contract"] = {"task_text": "旧目标"}
        revision = response(decision(root_goal_update="新的终极目标", new_subgoals=[{
            "description": "确认新目标的条件", "parent_id": "g0", "local_id": "new",
            "relation": "explores", "goal_type": "current"}]))
        revision.usage = {"prompt_tokens": 3, "completion_tokens": 2}
        responses.append(revision)
        session.config.agents.budget.max_total_tokens = 5
        result = await session.send("明确更换为新的终极目标")
        assert result.stop_reason == "token_budget_exhausted"
        assert session._goal_runtime.tree is old_tree
        assert old_tree.get("g1").status == "superseded"
        assert old_tree.get("g2").status == "open"
        assert session._session_meta["task"] == "新的终极目标"
        assert "completion_contract" not in session._session_meta
        assert session._completion_contract is None
        assert len(session.recorder.read_steps()) == 1  # no post-budget Action
    finally:
        await session.close()


async def test_plain_run_task_uses_goal_even_with_legacy_disabled_config(tmp_path, monkeypatch):
    """The public one-shot entry cannot silently fall back to direct Action."""
    responses = [
        response({"planning_summary": "核验输出", "subgoals": ["确认输出"]}),
        tool("exec", command="echo verified-output"),
        tool("handoff_to_goal", report="已读取输出"),
        response(decision(outcome="root_completed", current_goal_status="satisfied", next_instruction=None)),
    ]
    session, requests = await create_real_session(tmp_path, monkeypatch, responses)
    config = Config.model_validate({"agents": {"defaults": {
        "goalHandoff": False,
        "workspace": str(tmp_path / "workspace"), "dataDir": str(tmp_path / "data"),
    }}})
    await session.close()
    from sn_agent.runtime.agent import run_task
    result = await run_task("确认输出", config=config, session_id="plain-run")
    assert result.stop_reason == "goal_completed"
    assert not responses
    meta = json.loads((result.run_dir / "session.json").read_text())
    assert meta["goal_handoff"] is True
    assert (result.run_dir / "action_handoff.json").exists()
    assert (result.run_dir / "observations.jsonl").exists()
    assert requests[0][1].get("caller") == "goal_initial_planner"


@pytest.mark.parametrize("name", ["handoff_to_goal", "consult_goal"])
async def test_goal_control_tools_must_run_alone(tmp_path, name):
    from sn_agent.runtime.decision_postprocess import ActionRejected
    from sn_agent.runtime.goal.action_agent_session import ActionControlTool
    c = HandoffCoordinator()
    c.authorize("g1", "验证")
    hook = make_review(tmp_path, c)
    assert ActionControlTool(name, hook).exclusive
    with pytest.raises(ActionRejected):
        await hook.before_execute_tools(AgentHookContext(1, [], tool_calls=[
            ToolCallRequest("control", name, {}), ToolCallRequest("act", "exec", {"command": "echo bypass"}),
        ]))


def test_goal_control_parameter_limits_and_discussion_guidance(tmp_path):
    from sn_agent.runtime.goal.action_agent_session import ActionControlTool
    from sn_agent.runtime.goal.action_contract import ACTION_CONTROL_CONTRACTS
    c = HandoffCoordinator()
    c.authorize("g1", "验证")
    hook = make_review(tmp_path, c)
    consult = ActionControlTool("consult_goal", hook)
    assert set(ACTION_CONTROL_CONTRACTS) == {"handoff_to_goal", "consult_goal"}
    assert consult.validate_params({"request": "x" * 8001})
    assert "working_memory" not in consult.parameters["properties"]
    assert consult.validate_params({"request": "询问", "working_memory": "旧状态"})
    handoff = ActionControlTool("handoff_to_goal", hook)
    assert "working_memory" not in handoff.parameters["properties"]
    assert handoff.validate_params({"report": "完成报告", "working_memory": "旧状态"})
    assert "before pursuing the" in consult.description
    assert "even when you already have a solution" in consult.description


async def test_action_report_reaches_goal_before_root_conditions_are_met(tmp_path, monkeypatch):
    responses = [response({"planning_summary": "先了解条件", "subgoals": ["确认下一步要求"]}),
                 LLMResponse(content="需要 Goal 确认环境和下一步"),
                 response(decision(outcome="ask_user", question="在哪个环境执行？"))]
    session, _ = await create_real_session(tmp_path, monkeypatch, responses, max_steps=2)
    monkeypatch.setattr(session.registry.external_tasks, "completion_guard_message", lambda: "外部任务仍运行")
    try:
        result = await session.send("创建一个新账号")
        assert result.stop_reason == "goal_waiting_for_user", result
        assert not responses
        assert session._completion_contract is not None
        assert not session._completion_contract.succeeded
        assert session._goal_runtime.tree.get("g0").status == "open"
    finally:
        await session.close()


async def test_resume_discards_legacy_review_gate_but_keeps_goal_observer_gate(tmp_path):
    from sn_agent.runtime.goal.action_agent_session import ActionControlTool

    c = HandoffCoordinator()
    task = c.authorize("g1", "验证")
    path = tmp_path / "action_review_state.json"
    path.write_text(json.dumps({
        "task_id": task.task_id, "goal_id": task.goal_id,
        "steps_since_checkpoint": 9, "environment_steps": 9,
        "window_steps": list(range(1, 10)), "checkpoint_pending": True,
        "no_progress_reviews": 2, "consult_required": True,
    }))
    hook = make_review(tmp_path, c)
    assert json.loads(path.read_text()) == {"task_id": task.task_id, "goal_id": task.goal_id}
    context = AgentHookContext(1, [], tool_calls=[ToolCallRequest("exec", "exec", {"command": "echo ok"})])
    await hook.before_iteration(context)
    await hook.before_execute_tools(context)
    assert "action.review" not in context.context_items
    assert hook.final_guard() is None
    receipt = await ActionControlTool("handoff_to_goal", hook).execute(report="已完成")
    assert receipt["status"] == "ok" and receipt["report"] == "已完成"
    assert set(receipt) == {"status", "report", "exchange_id"}
    hook.observer = SimpleNamespace(completion_guard=lambda: "Goal 要求立即讨论")
    assert hook.final_guard() == "Goal 要求立即讨论"


@pytest.mark.parametrize("legacy_gate", [False, True])
async def test_fatal_counts_do_not_add_a_goal_consultation_gate(tmp_path, legacy_gate):
    c = HandoffCoordinator()
    c.authorize("g1", "探索安全路线")
    hook = make_review(tmp_path, c)
    if legacy_gate:
        hook.state.update(fatal_outcomes=2, fatal_consult_pending=True)
    fatal = SimpleNamespace(failure_kind="fatal")
    for iteration in (1, 2, 3):
        await hook.after_iteration(
            AgentHookContext(iteration, [], action_outcomes=[fatal])
        )
        await hook.before_execute_tools(AgentHookContext(
            iteration + 1, [],
            tool_calls=[ToolCallRequest("observe", "write_stdin", {"chars": "status\n"})],
        ))

    consult = AgentHookContext(
        3,
        [],
        tool_calls=[ToolCallRequest("consult", "consult_goal", {"request": "改换路线"})],
    )
    await hook.before_execute_tools(consult)
    hook.observer = SimpleNamespace(completion_guard=lambda: "必要执行条件失效，请先讨论恢复目标")
    assert hook.final_guard() == "必要执行条件失效，请先讨论恢复目标"


@pytest.mark.parametrize("enabled", [True, False])
async def test_observer_switch_controls_background_goal_calls(tmp_path, monkeypatch, enabled):
    """goal_observer_enabled 关闭时：完整闭环照常完成，由 Action 自行交接，不产生后台观察调用。"""
    responses = [
        response({"planning_summary": "先核实输出", "subgoals": ["确认输出"]}),
        tool("exec", command="echo first-evidence"),
        tool("exec", command="echo second-evidence"),
        tool("handoff_to_goal", report="step:1 与 step:2 输出已核实完整结果"),
        response(decision(outcome="root_completed", current_goal_status="satisfied",
                          next_instruction=None, reflection="实际输出已经完整核实")),
    ]
    progress_calls = []

    async def chat_with_retry(*, messages, **kwargs):
        assert responses, "unexpected extra model call"
        return responses.pop(0)

    async def chat_stream_with_retry(messages, **kwargs):
        if kwargs.get("caller") == "goal_progress_reply":
            progress_calls.append(messages)
            return response({"mode": "silent", "message": ""})
        return await chat_with_retry(messages=messages, **kwargs)

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    provider.chat_stream_with_retry = chat_stream_with_retry
    provider.aclose = AsyncMock()
    from sn_agent.runtime.providers import factory
    monkeypatch.setattr(factory, "make_provider", lambda config: provider)
    config = Config.model_validate({"agents": {"defaults": {"goalObserverEnabled": enabled}}})
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    session = await AgentSession.create(config=config, session_id="observer-switch", max_steps=20)
    try:
        result = await session.send("确认实际输出")
        assert result.stop_reason == "goal_completed", result
        assert not responses
        observer = session._goal_driver.orchestrator.action._observer
        assert (observer is not None) is enabled
        # 同一流程下开启时会调用观察器，关闭后一次都不调用。
        assert bool(progress_calls) is enabled
        if not enabled:
            rows = session._goal_driver.orchestrator.handoff.communications.rows
            assert all(row.get("report_kind") != "proactive" for row in rows)
    finally:
        await session.close()


def test_observer_switch_loads_from_config_without_resetting_other_settings(tmp_path):
    from sn_agent.config.loader import load_config

    assert Config().agents.defaults.goal_observer_enabled is True  # 未配置时行为不变
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"agents": {"defaults": {
        "model": "glm-5.3", "provider": "custom", "goalObserverEnabled": False,
    }}}), encoding="utf-8")
    loaded = load_config(path)
    assert loaded.agents.defaults.goal_observer_enabled is False
    assert loaded.agents.defaults.model == "glm-5.3"


async def test_upheld_root_completion_closes_branches_that_are_no_longer_needed(tmp_path):
    """Run 17007d caught the fish at step 318 but first finished a stale money branch (to 417)."""
    from dataclasses import replace

    from sn_agent.runtime.goal.goal_agent import GoalDecision
    from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator

    async def action(_task):
        orchestrator.recorder.append_step(AgentStep(
            timestamp="now", reasoning="", working_memory="", step=1,
            action="exec", environment_response="钓上一条鲫鱼", action_status="success",
        ))
        return "钓上一条鲫鱼", ("step:1",), {}

    async def decide(_goal, observation):
        if packet := observation.extras.get("decision_conflict"):
            assert [c["code"] for c in packet["conflicts"]] == ["unfinished_goals"]
            return replace(GoalDecision.root_completed("已钓上鱼", completion_evidence_refs=("step:1",)),
                           conflict_id=packet["conflict_id"], conflict_resolution="uphold",
                           conflict_reason="鱼已钓上，另一条筹钱途径不再需要")
        return GoalDecision.root_completed("已钓上鱼", completion_evidence_refs=("step:1",))

    orchestrator = GoalActionOrchestrator.for_task("钓上一条鱼", run_dir=tmp_path,
                                                   action_executor=action, async_decide=decide)
    await orchestrator.start("钓上一条鱼", initial_subgoals=["钓上一条鱼", "去长安找铁匠铺筹钱"])
    await orchestrator.run_action_turn()

    tree = orchestrator.goal_agent.runtime.tree
    assert orchestrator.latest_review.kind == "completed_root"
    assert tree.get("g0").status == "completed"
    assert tree.get("g2").status == "superseded"


@pytest.mark.parametrize("accept_phase", [True, False])
async def test_root_completed_with_unfinished_sibling_under_active_phase_via_model_review(tmp_path, accept_phase):
    """Completing Root when an active phase has another open route must reach conflict adjudication, not deadlock."""
    from sn_agent.runtime.goal.goal_agent import GoalExpansion, InitialGoalPlan
    from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
    from sn_agent.runtime.goal.model_goal_reviewer import review_goal_with_model

    calls = []

    class Provider:
        async def chat_stream_with_retry(self, messages, **kwargs):
            calls.append(messages)
            if len(calls) == 1:
                payload = {
                    "outcome": "root_completed",
                    "current_goal_status": "satisfied",
                    "reflection": "已直接钓上一条鲫鱼，最终结果已达成",
                    "completion_evidence_refs": ["step:1"],
                }
                if accept_phase:
                    payload["parent_completions"] = [{
                        "goal_id": "g1",
                        "reflection": "通过当前路线已达成阶段目标",
                        "evidence_refs": ["step:1"],
                    }]
            else:
                payload = {
                    "conflict_id": packet_box["conflict_id"],
                    "conflict_resolution": "uphold",
                    "conflict_reason": "鱼已钓上，另一条筹钱途径不再需要",
                }
            return SimpleNamespace(content=json.dumps(payload, ensure_ascii=False), finish_reason="stop")

    packet_box = {}
    session = SimpleNamespace(
        _provider=Provider(),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(
            model="test-model", provider_retry_mode="never",
        ))),
    )

    async def action(_task):
        orchestrator.recorder.append_step(AgentStep(
            timestamp="now", reasoning="", working_memory="", step=1,
            action="exec", environment_response="钓上一条鲫鱼", action_status="success",
        ))
        return "钓上一条鲫鱼", ("step:1",), {"trajectory_archive": {"last_step": 1}, "report_kind": "handoff"}

    async def decide(goal, observation):
        if packet := observation.extras.get("decision_conflict"):
            packet_box["conflict_id"] = packet["conflict_id"]
            assert [c["code"] for c in packet["conflicts"]] == ["unfinished_goals"]
        return await review_goal_with_model(session, goal, observation)

    plan = InitialGoalPlan("筹钱买竿钓到鱼", (), expansions=(
        GoalExpansion("筹钱买竿并钓鱼", "g0", local_id="phase"),
        GoalExpansion("挖矿筹钱并钓鱼", "phase", local_id="route_a", is_current=True),
        GoalExpansion("去长安找铁匠铺筹钱", "phase", local_id="route_b", is_pending=True),
    ))
    orchestrator = GoalActionOrchestrator.for_task(
        "钓上一条鱼", run_dir=tmp_path, action_executor=action, async_decide=decide,
    )
    await orchestrator.start("钓上一条鱼", initial_subgoals=plan)
    await orchestrator.run_action_turn()

    tree = orchestrator.goal_agent.runtime.tree
    assert len(calls) == 2
    assert orchestrator.latest_review.kind == "completed_root"
    assert tree.get("g0").status == "completed"
    assert tree.get("g2").status == "completed"
    assert tree.get("g1").status == ("completed" if accept_phase else "superseded")
    assert tree.get("g3").status == "superseded"


async def test_root_completed_from_prerequisite_accepting_original_supersedes_sibling_prerequisite(tmp_path):
    """When a prerequisite finishes both the original goal and Root, an unneeded sibling prerequisite can be superseded."""
    from sn_agent.runtime.goal.goal_agent import GoalExpansion
    from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
    from sn_agent.runtime.goal.model_goal_reviewer import review_goal_with_model

    calls = []
    packet_box = {}

    class Provider:
        async def chat_stream_with_retry(self, messages, **kwargs):
            if kwargs.get("caller") == "goal_fast_reflection":
                return SimpleNamespace(content=json.dumps({"outcome": "full_review"}), finish_reason="stop")
            calls.append(messages)
            if not packet_box:
                payload = {
                    "outcome": "root_completed",
                    "current_goal_status": "satisfied",
                    "reflection": "前置完成且第一件衣服已交付",
                    "completion_evidence_refs": ["step:2"],
                    "parent_completions": [{
                        "goal_id": "g1",
                        "reflection": "原目标首次制衣也已由 step:2 证实完成",
                        "evidence_refs": ["step:2"],
                    }],
                }
            else:
                payload = {
                    "conflict_id": packet_box["conflict_id"],
                    "conflict_resolution": "uphold",
                    "conflict_reason": "原目标与终极目标均已达成，备用前置不再需要",
                }
            return SimpleNamespace(content=json.dumps(payload, ensure_ascii=False), finish_reason="stop")

    session = SimpleNamespace(
        _provider=Provider(),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(
            model="test-model", provider_retry_mode="never",
        ))),
    )

    async def action(_task):
        orchestrator.recorder.append_step(AgentStep(
            timestamp="now", reasoning="", working_memory="", step=2,
            action="exec", environment_response="经验500，第一件衣服已交付", action_status="success",
        ))
        return "经验500，第一件衣服已交付", ("step:2",), {"trajectory_archive": {"last_step": 2}, "report_kind": "handoff"}

    async def decide(goal, observation):
        if packet := observation.extras.get("decision_conflict"):
            packet_box["conflict_id"] = packet["conflict_id"]
            assert [c["code"] for c in packet["conflicts"]] == ["unfinished_goals"]
        return await review_goal_with_model(session, goal, observation)

    orchestrator = GoalActionOrchestrator.for_task(
        "完成第一件衣服", run_dir=tmp_path, action_executor=action, async_decide=decide,
    )
    await orchestrator.start("完成第一件衣服", initial_subgoals=["完成首次制衣"])
    tree = orchestrator.goal_agent.runtime.tree
    pre1 = tree.add_goal("经验达到500", parent_id="g1", relation="requires")
    pre2 = tree.add_goal("备用前置：买针线", parent_id="g1", relation="requires")
    tree.get(pre1).resume_goal_id = "g1"
    tree.get(pre2).resume_goal_id = "g1"
    tree.set_status("g1", "blocked", "等待前置")
    tree.set_focus(pre1)
    orchestrator.goal_agent.dispatch(pre1, "经验达到500")
    await orchestrator.run_action_turn()

    assert len(calls) == 2
    assert orchestrator.latest_review.kind == "completed_root"
    assert tree.get("g0").status == tree.get("g1").status == tree.get(pre1).status == "completed"
    assert tree.get(pre2).status == "superseded"


async def test_failed_handoff_failover_advances_to_sibling_prerequisite_when_parent_still_blocked(tmp_path):
    """When g1 has two open prerequisites (g2, g3), failover after g2 must advance to g3 instead of sticking on g2."""
    from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
    from sn_agent.runtime.goal.structured_output import StructuredAttempt, StructuredOutputError

    async def action(_task):
        orchestrator.recorder.append_step(AgentStep(
            timestamp="now", reasoning="", working_memory="", step=1,
            action="exec", environment_response="经验已达到500", action_status="success",
        ))
        return "经验已达到500", ("step:1",), {"report_kind": "handoff"}

    async def broken_decide(_goal, _observation):
        raise StructuredOutputError("goal_reflection", [
            StructuredAttempt(attempt=i, finish_reason="stop", raw_response="bad", parse_method=None, error="invalid json")
            for i in (1, 2, 3)
        ])

    orchestrator = GoalActionOrchestrator.for_task(
        "完成第一件衣服", run_dir=tmp_path, action_executor=action, async_decide=broken_decide,
    )
    await orchestrator.start("完成第一件衣服", initial_subgoals=["完成首次制衣"])
    tree = orchestrator.goal_agent.runtime.tree
    pre1 = tree.add_goal("经验达到500", parent_id="g1", relation="requires")
    pre2 = tree.add_goal("购买针线材料", parent_id="g1", relation="requires")
    tree.get(pre1).resume_goal_id = "g1"
    tree.get(pre2).resume_goal_id = "g1"
    tree.set_status("g1", "blocked", "等待前置")
    tree.set_focus(pre1)
    orchestrator.goal_agent.dispatch(pre1, "经验达到500")

    await orchestrator.run_action_turn()

    assert tree.get(pre1).status == "completed"
    assert tree.get("g1").status == "blocked"
    assert orchestrator.handoff.active_task.goal_id == pre2
    assert tree.focused_goal_id == pre2


async def test_plan_initial_subgoals_marks_world_memory_exception_as_failed(tmp_path, monkeypatch):
    from sn_agent.runtime.goal import session as goal_session
    from sn_agent.runtime.goal.goal_agent import InitialGoalPlan

    captured = {}

    async def fake_plan(model_session, user_text, *, conversation=None, memory_reference=None):
        captured["memory"] = memory_reference
        return InitialGoalPlan("ok", ("子目标",))

    monkeypatch.setattr(goal_session, "plan_initial_subgoals", fake_plan)

    class BrokenWorld:
        def bind(self, _text):
            raise RuntimeError("sqlite locked")

    driver = object.__new__(goal_session.GoalSessionDriver)
    driver.session = SimpleNamespace(_world_memory=BrokenWorld())
    driver.model_session = SimpleNamespace()

    await driver._plan_initial_subgoals("成为宗师")
    assert captured["memory"]["status"] == "failed"
    assert "sqlite locked" in captured["memory"]["error"]
