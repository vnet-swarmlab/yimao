import asyncio
import json
from types import SimpleNamespace

import pytest

from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.goal_agent import GoalAgent, InitialGoalPlan
from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
from sn_agent.runtime.goal.model_goal_reviewer import (
    _fast_review_shape,
    review_goal_with_model,
    review_user_reply_with_model,
)
from sn_agent.runtime.goal.observation_store import StoredEvidence, StoredObservation
from sn_agent.runtime.trace import AgentStep


@pytest.mark.asyncio
async def test_ordinary_handoff_uses_bounded_fast_reflection(tmp_path):
    class Provider:
        def __init__(self):
            self.calls = []

        async def chat_stream_with_retry(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return SimpleNamespace(content=json.dumps({
                "outcome": "completed",
                "current_goal_status": "satisfied",
                "completion_evidence_refs": ["step:1"],
                "reflection": "连接阶段已经完成",
                "next_goal_id": "g2",
            }, ensure_ascii=False))

    provider = Provider()
    defaults = SimpleNamespace(
        model="test-model", provider_retry_mode="never",
        goal_fast_reflection_max_tokens=4096, goal_reflection_max_tokens=32768,
    )
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("完成体验", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["确认连接", "进入游戏"])
    authorization = goal.dispatch("g1", "确认连接")
    observation = StoredObservation(
        report_id="obs-fast", authorization_id=authorization.authorization_id,
        summary="连接成功，见 step:1", extras={"report_kind": "handoff"},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert decision.kind == "completed"
    assert decision.next_goal_id == "g2"
    # Fast review does not let the model rewrite an existing goal's instruction.
    assert decision.next_instruction == "进入游戏"
    assert len(provider.calls) == 1
    messages, kwargs = provider.calls[0]
    assert kwargs["caller"] == "goal_fast_reflection"
    assert kwargs["max_tokens"] == 4096
    context = json.loads(messages[1]["content"])
    assert context["review_mode"] == "ordinary_fast_completion"
    assert context["current_goal"]["goal_id"] == "g1"
    assert [item["goal_id"] for item in context["existing_next_goal_candidates"]] == ["g2"]
    assert "goal_tree" not in context
    assert "不要在快速复盘中设计路线、生成建议或讨论记忆" in messages[0]["content"]


def test_pending_next_goal_skips_fast_reflection(tmp_path):
    goal = GoalAgent.for_task("完成体验", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["确认连接", "成为宗师"])
    authorization = goal.dispatch("g1", "确认连接")
    observation = StoredObservation(
        report_id="obs-pending", authorization_id=authorization.authorization_id,
        summary="连接成功，见 step:1", extras={"report_kind": "handoff"},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )
    assert _fast_review_shape(goal, observation) is not None
    goal.runtime.tree.get("g2").goal_type = "pending"  # as the planner stores a planned-ahead leaf
    assert _fast_review_shape(goal, observation) is None


@pytest.mark.asyncio
async def test_fast_reflection_can_decline_into_full_review(tmp_path):
    responses = iter([
        SimpleNamespace(content=json.dumps({
            "outcome": "full_review",
            "reflection": "报告需要完整复盘",
        }, ensure_ascii=False)),
        SimpleNamespace(content=json.dumps({
            "outcome": "completed",
            "current_goal_status": "satisfied",
            "completion_evidence_refs": ["step:1"],
            "reflection": "完整复盘确认第一阶段完成",
            "next_goal_id": "g2",
            "next_instruction": "执行第二阶段",
        }, ensure_ascii=False)),
    ])

    class Provider:
        def __init__(self):
            self.calls = []

        async def chat_stream_with_retry(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return next(responses)

    provider = Provider()
    defaults = SimpleNamespace(
        model="test-model", provider_retry_mode="never",
        goal_fast_reflection_max_tokens=2048, goal_reflection_max_tokens=32768,
    )
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("完成两阶段", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["第一阶段", "第二阶段"])
    authorization = goal.dispatch("g1", "第一阶段")
    observation = StoredObservation(
        report_id="obs-fallback", authorization_id=authorization.authorization_id,
        summary="第一阶段结果需要进一步判断，见 step:1",
        extras={"report_kind": "handoff"},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert decision.kind == "completed" and decision.next_goal_id == "g2"
    assert [kwargs["caller"] for _, kwargs in provider.calls] == [
        "goal_fast_reflection", "goal_reflection",
    ]
    assert '"goal_tree"' not in provider.calls[0][0][1]["content"]
    assert '"goal_tree"' in provider.calls[1][0][1]["content"]


@pytest.mark.asyncio
async def test_fast_reflection_closes_prerequisite_phase_and_resumes_existing_goal(tmp_path):
    class Provider:
        async def chat_stream_with_retry(self, _messages, **kwargs):
            assert kwargs["caller"] == "goal_fast_reflection"
            return SimpleNamespace(content=json.dumps({
                "outcome": "completed",
                "current_goal_status": "satisfied",
                "completion_evidence_refs": ["step:1"],
                "reflection": "前置条件及其最后阶段均已完成",
                "completed_parent_goal_ids": ["g3"],
                "next_goal_id": "g1",
            }, ensure_ascii=False))

    defaults = SimpleNamespace(
        model="test-model", provider_retry_mode="never",
        goal_fast_reflection_max_tokens=4096, goal_reflection_max_tokens=32768,
    )
    session = SimpleNamespace(
        _provider=Provider(),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("完成原任务", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["原任务", "后续任务"])
    prerequisite_phase = goal.runtime.tree.add_auxiliary_goal("恢复前置条件", "g1")
    assert prerequisite_phase == "g3"
    goal.runtime.tree.get("g3").goal_type = "phase"
    leaf = goal.runtime.tree.add_goal("完成恢复的最后一步", "g3", "requires")
    assert leaf == "g4"
    goal.runtime.tree.set_focus("g4")
    authorization = goal.dispatch("g4", "完成恢复的最后一步")
    observation = StoredObservation(
        report_id="obs-resume", authorization_id=authorization.authorization_id,
        summary="恢复条件已经满足，见 step:1", extras={"report_kind": "handoff"},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)
    review = goal.receive_observation(observation, decision=decision)

    assert decision.next_goal_id == "g1"
    assert [item.goal_id for item in decision.parent_completions] == ["g3"]
    assert goal.runtime.tree.get("g4").status == "completed"
    assert goal.runtime.tree.get("g3").status == "completed"
    assert goal.runtime.tree.get("g1").status == "open"
    assert review.next_goal_id == "g1"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_fields", [
    {"outcome": outcome, "current_goal_status": status}
    for outcome, statuses in (
        ("root_completed", ("blocked", "needs_more_evidence")),
        ("completed", ("blocked", "needs_more_evidence")),
        ("blocked", ("satisfied", "needs_more_evidence")),
        ("continue", ("blocked",)),
    )
    for status in statuses
] + [
    {"outcome": outcome, "current_goal_status": "satisfied",
     "next_goal_id": "g1", "next_instruction": "执行下一阶段", "new_subgoals": []}
    for outcome in ("completed", "continue")
] + [
    {"outcome": "root_completed", "current_goal_status": "satisfied", **continuation}
    for continuation in (
        {"next_goal_id": "g2"},
        {"next_instruction": "完成一次训练"},
        {"new_subgoals": [{
            "description": "完成一次训练", "parent_id": "g0", "local_id": "train",
            "goal_type": "current",
        }]},
    )
])
async def test_terminal_contradiction_is_repaired_before_next_action_dispatch(tmp_path, invalid_fields):
    await _exercise_terminal_reflection(tmp_path, invalid_fields, repair=True)


@pytest.mark.asyncio
async def test_repeated_root_completed_blocked_preserves_goal_for_review(tmp_path):
    await _exercise_terminal_reflection(
        tmp_path, {"outcome": "root_completed", "current_goal_status": "blocked"}, repair=False,
    )


@pytest.mark.asyncio
async def test_repeated_dispatch_of_completed_current_returns_control_to_action(tmp_path):
    await _exercise_terminal_reflection(
        tmp_path, {"outcome": "completed", "current_goal_status": "satisfied",
                   "next_goal_id": "g1", "next_instruction": "执行下一阶段",
                   "new_subgoals": []}, repair=False,
    )


@pytest.mark.asyncio
async def test_consistent_blocked_reflection_remains_a_legitimate_pause(tmp_path):
    await _exercise_terminal_reflection(
        tmp_path, {"outcome": "blocked", "current_goal_status": "blocked"}, repair=False,
        valid_block=True,
    )


async def _exercise_terminal_reflection(tmp_path, invalid_fields, *, repair, valid_block=False):
    """Exercise model repair, persistent state, and dispatch together at a handoff."""
    raw = json.dumps({
        "reflection": "当前必须等待外部条件" if valid_block else "规划交付即终极目标完成",
        "completion_evidence_refs": ["step:1"],
        **invalid_fields,
    }, ensure_ascii=False)
    repaired = json.dumps({
        "outcome": "completed", "current_goal_status": "satisfied",
        "reflection": "路线完成，但尚未实际成长；继续训练",
        "completion_evidence_refs": ["step:1"],
        "next_goal_id": "g2", "next_instruction": "完成一次训练",
    }, ensure_ascii=False)

    class Provider:
        def __init__(self):
            self.calls = []

        async def chat_stream_with_retry(self, messages, **_kwargs):
            # Invalid replies must never close the current goal before repair.
            assert orchestrator.goal_agent.runtime.tree.get("g1").status == "open"
            self.calls.append(messages)
            return SimpleNamespace(content=repaired if repair and len(self.calls) > 1 else raw)

    provider = Provider()
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(
            model="test-model", provider_retry_mode="never",
        ))),
    )

    async def decide(goal, observation):
        return await review_goal_with_model(session, goal, observation)

    async def action(_authorization):
        orchestrator.recorder.append_step(AgentStep(
            step=1, timestamp="2026-09-07T03:15:16Z", action="write_file", reasoning="",
            working_memory="仍为新手", environment_response="路线已保存", action_status="success",
        ))
        return "路线已保存，仍为新手，建议开始训练", ("step:1",), {
            "active_environment_resources": [{"process_id": "proc-live", "status": "running"}],
        }

    orchestrator = GoalActionOrchestrator.for_task(
        "成长为顶级高手", run_dir=tmp_path, action_executor=action, async_decide=decide,
    )
    await orchestrator.start(
        "成长为顶级高手",
        initial_subgoals=InitialGoalPlan("先规划再训练", ("制定成长路线", "完成一次训练"), "{}"),
    )
    report = await orchestrator.run_action_turn()
    tree = orchestrator.goal_agent.runtime.tree
    assert tree.get("g0").status == "open"
    records = [json.loads(line) for line in (tmp_path / "goal_model_attempts.jsonl").read_text().splitlines()]
    if valid_block:
        assert len(provider.calls) == 1
        assert records[0]["success"] is True
        assert orchestrator.latest_review.kind == "blocked"
        assert tree.get("g1").status == "blocked"
        return
    assert records[0]["success"] is False
    assert records[0]["error"] in provider.calls[1][-1]["content"]
    if repair:
        assert len(provider.calls) == 2
        assert records[1]["success"] is True
        assert orchestrator.latest_review.kind == "dispatch"
        assert orchestrator.latest_review.authorization.goal_id == "g2"
        assert tree.get("g1").status == "completed"
    else:
        assert len(provider.calls) == 3
        assert all(not record["success"] for record in records)
        assert orchestrator.latest_review.kind == "action_autonomous"
        assert tree.get("g1").status == "open"
        persisted = json.loads((tmp_path / "action_handoff.json").read_text())
        assert persisted["latest_report"]["report_id"] == report.report_id
        assert persisted["latest_report"]["extras"]["active_environment_resources"][0]["status"] == "running"


@pytest.mark.asyncio
async def test_model_reviewer_receives_tree_and_evidence_and_returns_next_authorization(tmp_path):
    class Provider:
        def __init__(self):
            self.calls = []

        async def chat_stream_with_retry(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return SimpleNamespace(content=(
                '{"outcome":"completed","current_goal_status":"satisfied",'
                '"completion_evidence_refs":["step:1"],"reflection":"连接已由证据确认",'
                '"action_advisory":"重复流程稳定后，可自行评估 run-local 自动化",'
                '"next_goal_id":"g2","next_instruction":"根据登录提示进入游戏"}'
            ))

    provider = Provider()
    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("最终目标", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["确认连接", "进入游戏"])
    observation = StoredObservation(
        report_id="obs-1",
        authorization_id="auth-1",
        summary="已收到登录提示",
        extras={},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert decision.kind == "completed"
    assert decision.next_goal_id == "g2"
    assert decision.next_instruction == "根据登录提示进入游戏"
    assert decision.action_advisory == "重复流程稳定后，可自行评估 run-local 自动化"
    messages, kwargs = provider.calls[0]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "step:1" in messages[1]["content"]
    assert "已收到登录提示" in messages[1]["content"]
    assert "parent_id 都是必填字符串，绝不能为 null" in messages[0]["content"]
    assert 'parent_id="g9"' in messages[0]["content"]
    assert "action_advisory" in messages[0]["content"]
    assert "当前 run 内不存在可执行的调查、恢复、替代或前置" in messages[0]["content"]
    assert "needs_more_evidence" in messages[0]["content"]
    assert kwargs["max_tokens"] == 32768


@pytest.mark.asyncio
async def test_first_review_can_decide_from_prefetched_citation_without_lookup(tmp_path):
    receipt = "开始核对\n" + "中间返回内容" * 70 + "\n完整验收回执：连接已建立，仍需进入游戏"
    history = tmp_path / "history.jsonl"
    history.write_text(json.dumps({
        "step": 1, "action": json.dumps([{"tool": "write_stdin", "arguments": {"chars": "probe\n"}}]),
        "environment_response": receipt, "action_status": "ok",
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    before = history.read_bytes()
    calls = []

    class Provider:
        async def chat_stream_with_retry(self, messages, **kwargs):
            calls.append(messages)
            context = json.loads(messages[1]["content"])
            evidence = context["observation"]["extras"]["latest_observations"]
            assert len(evidence) == 1
            assert evidence[0]["observation_excerpt"] == receipt
            assert context["observation"]["extras"]["evidence_event_index"][0]["record_hash"]
            assert "先对 Action handoff 做轻量一致性检查" in messages[0]["content"]
            assert "默认采信 Action" in messages[0]["content"]
            assert "不要为复算同一个结论而逐条重放全部事件" in messages[0]["content"]
            return SimpleNamespace(content=json.dumps({
                "outcome": "completed", "current_goal_status": "satisfied",
                "completion_evidence_refs": ["step:1"], "reflection": "回执确认连接建立",
                "next_goal_id": "g2", "next_instruction": "进入游戏",
            }, ensure_ascii=False))

    session = SimpleNamespace(_provider=Provider(), config=SimpleNamespace(agents=SimpleNamespace(
        defaults=SimpleNamespace(model="test-model", provider_retry_mode="never"),
    )))
    goal = GoalAgent.for_task("完成体验", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["建立连接", "进入游戏"])
    observation = StoredObservation("obs-prefetch", "auth-prefetch", "连接结果见 step:1", {}, (
        StoredEvidence("step:1", True, "trace references verified"),
    ))

    decision = await review_goal_with_model(session, goal, observation)

    assert len(calls) == 1
    assert decision.kind == "completed" and decision.next_goal_id == "g2"
    assert history.read_bytes() == before
    assert observation.extras == {}


@pytest.mark.asyncio
async def test_model_reviewer_can_request_one_bounded_run_evidence_lookup(tmp_path):
    (tmp_path / "memory.md").write_text(
        "报告之后才写入的状态 FUTURE_STATE_MUST_NOT_LEAK",
        encoding="utf-8",
    )
    # Retrieval at report step 9 must use the recorded earlier receipt, not
    # the mutable memory file as if it existed when the report was produced.
    (tmp_path / "history.jsonl").write_text(json.dumps({
        "step": 2, "action": json.dumps([{"tool": "write_stdin", "arguments": {"chars": "help portal\n"}}]),
        "environment_response": "旅行帮助：portal sect-alpha 可以到达门派区域。",
        "action_status": "ok",
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    responses = iter([
        SimpleNamespace(content=(
            '{"mode":"search","evidence_queries":["portal","门派区域"],'
            '"reflection":"Action 连续尝试没有进展，需要查找已发现的旅行能力"}'
        )),
        SimpleNamespace(content=(
            '{"mode":"reflect","evidence_queries":[],"outcome":"continue",'
            '"current_goal_status":"needs_more_evidence",'
            '"completion_evidence_refs":[],"reflection":"找到相关历史证据",'
            '"action_advisory":"历史记录已验证 portal sect-alpha；可结合现场情况尝试，若不适用则回报结果。",'
            '"next_goal_id":"g1","next_instruction":"抵达可辨识的门派区域"}'
        )),
    ])

    class Provider:
        def __init__(self):
            self.calls = []

        async def chat_stream_with_retry(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return next(responses)

    provider = Provider()
    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("抵达目标区域", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["抵达可辨识的门派区域"])
    observation = StoredObservation(
        report_id="obs-stalled",
        authorization_id="auth-stalled",
        summary="多次尝试不同方向仍回到原处，当前路线假设可能不成立。",
        extras={"recent_evidence": [{"step": 9, "observation": "方向没有出路"}]},
        evidence=(StoredEvidence("step:9", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert len(provider.calls) == 2
    second_messages = provider.calls[1][0]
    assert "<goal_evidence_lookup>" in second_messages[-1]["content"]
    assert "memory.md" in second_messages[-1]["content"]
    assert "portal sect-alpha" in second_messages[-1]["content"]
    assert "FUTURE_STATE_MUST_NOT_LEAK" not in second_messages[-1]["content"]
    assert decision.kind == "continue"
    assert "portal sect-alpha" in decision.action_advisory


def consultation_case(tmp_path, provider, **settings):
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(
            model="test-model", provider_retry_mode="never", **settings,
        ))),
    )
    goal = GoalAgent.for_task("抵达目标门派，遵守用户约束", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["抵达可辨识的门派区域"])
    authorization = goal.dispatch("g1", "抵达可辨识的门派区域")
    observation = StoredObservation(
        report_id="obs-consult", authorization_id=authorization.authorization_id,
        summary="入口无法确认，请分析既有回执。",
        extras={"report_kind": "consultation"},
        evidence=(StoredEvidence("step:12", True, "trace references verified"),),
    )
    return session, goal, observation


def consultation_reply(**kwargs):
    return {
        "mode": "reflect", "outcome": "continue",
        "current_goal_status": "needs_more_evidence", "reflection": "先核实入口",
        "action_advisory": "核实已记录的旅行帮助。",
        "next_goal_id": "g1", "next_instruction": "抵达可辨识的门派区域",
        "discussion_summary": "入口未明；先核对既有旅行能力。", **kwargs,
    }


@pytest.mark.asyncio
async def test_consultation_uses_formal_context_including_user_constraints_and_ledger(tmp_path):
    from sn_agent.runtime.ledger.store import LedgerStore, Op

    ledger = LedgerStore(tmp_path)
    ledger.apply([Op("append_anchor", {"text": "不得使用未经验证的入口"})], writer="user", step=0)
    calls = []

    class Provider:
        async def chat_stream_with_retry(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return SimpleNamespace(content=json.dumps(consultation_reply(), ensure_ascii=False))

    session, goal, observation = consultation_case(tmp_path, Provider())
    decision = await review_goal_with_model(session, goal, observation)

    assert len(calls) == 1
    messages, kwargs = calls[0]
    context = json.loads(messages[1]["content"])
    assert context["goal_tree"]["root_id"] == "g0"
    assert "遵守用户约束" in json.dumps(context["goal_tree"], ensure_ascii=False)
    assert "task_requirements" in context
    assert "不得使用未经验证的入口" in json.dumps(context["anchor"], ensure_ascii=False)
    assert "ledger" in context and "communications" in context
    assert context["observation"]["extras"]["report_kind"] == "consultation"
    assert kwargs["caller"] == "goal_reflection"
    assert kwargs["max_tokens"] == 32768
    assert decision.consultation_escalated
    assert decision.kind == "continue" and decision.next_goal_id == "g1"
    assert decision.discussion_summary == "入口未明；先核对既有旅行能力。"
    assert observation.extras == {"report_kind": "consultation"}


@pytest.mark.asyncio
async def test_consultation_can_lookup_missing_run_evidence_before_formal_decision(tmp_path):
    (tmp_path / "history.jsonl").write_text(json.dumps({
        "step": 2, "action": "help travel", "environment_response": "旅行帮助：入口需要通行证。",
        "action_status": "ok",
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    calls = []
    responses = iter([
        {"mode": "search", "evidence_queries": ["step:2"], "reflection": "补查入口帮助"},
        consultation_reply(action_advisory="回执确认入口需要通行证，先核实领取条件。"),
    ])

    class Provider:
        async def chat_stream_with_retry(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return SimpleNamespace(content=json.dumps(next(responses), ensure_ascii=False))

    session, goal, observation = consultation_case(tmp_path, Provider())
    decision = await review_goal_with_model(session, goal, observation)

    assert len(calls) == 2
    assert "<goal_evidence_lookup>" in calls[1][0][-1]["content"]
    assert "入口需要通行证" in calls[1][0][-1]["content"]
    assert decision.consultation_escalated
    assert "通行证" in decision.action_advisory


@pytest.mark.asyncio
async def test_consultation_ignores_retired_quick_timeout_and_budget(tmp_path):
    class Provider:
        async def chat_stream_with_retry(self, _messages, **kwargs):
            assert kwargs["max_tokens"] == 8192
            await asyncio.sleep(0.02)
            return SimpleNamespace(content=json.dumps(consultation_reply(), ensure_ascii=False))

    session, goal, observation = consultation_case(
        tmp_path, Provider(), goal_consultation_timeout_seconds=0.001,
        goal_consultation_max_tokens=128, goal_reflection_max_tokens=8192,
    )
    decision = await review_goal_with_model(session, goal, observation)
    assert decision.kind == "continue"
    assert decision.action_advisory == "核实已记录的旅行帮助。"


@pytest.mark.asyncio
@pytest.mark.parametrize("content,reasoning", [
    ("先核对入口再决定下一步。", ""),
    ("", "先核对入口再决定下一步。"),
    ('{"mode":"advise","message":"先核对入口"}', ""),
])
async def test_consultation_requires_valid_formal_decision_and_retries(tmp_path, content, reasoning):
    from sn_agent.runtime.goal.structured_output import StructuredOutputError

    calls = []

    class Provider:
        async def chat_stream_with_retry(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return SimpleNamespace(content=content, finish_reason="stop", reasoning_content=reasoning)

    session, goal, observation = consultation_case(tmp_path, Provider())
    before = goal.runtime.tree.to_dict()
    with pytest.raises(StructuredOutputError) as failure:
        await review_goal_with_model(session, goal, observation)
    assert len(calls) == len(failure.value.attempts) == 3
    assert goal.runtime.tree.to_dict() == before


@pytest.mark.asyncio
async def test_model_reviewer_allows_evidence_backed_domain_commands_only_in_advisory(tmp_path):
    raw = (
        '{"outcome":"continue","current_goal_status":"needs_more_evidence",'
        '"completion_evidence_refs":[],"reflection":"需要现场验证",'
        '"action_advisory":"观察记录支持尝试 portal sect-alpha，但是否采用由 Action 根据现场决定。",'
        '"next_goal_id":"g1","next_instruction":"抵达可辨识的门派区域"}'
    )

    class Provider:
        def __init__(self):
            self.messages = None

        async def chat_stream_with_retry(self, messages, **_kwargs):
            self.messages = messages
            return SimpleNamespace(content=raw)

    provider = Provider()
    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("抵达目标区域", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["抵达可辨识的门派区域"])
    observation = StoredObservation(
        report_id="obs-1", authorization_id="auth-1",
        summary="已确认 portal sect-alpha 是游戏内领域指令。", extras={}, evidence=(),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert decision.action_advisory.startswith("观察记录支持尝试")
    system_prompt = provider.messages[0]["content"]
    assert "已有证据支持的具体领域操作或环境指令" in system_prompt
    assert "不得表述为必须执行" in system_prompt


@pytest.mark.asyncio
async def test_ask_user_needs_no_preplanned_next_goal_and_reply_gets_a_second_reflection(tmp_path):
    responses = iter([
        SimpleNamespace(content=(
            '{"outcome":"ask_user","current_goal_status":"satisfied",'
            '"completion_evidence_refs":["step:1"],'
            '"reflection":"世界已到选择边界，需要用户决定",'
            '"question":"要继续当前方向吗？","next_goal_id":null,'
            '"next_instruction":null,"new_subgoals":[]}'
        )),
        SimpleNamespace(content=(
            '{"outcome":"continue","current_goal_status":"needs_more_evidence",'
            '"completion_evidence_refs":[],"reflection":"用户要求继续当前方向",'
            '"question":null,"next_goal_id":"g1",'
            '"next_instruction":"取得下一项可验证结果","new_subgoals":[]}'
        )),
    ])

    class Provider:
        def __init__(self):
            self.calls = []

        async def chat_stream_with_retry(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return next(responses)

    provider = Provider()
    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("完成终极目标", run_dir=tmp_path, handoff=handoff)
    goal.prepare_initial_goal(["确认当前边界"])
    task = goal.dispatch("g1", "确认当前边界")
    observation = StoredObservation(
        report_id="obs-1", authorization_id=task.authorization_id,
        summary="已经到达选择边界", extras={},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    ask_decision = await review_goal_with_model(session, goal, observation)
    assert ask_decision.kind == "ask"
    assert ask_decision.next_goal_id is None
    assert ask_decision.expansions == ()
    assert ask_decision.user_question == "要继续当前方向吗？"

    from sn_agent.runtime.goal.action_handoff import AskUserContext
    ask = AskUserContext(
        "ask-1", "g1", "obs-1", ask_decision.reflection,
        ask_decision.user_question,
    )
    reply_decision = await review_user_reply_with_model(
        session, goal, observation, ask, "继续",
    )

    assert reply_decision.kind == "continue"
    second_messages = provider.calls[1][0]
    assert '"user_reply": "继续"' in second_messages[1]["content"]
    assert '"question": "要继续当前方向吗？"' in second_messages[1]["content"]
    assert "Ask-User 后的第二次 Goal 反思" in second_messages[0]["content"]


@pytest.mark.asyncio
async def test_model_reviewer_repairs_a_non_json_first_response(tmp_path):
    responses = iter([
        SimpleNamespace(content="当前目标已经完成", finish_reason="stop"),
        SimpleNamespace(content=(
            '{"outcome":"root_completed","current_goal_status":"satisfied",'
            '"completion_evidence_refs":["step:1"],"reflection":"终极目标已完成",'
            '"next_goal_id":null,"next_instruction":null}'
        ), finish_reason="stop"),
    ])

    class Provider:
        def __init__(self):
            self.calls = []

        async def chat_stream_with_retry(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return next(responses)

    provider = Provider()
    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("确认世界状态", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["进入世界"])
    goal.dispatch("g1", "进入世界")
    observation = StoredObservation(
        report_id="obs-1", authorization_id=goal.handoff.active_authorization.authorization_id,
        summary="已经进入世界", extras={},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert decision.kind == "root_completed"
    assert len(provider.calls) == 2
    records = (tmp_path / "goal_model_attempts.jsonl").read_text().splitlines()
    assert len(records) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("goal_budget", [32768, 24576])
async def test_model_reviewer_recovers_empty_length_with_compact_goal_context(tmp_path, goal_budget):
    responses = iter([
        SimpleNamespace(
            content="", finish_reason="length",
            usage={"prompt_tokens": 500, "completion_tokens": goal_budget},
            thinking_blocks=[{"type": "thinking"}],
        ),
        SimpleNamespace(content=(
            '{"mode":"reflect","outcome":"root_completed",'
            '"current_goal_status":"satisfied",'
            '"completion_evidence_refs":["step:1"],'
            '"reflection":"终极目标已由证据完成",'
            '"next_goal_id":null,"next_instruction":null}'
        ), finish_reason="stop", usage={"completion_tokens": 80}),
    ])

    class Provider:
        def __init__(self):
            self.calls = []

        async def chat_stream_with_retry(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return next(responses)

    provider = Provider()
    defaults = SimpleNamespace(
        model="test-model", provider_retry_mode="never", max_tokens=8192,
        goal_reflection_max_tokens=goal_budget,
    )
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("确认世界状态", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["进入世界"])
    goal.dispatch("g1", "进入世界")
    observation = StoredObservation(
        report_id="obs-1",
        authorization_id=goal.handoff.active_authorization.authorization_id,
        summary="已经进入世界",
        extras={"environment_session_state": "live"},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert decision.kind == "root_completed"
    assert len(provider.calls) == 2
    first_messages, first_kwargs = provider.calls[0]
    second_messages, second_kwargs = provider.calls[1]
    assert '"goal_tree"' in first_messages[1]["content"]
    assert '"goal_tree"' not in second_messages[1]["content"]
    assert '"active_goal_branch"' in second_messages[1]["content"]
    assert '"recovery_mode": "blank_length"' in second_messages[1]["content"]
    assert "紧凑恢复路径" in second_messages[0]["content"]
    assert first_kwargs["max_tokens"] == goal_budget
    assert second_kwargs["max_tokens"] == goal_budget * 2
    assert second_kwargs["reasoning_effort"] is None
    assert defaults.max_tokens == 8192

    records = [
        json.loads(line)
        for line in (tmp_path / "goal_model_attempts.jsonl").read_text().splitlines()
    ]
    assert records[0]["request_mode"] == "normal"
    assert records[0]["usage"]["completion_tokens"] == goal_budget
    assert records[0]["requested_max_tokens"] == goal_budget
    assert records[1]["request_mode"] == "blank_length_recovery"
    assert records[1]["requested_max_tokens"] == goal_budget * 2


@pytest.mark.asyncio
async def test_model_reviewer_derives_completion_from_the_current_goal_assessment(tmp_path):
    """A contradictory `continue` label must not override a satisfied assessment."""
    raw = (
        '{"outcome":"continue","current_goal_status":"satisfied",'
        '"completion_evidence_refs":["step:1"],'
        '"reflection":"连接目标已经满足，下一步登录",'
        '"next_goal_id":"g2","next_instruction":"完成角色登录"}'
    )

    class Provider:
        async def chat_stream_with_retry(self, _messages, **_kwargs):
            return SimpleNamespace(content=raw)

    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=Provider(),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("成为高手", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["确认连接", "完成角色登录"])
    observation = StoredObservation(
        report_id="obs-1",
        authorization_id="auth-1",
        summary="已收到登录提示",
        extras={},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert decision.kind == "completed"
    assert decision.current_goal_satisfied is True
    assert decision.completion_evidence_refs == ("step:1",)
    assert decision.raw_model_response == raw


@pytest.mark.asyncio
async def test_model_reviewer_preserves_recovery_subgoal_when_direct_path_is_blocked(tmp_path):
    """A recoverable blocked path must continue through its nominated leaf."""
    raw = (
        '{"outcome":"continue","current_goal_status":"blocked",'
        '"completion_evidence_refs":[],"reflection":"直接路径失效，但可以先恢复条件",'
        '"next_goal_id":null,"next_instruction":"恢复继续执行所需的基本条件",'
        '"new_subgoals":['
        '{"description":"恢复阶段","parent_id":"g1","relation":"recovers",'
        '"local_id":"recovery_phase","goal_type":"phase"},'
        '{"description":"恢复继续执行所需的基本条件","parent_id":"recovery_phase",'
        '"relation":"requires","local_id":"recovery_current","goal_type":"current"}]}'
    )

    class Provider:
        async def chat_stream_with_retry(self, _messages, **_kwargs):
            return SimpleNamespace(content=raw)

    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=Provider(),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("完成长期目标", run_dir=tmp_path, handoff=handoff)
    goal.prepare_initial_goal(["完成当前执行目标"])
    task = goal.dispatch("g1", "完成当前执行目标")
    observation = StoredObservation(
        report_id="obs-recoverable",
        authorization_id=task.authorization_id,
        summary="直接路径失效，但现场仍有恢复办法。",
        extras={},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)
    review = goal.receive_observation(observation, decision=decision)

    assert decision.kind == "continue"
    assert [item.local_id for item in decision.expansions] == [
        "recovery_phase", "recovery_current",
    ]
    assert review.kind == "continue"
    assert review.next_instruction == "恢复继续执行所需的基本条件"
    assert goal.runtime.tree.get("g1").status == "open"


@pytest.mark.asyncio
async def test_stalled_review_switches_to_an_open_sibling_and_repairs_a_phase_target(tmp_path):
    """continue + next_goal_id leaves a stalled goal; an undispatchable target is re-asked."""
    goal = GoalAgent.for_task("查明三件事", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["查明甲", "查明乙", "查明丙"])
    first, phase, leaf = goal.runtime.tree.children(goal.runtime.tree.root_id)
    phase.goal_type = "phase"
    task = goal.dispatch(first.goal_id, first.description)

    def raw(target):
        return json.dumps({
            "outcome": "continue", "current_goal_status": "needs_more_evidence",
            "completion_evidence_refs": ["step:1"], "reflection": "同一路线连续停滞，换并列目标",
            "next_goal_id": target, "next_instruction": leaf.description, "new_subgoals": [],
        }, ensure_ascii=False)

    replies = [raw(phase.goal_id), raw(leaf.goal_id)]

    class Provider:
        async def chat_stream_with_retry(self, _messages, **_kwargs):
            return SimpleNamespace(content=replies.pop(0))

    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=Provider(), config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    observation = StoredObservation(
        report_id="obs-stalled", authorization_id=task.authorization_id, summary="长期停滞",
        extras={"background_review": {"reason": "stalled", "evidence_refs": ["step:1"]}},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)
    review = goal.receive_observation(observation, decision=decision)

    assert not replies
    assert review.next_goal_id == leaf.goal_id
    assert goal.runtime.tree.focused_goal_id == leaf.goal_id
    assert goal.runtime.tree.get(first.goal_id).status == "open"


@pytest.mark.asyncio
async def test_model_reviewer_keeps_a_true_block_without_a_continuation(tmp_path):
    raw = (
        '{"outcome":"blocked","current_goal_status":"blocked",'
        '"completion_evidence_refs":[],"reflection":"必须等待外部条件变化",'
        '"next_goal_id":null,"next_instruction":null,"new_subgoals":[]}'
    )

    class Provider:
        async def chat_stream_with_retry(self, _messages, **_kwargs):
            return SimpleNamespace(content=raw)

    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=Provider(),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("完成长期目标", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["等待不可控外部事件"])

    decision = await review_goal_with_model(
        session,
        goal,
        StoredObservation(
            report_id="obs-blocked", authorization_id="auth-blocked",
            summary="当前 run 内没有可执行动作。", extras={}, evidence=(),
        ),
    )

    assert decision.kind == "blocked"
    assert decision.expansions == ()


@pytest.mark.asyncio
async def test_model_reviewer_repairs_blocked_outcome_that_contains_a_next_goal(tmp_path):
    responses = iter([
        SimpleNamespace(content=(
            '{"outcome":"blocked","current_goal_status":"blocked",'
            '"completion_evidence_refs":[],"reflection":"存在恢复路径",'
            '"next_goal_id":"g1","next_instruction":"验证恢复路径",'
            '"new_subgoals":[]}'
        )),
        SimpleNamespace(content=(
            '{"outcome":"continue","current_goal_status":"needs_more_evidence",'
            '"completion_evidence_refs":[],"reflection":"继续验证恢复路径",'
            '"next_goal_id":"g1","next_instruction":"验证恢复路径",'
            '"new_subgoals":[]}'
        )),
    ])

    class Provider:
        def __init__(self):
            self.calls = 0

        async def chat_stream_with_retry(self, _messages, **_kwargs):
            self.calls += 1
            return next(responses)

    provider = Provider()
    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("完成长期目标", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["验证恢复路径"])

    decision = await review_goal_with_model(
        session,
        goal,
        StoredObservation(
            report_id="obs-conflict", authorization_id="auth-conflict",
            summary="存在可执行恢复路径。", extras={}, evidence=(),
        ),
    )

    assert provider.calls == 2
    assert decision.kind == "continue"
    assert decision.next_instruction == "验证恢复路径"


@pytest.mark.asyncio
async def test_model_reviewer_extracts_step_ids_from_verbose_evidence_text(tmp_path):
    """A verbose model citation must not pause an otherwise valid next Current Goal."""
    raw = (
        '{"outcome":"completed","current_goal_status":"satisfied",'
        '"completion_evidence_refs":["verified evidence: step:7 through step:20 (details)"],'
        '"reflection":"当前目标完成","next_goal_id":null,'
        '"next_instruction":"了解下一阶段成长机制",'
        '"new_subgoals":[{"description":"了解下一阶段成长机制",'
        '"parent_id":"g0","relation":"follows",'
        '"local_id":"current_1","goal_type":"current"}]}'
    )

    class Provider:
        async def chat_stream_with_retry(self, _messages, **_kwargs):
            return SimpleNamespace(content=raw)

    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=Provider(),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("长期目标", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["完成当前阶段"])
    observation = StoredObservation(
        report_id="obs-1", authorization_id="task-1", summary="阶段完成", extras={},
        evidence=(
            StoredEvidence("step:7", True, "trace references verified"),
            StoredEvidence("step:20", True, "trace references verified"),
        ),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert decision.completion_evidence_refs == ("step:7", "step:20")


@pytest.mark.asyncio
async def test_model_reviewer_normalizes_relation_alias_and_forbids_guessed_new_id(tmp_path):
    raw = (
        '{"outcome":"completed","current_goal_status":"satisfied",'
        '"completion_evidence_refs":["step:1"],"reflection":"连接完成",'
        '"next_goal_id":"g2","next_instruction":"根据真实提示继续",'
        '"new_subgoals":[{"description":"进入可交互游戏场景",'
        '"parent_id":"g0","relation":"continues",'
        '"local_id":"current_1","goal_type":"current"}]}'
    )

    class Provider:
        async def chat_stream_with_retry(self, _messages, **_kwargs):
            return SimpleNamespace(content=raw)

    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=Provider(),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("成为高手", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["确认连接"])
    observation = StoredObservation(
        report_id="obs-1", authorization_id="auth-1", summary="已连接", extras={},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert decision.next_goal_id is None
    assert decision.expansions[0].relation == "follows"


@pytest.mark.asyncio
async def test_model_reviewer_does_not_apply_a_credential_keyword_gate(tmp_path):
    raw = (
        '{"outcome":"completed","current_goal_status":"satisfied",'
        '"completion_evidence_refs":["step:1"],"reflection":"连接完成",'
        '"next_goal_id":null,"next_instruction":"生成固定密码并记录用户名与密码",'
        '"new_subgoals":[{"description":"完成角色登录","parent_id":"g0",'
        '"relation":"follows","local_id":"current_1","goal_type":"current"}]}'
    )

    class Provider:
        async def chat_stream_with_retry(self, _messages, **_kwargs):
            return SimpleNamespace(content=raw)

    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=Provider(),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("成为高手", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["确认连接"])
    observation = StoredObservation(
        report_id="obs-1", authorization_id="auth-1", summary="已连接", extras={},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert decision.kind == "completed"
    assert decision.current_goal_satisfied is True
    assert decision.next_instruction == "完成角色登录"
    assert decision.completion_evidence_refs == ("step:1",)


@pytest.mark.asyncio
async def test_model_reviewer_supports_nested_phase_and_current_local_ids(tmp_path):
    raw = (
        '{"outcome":"completed","current_goal_status":"satisfied",'
        '"completion_evidence_refs":["step:1"],"reflection":"初始条件已满足",'
        '"next_goal_id":null,"next_instruction":"确认阶段中的第一个结果",'
        '"new_subgoals":['
        '{"description":"完成包含多个结果的后续阶段","parent_id":"g0",'
        '"relation":"follows","local_id":"phase_1","goal_type":"phase"},'
        '{"description":"确认阶段中的第一个结果","parent_id":"phase_1",'
        '"relation":"requires","local_id":"current_1","goal_type":"current"}]}'
    )

    class Provider:
        async def chat_stream_with_retry(self, _messages, **_kwargs):
            return SimpleNamespace(content=raw)

    defaults = SimpleNamespace(model="test-model", provider_retry_mode="never")
    session = SimpleNamespace(
        _provider=Provider(),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    goal = GoalAgent.for_task("长期目标", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["验证初始条件"])
    observation = StoredObservation(
        report_id="obs-1", authorization_id="auth-1", summary="条件已验证", extras={},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )

    decision = await review_goal_with_model(session, goal, observation)

    assert [item.local_id for item in decision.expansions] == ["phase_1", "current_1"]
    assert [item.parent_id for item in decision.expansions] == ["g0", "phase_1"]
    assert [item.is_current for item in decision.expansions] == [False, True]
    assert decision.next_instruction == "确认阶段中的第一个结果"
