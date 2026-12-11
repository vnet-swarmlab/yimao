"""Conversation continuity through the shared formal Goal review."""

import json
from types import SimpleNamespace

import pytest

from sn_agent.runtime.goal.action_handoff import ActionHandoffState
from sn_agent.runtime.goal.discussion_history import discussion_history
from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
from sn_agent.runtime.goal.model_goal_reviewer import review_goal_with_model
from sn_agent.runtime.trace import AgentStep


class DiscussionProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def chat_stream_with_retry(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        # Repeat the last response to exercise validation retries on bad output.
        response = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return SimpleNamespace(content=json.dumps(response, ensure_ascii=False))


def reviewer(provider):
    session = SimpleNamespace(
        _provider=provider,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(
            model="test-model", provider_retry_mode="never",
        ))),
    )

    async def decide(goal, observation):
        return await review_goal_with_model(session, goal, observation)

    return decide


def reply(kind, message, summary):
    return {
        "mode": "reflect", "outcome": "continue", "current_goal_status": "needs_more_evidence",
        "reflection": "需要一起检验入口假设", "next_goal_id": "g1",
        "next_instruction": "找到目的地入口", "reply_kind": kind,
        "action_advisory": message, "discussion_summary": summary,
    }


def prerequisite():
    return {
        "mode": "reflect", "outcome": "continue",
        "current_goal_status": "needs_more_evidence",
        "reflection": "先核实前置条件，不应继续反复尝试正门",
        "discussion_summary": "正门拒绝进入；通行证尚未取得；应先核实如何领取。",
        "next_instruction": "核实通行证领取条件",
        "new_subgoals": [{
            "description": "核实通行证领取条件", "parent_id": "g1",
            "relation": "requires", "local_id": "pass", "goal_type": "current",
        }],
    }


async def start(tmp_path, provider, action):
    orchestrator = GoalActionOrchestrator.for_task(
        "找到并进入目的地", run_dir=tmp_path,
        action_executor=action, async_decide=reviewer(provider),
    )
    await orchestrator.start("开始", initial_subgoals=["找到目的地入口"])
    return orchestrator


@pytest.mark.asyncio
async def test_question_answer_and_feedback_continue_without_environment_steps_and_survive_reload(tmp_path):
    provider = DiscussionProvider([
        reply("question", "你检查过附近建筑的上下出口吗？", "主街没入口；待确认是否检查过楼层。"),
        reply("suggestion", "杂货铺二楼还没验证，可检查楼上。", "当铺无楼上；杂货铺二楼尚未检查。"),
        reply("analysis", "排除杂货铺后，应重新分析地图的连接关系。", "杂货铺楼上也没有目的地；地图连接含义未明。"),
    ])
    inputs = iter([
        "主街没找到，我怀疑地图只表示位置。",
        "检查过当铺，没有上楼出口；杂货铺还没检查。",
        "你建议的杂货铺二楼检查了，也没找到。",
    ])
    authorizations = []

    async def action(authorization):
        authorizations.append(authorization)
        return next(inputs), (), {"report_kind": "consultation"}

    orchestrator = await start(tmp_path, provider, action)
    original_tree = orchestrator.goal_agent.runtime.tree.to_dict()
    for _ in range(2):
        await orchestrator.run_action_turn()
        assert orchestrator.latest_review.kind == "dispatch"
        assert orchestrator.handoff.state != ActionHandoffState.WAITING_FOR_USER
        assert orchestrator.goal_agent.runtime.tree.to_dict() == original_tree
        # Restoring a run must not lose the ongoing question/answer exchange.
        orchestrator = GoalActionOrchestrator.load(
            tmp_path, action_executor=action, async_decide=reviewer(provider),
        )
    await orchestrator.run_action_turn()

    assert len({a.task_id for a in authorizations}) == 3
    assert {a.goal_id for a in authorizations} == {"g1"}
    assert "上下出口" in authorizations[1].goal_advisory
    assert "主街没找到" in authorizations[1].consultation_context
    assert "当铺" in authorizations[2].consultation_context
    assert "楼上" in authorizations[2].goal_advisory
    assert orchestrator.recorder.read_steps() == []
    third_context = json.loads(provider.calls[2][0][1]["content"])
    assert provider.calls[2][1]["caller"] == "goal_reflection"
    assert "杂货铺二楼尚未检查" in third_context["discussion_history"]["summary"]
    assert "也没找到" in third_context["observation"]["summary"]
    saved = discussion_history(tmp_path, "g1")
    assert len(saved["recent_exchanges"]) == 3
    assert "也没有目的地" in saved["summary"]


@pytest.mark.asyncio
async def test_consultation_directly_applies_formally_validated_prerequisite(tmp_path):
    responses = [prerequisite()]
    provider = DiscussionProvider(responses)
    action_calls = []

    async def action(authorization):
        action_calls.append(authorization)
        return "正门要求通行证，当前目标是不是应该调整？", (), {"report_kind": "consultation"}

    orchestrator = await start(tmp_path, provider, action)
    report = await orchestrator.run_action_turn()

    assert len(action_calls) == 1  # No second Action handoff is needed.
    assert len(provider.calls) == 1
    assert provider.calls[0][1]["caller"] == "goal_reflection"
    formal_context = json.loads(provider.calls[-1][0][1]["content"])
    assert formal_context["observation"]["extras"]["report_kind"] == "consultation"
    assert "goal_tree" in formal_context and "task_requirements" in formal_context
    assert orchestrator.latest_review.consultation_escalated
    assert orchestrator.latest_review.kind == "dispatch"
    assert orchestrator.handoff.active_authorization.instruction == "核实通行证领取条件"
    assert orchestrator.goal_agent.runtime.tree.get("g1").status == "open"
    assert orchestrator.goal_agent.runtime.tree.get("g2").parent_id == "g1"
    assert "正门要求通行证" in orchestrator.handoff.active_authorization.consultation_context
    assert report.extras["report_kind"] == "consultation"
    assert orchestrator.observation_store.get(report.report_id).extras["report_kind"] == "consultation"
    assert discussion_history(tmp_path, "g1")["recent_exchanges"][0]["escalated"]


@pytest.mark.asyncio
async def test_formal_consultation_can_reach_ask_user_boundary(tmp_path):
    provider = DiscussionProvider([{
        "mode": "reflect", "outcome": "ask_user", "current_goal_status": "needs_more_evidence",
        "reflection": "两个入口需要用户选择", "question": "选择哪个入口？",
    }])

    async def action(_authorization):
        return "需要用户决定才能继续。", (), {"report_kind": "consultation"}

    orchestrator = await start(tmp_path, provider, action)
    before = orchestrator.goal_agent.runtime.tree.to_dict()
    await orchestrator.run_action_turn()
    assert orchestrator.handoff.state == ActionHandoffState.WAITING_FOR_USER
    assert orchestrator.latest_review.kind == "ask"
    assert orchestrator.latest_review.consultation_escalated
    assert orchestrator.goal_agent.runtime.tree.to_dict() == before


@pytest.mark.asyncio
async def test_failed_formal_consultation_resumes_action_and_can_discuss_again(tmp_path):
    provider = DiscussionProvider([{
        "mode": "reflect", "outcome": "root_completed", "current_goal_status": "blocked",
        "reflection": "矛盾的完成报告",
    }])
    action_calls = []

    async def action(authorization):
        action_calls.append(authorization)
        return "正门拒绝进入，需要重新考虑目标。", (), {"report_kind": "consultation"}

    orchestrator = await start(tmp_path, provider, action)
    before = orchestrator.goal_agent.runtime.tree.to_dict()
    await orchestrator.run_action_turn()
    assert orchestrator.latest_review.kind == "action_autonomous"
    assert orchestrator.handoff.state == ActionHandoffState.CURRENT_GOAL
    assert orchestrator.goal_agent.runtime.tree.to_dict() == before
    assert discussion_history(tmp_path, "g1")["recent_exchanges"] == []
    provider.responses = [prerequisite()]
    restored = GoalActionOrchestrator.load(
        tmp_path, action_executor=action, async_decide=reviewer(provider),
    )
    await restored.run_action_turn()
    assert len(action_calls) == 2
    assert restored.handoff.active_authorization.goal_id == "g2"
    assert not restored.handoff.active_authorization.goal_failure_notice
    assert len(discussion_history(tmp_path, "g1")["recent_exchanges"]) == 1


def test_history_bounds_context_preserves_summary_and_ignores_other_goals(tmp_path):
    rows = [{
        "goal_id": "g1", "report_kind": "consultation", "outcome": "continue",
        "report_id": f"obs-{i}", "action_message": f"方法{i}已经失败" + "x" * 3000,
        "action_advisory": f"下一步验证假设{i}", "discussion_summary": f"前{i}项方法失败；待验证新假设。",
    } for i in range(7)]
    rows.append({**rows[-1], "goal_id": "g2", "discussion_summary": "无关目标的内容"})
    (tmp_path / "goal_reflections.jsonl").write_text(
        "not json\n[]\n" + "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8",
    )
    history = discussion_history(tmp_path, "g1")
    assert history["omitted_exchanges"] == 3
    assert len(history["recent_exchanges"]) == 4
    assert "前6项方法失败" in history["summary"]
    assert "无关目标" not in json.dumps(history, ensure_ascii=False)
    assert "截断" in history["recent_exchanges"][0]["action_message"]
    assert len(discussion_history(tmp_path, "g1", compact=True)["recent_exchanges"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("verified", [False, True])
async def test_formal_consultation_completion_still_requires_trace_evidence(tmp_path, verified):
    provider = DiscussionProvider([{
        "mode": "reflect", "outcome": "root_completed", "current_goal_status": "satisfied",
        "reflection": "已进入目标地点，终极目标也已满足", "completion_evidence_refs": ["step:1"],
    }])

    async def action(_authorization):
        if verified:
            orchestrator.recorder.append_step(AgentStep(
                step=1, timestamp="2026-09-07T00:00:00Z", action="look", reasoning="",
                working_memory="", environment_response="已位于目的地内部", action_status="success",
            ))
        return "好像已经到了，请一起判断。", ("step:1",), {"report_kind": "consultation"}

    orchestrator = await start(tmp_path, provider, action)
    await orchestrator.run_action_turn()
    assert orchestrator.latest_review.consultation_escalated
    if verified:
        assert orchestrator.latest_review.kind == "completed_root"
        assert orchestrator.goal_agent.runtime.tree.get("g0").status == "completed"
    else:
        assert orchestrator.latest_review.kind == "reflection_retryable"
        assert orchestrator.handoff.active_authorization.goal_id == "g1"
        assert orchestrator.goal_agent.runtime.tree.get("g1").status == "open"
