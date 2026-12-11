import json
from types import SimpleNamespace

import pytest

from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.dashboard import build_dashboard_data
from sn_agent.runtime.goal.goal_agent import GoalAgent
from sn_agent.runtime.goal.initial_planning import plan_initial_subgoals
from sn_agent.runtime.goal.observer_context import build_observer_context
from sn_agent.runtime.goal.session import _initial_conversation_reply
from sn_agent.runtime.goal_runtime import GoalRuntime


class _Provider:
    def __init__(self, response):
        self.response = response
        self.messages = []

    async def chat_stream_with_retry(self, messages, **kwargs):
        self.messages.append(messages)
        return SimpleNamespace(content=json.dumps(self.response, ensure_ascii=False))


POLICY = "内部任务策略：只在派发时附带，不进入目标树"


def _session(response):
    return SimpleNamespace(
        _provider=_Provider(response),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(
            model="test-model", provider_retry_mode="never", goal_reflection_max_tokens=1024,
        ))),
    )


@pytest.mark.asyncio
async def test_initial_planning_has_no_default_memory_policy():
    session = _session({
        "mode": "task", "planning_summary": "先核验", "new_subgoals": [{
            "description": "确认目标状态", "parent_id": "g0", "relation": "requires",
            "local_id": "check", "goal_type": "current",
        }],
    })

    await plan_initial_subgoals(session, "确认目标状态")

    user_input = session._provider.messages[0][-1]["content"]
    system_prompt = session._provider.messages[0][0]["content"]
    assert "[USER TASK — DISPLAY TEXT]\n确认目标状态" in user_input
    assert "[INTERNAL EFFECTIVE TASK" in user_input
    assert "pi_memory" not in user_input
    assert "判断当前输入是否提出了任务" not in system_prompt
    assert "mode=conversation" not in system_prompt


@pytest.mark.asyncio
async def test_initial_planning_does_not_classify_task_memory_scope():
    session = _session({
        "mode": "task",
        "planning_summary": "先核验当前状态",
        "new_subgoals": [{
            "description": "确认目标状态", "parent_id": "g0", "relation": "requires",
            "local_id": "check", "goal_type": "current",
        }],
        "memory_scope": {
            "decision": "existing_scope",
            "scope_id": "scope-game",
            "scope_description": "",
            "confidence": 0.96,
            "reason_codes": ["same_server", "shared_rules"],
        },
    })
    plan = await plan_initial_subgoals(session, "完成新角色任务")

    assert len(session._provider.messages) == 1
    system = session._provider.messages[0][0]["content"]
    assert "task_memory_scope_candidates" not in system
    assert "memory_scope" not in system
    assert len(plan.expansions) == 1


def test_initial_chat_is_classified_before_goal_planning():
    assert _initial_conversation_reply("你好") == "你好！请告诉我想完成的任务。"
    assert _initial_conversation_reply("谢谢") == "不客气。需要继续时，请告诉我想完成的任务。"
    assert _initial_conversation_reply("你能做什么？") is not None
    assert _initial_conversation_reply("你好，帮我确认实际输出") is None
    assert _initial_conversation_reply("检查当前状态") is None


@pytest.mark.asyncio
async def test_goal_planning_ignores_legacy_memory_scope_output():
    session = _session({
        "mode": "task",
        "planning_summary": "先完成明确目标",
        "new_subgoals": [{
            "description": "完成目标", "parent_id": "g0", "relation": "requires",
            "local_id": "complete", "goal_type": "current",
        }],
        "memory_scope": {
            "decision": "existing_scope", "scope_id": "invented-scope",
            "scope_description": "", "confidence": 0.99, "reason_codes": [],
        },
    })

    plan = await plan_initial_subgoals(session, "完成目标")

    assert len(plan.expansions) == 1


def test_memory_policy_persists_without_polluting_root_or_dashboard(tmp_path):
    display_task = "完成游戏内的新手任务"
    goal = GoalAgent.for_task(display_task, run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.runtime.set_internal_task_policy(POLICY)
    goal.runtime.save(goal.state_path)

    focus = goal.prepare_initial_goal(["确认当前任务线索"])
    task = goal.dispatch(focus.goal_id, focus.description)

    assert task.root_goal == display_task
    assert "pi_memory" not in goal.runtime.tree.get("g0").description
    assert "pi_memory" not in build_dashboard_data(tmp_path)["ultimate_goal"]
    assert task.internal_task_policy == POLICY
    assert POLICY not in goal.runtime.tree.get("g0").description
    assert POLICY not in build_dashboard_data(tmp_path)["ultimate_goal"]
    restored = GoalRuntime.load(goal.state_path)
    assert restored is not None
    assert restored.internal_task_policy == POLICY
    assert restored.tree.get("g0").description == display_task


def test_observer_context_omits_memory_policy(tmp_path):
    goal = GoalAgent.for_task("完成任务", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.runtime.set_internal_task_policy(POLICY)
    focus = goal.prepare_initial_goal(["确认状态"])
    goal.dispatch(focus.goal_id, focus.description)

    context = build_observer_context(goal, "")
    assert context["current_goal"]["description"] == "确认状态"
    assert "pi_memory" not in context["current_goal"]["description"]
    assert "internal_task_policy" not in context
    assert POLICY not in json.dumps(context, ensure_ascii=False)
    assert POLICY not in context["current_goal"]["description"]
