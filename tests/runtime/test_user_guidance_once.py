"""用户的临时引导只投递一次，不随交接重放。

实证（run 20260917-152010-ad223e）：用户在 step:320 输入「去杂货铺探索下」，
Action 于 320-322 执行完毕并拿到裁缝活；step:323 发生 goal_handoff，该引导在
``run_completed`` 与 ``run_started`` 之间被**再次投递**。模型的推理原文：

    The user's latest message is "去杂货铺探索下".
    That's a new instruction from the user. The user request takes precedence.

它无从分辨重放与新指令，于是 324-329 共 6 步重做了已完成的探索，step:330 仍在
「用户要求 vs 当前目标」之间拉扯。

根因：引导挂在持久化的授权对象上，而去重比对的是 ``session.messages``——后者
每次交接都会重建，去重因此失效。本文件直接驱动真实的 ``_prepare_goal_context``，
不复刻它的判据：复刻只能证明副本自洽。
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from sn_agent.runtime.goal.action_agent_session import ActionAgentSession
from sn_agent.runtime.goal.action_handoff import CurrentGoalTask
from sn_agent.runtime.trace import TraceRecorder
from sn_agent.tools.registry import ToolRegistry

_GUIDANCE = "去杂货铺探索下"


def _task(**kwargs) -> CurrentGoalTask:
    base = {
        "task_id": "task-1", "goal_id": "g3", "root_goal": "P3 · 峨嵋号",
        "instruction": "P3-02 女红裁衣：在扬州成衣店做满二十件针线活",
    }
    return CurrentGoalTask(**{**base, **kwargs})


@pytest.fixture
def action(tmp_path):
    """真实 ActionAgentSession，外围依赖用最小替身。"""
    session = SimpleNamespace(
        run_dir=tmp_path,
        messages=[{"role": "system", "content": "sys"}],
        registry=ToolRegistry(),
        recorder=TraceRecorder(tmp_path),
        _wm_hook=None, _context_engine=None, _task_runtime=None,
    )
    coordinator = SimpleNamespace(active_authorization=None, active_task=None)
    return ActionAgentSession(session, coordinator), session, coordinator


def _guidance_messages(session) -> list[str]:
    return [
        str(m.get("content"))
        for m in session.messages
        if m.get("role") == "user" and str(m.get("content")) == _GUIDANCE
    ]


def _dispatch(action, session, coordinator, task: CurrentGoalTask) -> CurrentGoalTask:
    coordinator.active_authorization = task
    action._prepare_goal_context(task)
    return coordinator.active_authorization


def test_guidance_reaches_action_once(action):
    session_obj, session, coordinator = action

    task = _dispatch(session_obj, session, coordinator, _task(user_guidance=_GUIDANCE))

    assert _guidance_messages(session) == [_GUIDANCE]
    assert task.user_guidance_delivered_step >= 1


def test_guidance_is_not_replayed_after_a_handoff_rebuilds_the_message_list(action):
    """真实时序回放：投递 → 交接（消息列表重建）→ 不得再投。"""
    session_obj, session, coordinator = action
    task = _dispatch(session_obj, session, coordinator, _task(user_guidance=_GUIDANCE))
    delivered_at = task.user_guidance_delivered_step

    # 交接：Action 的消息列表被重建，旧消息不在其中——原去重正是在此失效。
    session.messages = [{"role": "system", "content": "sys"}]
    task = _dispatch(session_obj, session, coordinator, task)

    assert _guidance_messages(session) == []
    assert task.user_guidance_delivered_step == delivered_at


def test_new_guidance_resets_the_marker_and_is_delivered(action):
    """否则第二条引导会被上一条的记录判成「投过了」而永远不下发。"""
    session_obj, session, coordinator = action
    task = _dispatch(session_obj, session, coordinator, _task(user_guidance=_GUIDANCE))

    # 复刻 GoalSession._send 写入新引导的那一步（连同标记一起重置）。
    task = replace(task, user_guidance="改去药铺看看", user_guidance_delivered_step=0)
    session.messages = [{"role": "system", "content": "sys"}]
    _dispatch(session_obj, session, coordinator, task)

    assert [
        str(m.get("content")) for m in session.messages if m.get("role") == "user"
    ] == ["改去药铺看看"]


def test_no_guidance_appends_nothing(action):
    session_obj, session, coordinator = action

    _dispatch(session_obj, session, coordinator, _task())

    assert [m for m in session.messages if m.get("role") == "user"] == []


# ---- 持久化：标记必须活过交接的写盘/读回 ----

def test_delivery_marker_round_trips_through_persistence():
    delivered = _task(user_guidance=_GUIDANCE, user_guidance_delivered_step=320)

    restored = CurrentGoalTask.from_dict(delivered.to_dict())

    assert restored.user_guidance_delivered_step == 320
    assert restored.user_guidance == _GUIDANCE


def test_legacy_envelope_without_the_field_reads_as_undelivered():
    """旧 run 的 action_handoff.json 没有这个字段，必须按「未投递」读，不能崩。"""
    legacy = {
        "task_id": "task-1", "goal_id": "g3", "instruction": "x",
        "user_guidance": _GUIDANCE,
    }

    assert CurrentGoalTask.from_dict(legacy).user_guidance_delivered_step == 0
