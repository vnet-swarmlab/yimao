"""任务 epoch 重置（S3.1）。

背景：只有资源冲突这一条路径会走完整重置，而 TaskTransitionClassifier 判定的
新 epoch（明确的「改为做 X」）只清了完成契约和验证队列。session task、task_type
与目标树根被两个一次性守卫永久钉在**第一个**任务上，第二个无关任务从一开始
就挂在错误的根上。
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest

pytestmark = pytest.mark.usefixtures("action_executor_only")


def _decision(wm: str, trailing: str = "") -> str:
    payload = json.dumps({"working_memory": wm, "reasoning": ""}, ensure_ascii=False)
    return f"```json\n{payload}\n```\n{trailing}"


def _patch_provider(monkeypatch, responses):
    calls = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        resp = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return resp

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)


def _config(tmp_path) -> Config:
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    return config


@pytest.mark.asyncio
async def test_explicit_task_switch_rebuilds_goal_root_and_task_type(tmp_path, monkeypatch):
    plan_args = {"steps": [{"step": "旧任务的步骤", "status": "in_progress"}]}
    _patch_provider(monkeypatch, [
        LLMResponse(
            content=_decision("建计划"),
            tool_calls=[ToolCallRequest(id="p1", name="task_plan", arguments=plan_args)],
            usage={},
        ),
        LLMResponse(content=_decision("收尾", "第一个任务完成"), tool_calls=[], usage={}),
    ])

    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=_config(tmp_path), session_id="epoch-1")
    try:
        await session.send("请帮我分析这段代码为什么慢")
        first_root = session._goal_runtime.tree.get(session._goal_runtime.tree.root_id)
        assert "分析" in first_root.description
        plan_tool = session.registry.get("task_plan")
        assert plan_tool.steps  # 旧计划存在

        await session.send("改为做另一件事：把测试跑通")

        # 目标树根跟到新任务
        new_root = session._goal_runtime.tree.get(session._goal_runtime.tree.root_id)
        assert "测试" in new_root.description
        assert "分析" not in new_root.description
        # run 级任务身份跟到新任务
        assert "测试" in session._session_meta["task"]
        assert session._session_meta["task_epoch_reason"].startswith("task_transition:")
        # 旧计划已清空
        assert plan_tool.steps == []
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_related_followup_does_not_reset(tmp_path, monkeypatch):
    """澄清/追加不是新 epoch：正常追问不能把已有目标与计划清掉。"""
    plan_args = {"steps": [{"step": "分析热点函数", "status": "in_progress"}]}
    _patch_provider(monkeypatch, [
        LLMResponse(
            content=_decision("建计划"),
            tool_calls=[ToolCallRequest(id="p1", name="task_plan", arguments=plan_args)],
            usage={},
        ),
        LLMResponse(content=_decision("收尾", "好的"), tool_calls=[], usage={}),
    ])

    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=_config(tmp_path), session_id="epoch-2")
    try:
        await session.send("请帮我分析这段代码为什么慢")
        root_before = session._goal_runtime.tree.root_id

        await session.send("另外也看一下内存占用")

        assert session._goal_runtime.tree.root_id == root_before
        assert session.registry.get("task_plan").steps  # 计划保留
        assert "task_epoch_reason" not in session._session_meta
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_switch_clears_stale_external_task_block(tmp_path, monkeypatch):
    """旧任务遗留的 running 生命周期不应阻止新任务收尾。"""
    _patch_provider(monkeypatch, [
        LLMResponse(content=_decision("收尾", "完成"), tool_calls=[], usage={}),
    ])

    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=_config(tmp_path), session_id="epoch-3")
    try:
        await session.send("请帮我分析这段代码为什么慢")
        session.registry.external_tasks.observe(
            {"task_lifecycle": {"id": "old-job", "status": "running"}}
        )
        assert session.registry.external_tasks.completion_guard_message() is not None

        await session.send("改为做另一件事：把测试跑通")

        assert session.registry.external_tasks.completion_guard_message() is None
    finally:
        await session.close()
