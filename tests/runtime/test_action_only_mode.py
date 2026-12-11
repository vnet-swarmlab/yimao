"""The direct Action path must execute and resume without a Goal control plane."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.agent import AgentSession
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest


def config_for(tmp_path):
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    return config


@pytest.mark.asyncio
async def test_action_only_runs_shared_runner_without_goal_state(tmp_path, monkeypatch):
    calls = []

    async def chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return LLMResponse(content=(
            '```json\n{"working_memory":"已核对任务","reasoning":"根据回执答复"}\n```\n'
            "术语解释完成"
        ))

    provider = MagicMock()
    provider.chat_with_retry = chat
    provider.chat_stream_with_retry = chat
    provider.aclose = AsyncMock()
    from sn_agent.runtime.providers import factory

    monkeypatch.setattr(factory, "make_provider", lambda config: provider)
    session = await AgentSession.create(
        config=config_for(tmp_path), session_id="direct-run",
        execution_mode="action_only", enable_goal_dashboard=True,
    )
    try:
        result = await session.send("解释这个术语", force_task=True)
        assert result.stop_reason == "completed"
        assert result.final_content == "术语解释完成"
        assert session._goal_driver is None
        assert session._goal_runtime is None
        assert not session._goal_installed
        assert session._goal_dashboard is None
        assert not (session.run_dir / "goal_state.json").exists()
        assert not (session.run_dir / "action_handoff.json").exists()
        assert not (session.run_dir / "action_review_state.json").exists()
        assert not set(session.registry.tool_names) & {"consult_goal", "handoff_to_goal"}
        assert calls and all(not str(kwargs.get("caller", "")).startswith("goal") for _, kwargs in calls)
        request = json.dumps(calls[0][0], ensure_ascii=False)
        assert "TASK MEMORY POLICY" not in request
        assert "ACTION RULES" in request
        assert "consult_goal" not in request
        assert "[GOAL CONTEXT]" not in request
        assert "Goal 讨论" not in request
        meta = json.loads((session.run_dir / "session.json").read_text())
        assert meta["execution_mode"] == "action_only"
        assert meta["goal_handoff"] is False
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_action_only_uses_environment_tools_and_answers_directly(tmp_path, monkeypatch):
    requests = []

    async def chat(messages, **kwargs):
        requests.append(messages)
        if len(requests) == 1:
            return LLMResponse(
                content="执行检查",
                tool_calls=[ToolCallRequest("direct-tool", "exec", {"command": "echo direct-action"})],
            )
        return LLMResponse(content="已看到 direct-action 回执，检查完成")

    provider = MagicMock()
    provider.chat_with_retry = chat
    provider.chat_stream_with_retry = chat
    provider.aclose = AsyncMock()
    from sn_agent.runtime.providers import factory

    monkeypatch.setattr(factory, "make_provider", lambda config: provider)
    session = await AgentSession.create(
        config=config_for(tmp_path), session_id="direct-tools", execution_mode="action_only",
    )
    try:
        result = await session.send("运行 echo 检查", force_task=True)
        assert result.stop_reason == "completed"
        assert result.final_content == "已看到 direct-action 回执，检查完成"
        assert result.steps >= 2
        assert "direct-action" in json.dumps(requests[1], ensure_ascii=False)
        assert session._goal_driver is None
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_action_only_account_contract_accepts_observed_state(tmp_path, monkeypatch):
    responses = [
        LLMResponse(content="核查回执", tool_calls=[ToolCallRequest(
            "account-state", "exec", {
                "command": "printf '%s\\n' '{\"state\":{\"account_created\":true}}'",
            },
        )]),
        LLMResponse(content="账号状态已核对，创建完成"),
    ]

    async def chat(messages, **kwargs):
        return responses.pop(0)

    provider = MagicMock()
    provider.chat_with_retry = chat
    provider.chat_stream_with_retry = chat
    provider.aclose = AsyncMock()
    from sn_agent.runtime.providers import factory

    monkeypatch.setattr(factory, "make_provider", lambda config: provider)
    session = await AgentSession.create(
        config=config_for(tmp_path), session_id="direct-account", execution_mode="action_only",
    )
    try:
        result = await session.send("创建账号", force_task=True)
        assert result.stop_reason == "completed"
        assert result.task_outcome == "succeeded"
        assert result.final_content == "账号状态已核对，创建完成"
        assert not responses
        assert session._goal_driver is None
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_action_only_resume_uses_saved_mode_and_rejects_goal_override(tmp_path, monkeypatch):
    provider = MagicMock()
    async def chat(messages, **kwargs):
        return LLMResponse(content="解释完成")

    provider.chat_with_retry = chat
    provider.chat_stream_with_retry = chat
    provider.aclose = AsyncMock()
    from sn_agent.runtime.providers import factory

    monkeypatch.setattr(factory, "make_provider", lambda config: provider)
    config = config_for(tmp_path)
    first = await AgentSession.create(
        config=config, session_id="direct-resume", execution_mode="action_only",
    )
    await first.send("解释第一个术语", force_task=True)
    await first.close()
    resumed = await AgentSession.create(config=config, session_id="direct-resume", resume=True)
    try:
        assert resumed.execution_mode == "action_only"
        assert resumed._goal_driver is None
        await resumed.send("解释第二个术语", force_task=True)
        assert resumed._session_meta["task"] == "解释第二个术语"
        assert resumed._goal_driver is None
    finally:
        await resumed.close()
    with pytest.raises(ValueError, match="cannot resume"):
        await AgentSession.create(
            config=config, session_id="direct-resume", resume=True,
            execution_mode="goal_action",
        )
