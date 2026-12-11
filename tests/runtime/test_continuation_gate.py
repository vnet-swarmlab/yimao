"""持续推进收尾闸：runner 层拦截过早 final、防死锁约束（放行窗口 + 触发上限）。"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.config.schema import AgentDefaults, Config
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.runner import AgentRunner, AgentRunSpec

pytestmark = pytest.mark.usefixtures("action_executor_only")

_MAX_TOOL_RESULT_CHARS = AgentDefaults().max_tool_result_chars

GATE_TEXT = "[持续推进检查点] 请对照任务级最终目标自检"


def _final(text: str) -> LLMResponse:
    return LLMResponse(content=text, tool_calls=[], usage={})


def _tool(i: int) -> LLMResponse:
    return LLMResponse(
        content="working",
        tool_calls=[ToolCallRequest(id=f"c{i}", name="exec", arguments={"command": "x"})],
        usage={},
    )


def _provider(responses: list[LLMResponse]) -> MagicMock:
    provider = MagicMock()
    calls = {"n": 0}
    provider.seen_messages = []

    async def chat_with_retry(*, messages, **kwargs):
        provider.seen_messages.append([dict(message) for message in messages])
        resp = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return resp

    provider.chat_with_retry = chat_with_retry
    return provider


def _tools() -> MagicMock:
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="ok")
    return tools


def _gate_count(messages: list[dict]) -> int:
    return sum(
        1 for m in messages
        if m.get("role") == "user" and GATE_TEXT in str(m.get("content", ""))
    )


async def _run(responses, gate, max_iterations=20):
    provider = _provider(responses)
    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "go"}],
        tools=_tools(),
        model="test-model",
        max_iterations=max_iterations,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        continuation_gate=gate,
    ))
    return result, provider.seen_messages


@pytest.mark.asyncio
async def test_early_final_gated_then_run_continues():
    """首次早收尾被闸：注入 gate 提示后继续跑，最终以后续 final 收尾。"""
    responses = [_final("早收尾"), _tool(1), _tool(2), _tool(3)] + [_final("真收尾")]
    result, requests = await _run(
        responses,
        lambda used, total: GATE_TEXT if used <= 2 else None,
    )

    assert result.final_content == "真收尾"
    assert result.stop_reason == "completed"
    assert sum(_gate_count(messages) for messages in requests) == 1
    assert _gate_count(result.messages) == 0
    # 被闸的收尾答案仍保留在对话里（assistant 消息未丢）
    assert any(
        m.get("role") == "assistant" and "早收尾" in str(m.get("content", ""))
        for m in result.messages
    )


@pytest.mark.asyncio
async def test_insistent_final_within_gap_passes_through():
    """闸后 <3 迭代内再次收尾（坚持）→ 直接放行，即使 gate 仍想拦。"""
    responses = [_final("早收尾"), _final("坚持收尾")]
    result, requests = await _run(responses, lambda used, total: GATE_TEXT)

    assert result.final_content == "坚持收尾"
    assert sum(_gate_count(messages) for messages in requests) == 1


@pytest.mark.asyncio
async def test_gate_fires_at_most_three_times():
    """累计触发 ≤3 次：第 4 次 final（即使间隔足够）直接放行。"""
    block = [_tool(1), _tool(2), _tool(3)]
    responses = (
        [_final("f1")] + block + [_final("f2")] + block
        + [_final("f3")] + block + [_final("f4")]
    )
    result, requests = await _run(
        responses,
        lambda used, total: GATE_TEXT,
        max_iterations=30,
    )

    assert result.final_content == "f4"
    assert sum(_gate_count(messages) for messages in requests) == 3


@pytest.mark.asyncio
async def test_no_gate_zero_behavior_change():
    """gate=None（默认）：首个 final 立即收尾，无任何注入。"""
    result, requests = await _run([_final("答案")], gate=None)

    assert result.final_content == "答案"
    assert result.stop_reason == "completed"
    assert _gate_count(result.messages) == 0
    assert sum(_gate_count(messages) for messages in requests) == 0


@pytest.mark.asyncio
async def test_gate_returning_none_passes_final():
    """gate 返回 None（如预算已 ≥70%）→ 收尾直接放行。"""
    responses = [_tool(i) for i in range(1, 16)] + [_final("按预算收尾")]
    gate = lambda used, total: GATE_TEXT if used / total < 0.7 else None  # noqa: E731
    result, requests = await _run(responses, gate, max_iterations=20)

    # 第 16 步收尾：16/20 = 80% ≥ 70% → gate 返回 None，放行
    assert result.final_content == "按预算收尾"
    assert _gate_count(result.messages) == 0
    assert sum(_gate_count(messages) for messages in requests) == 0


# ---------- agent.py 装配：仅 stateful_task_types 启用，其它任务零变化 ----------


def _decision(wm: str, trailing: str = "") -> str:
    payload = json.dumps({"working_memory": wm, "reasoning": ""}, ensure_ascii=False)
    return f"```json\n{payload}\n```\n{trailing}"


def _patch_provider(monkeypatch, responses: list[LLMResponse]) -> list[list[dict]]:
    calls = {"n": 0}
    captured: list[list[dict]] = []

    async def chat_with_retry(*, messages, **kwargs):
        captured.append([dict(m) for m in messages])
        resp = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return resp

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)
    return captured


def _config(tmp_path) -> Config:
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    return config


def _gate_prompt_seen(captured: list[list[dict]]) -> bool:
    return any(
        "持续推进检查点" in str(m.get("content", ""))
        for msgs in captured for m in msgs
    )


@pytest.mark.asyncio
async def test_stateful_task_early_final_gated(tmp_path, monkeypatch):
    """interactive_env 任务预算 <70% 早收尾 → 被闸注入自检提示后继续。"""
    responses = [
        LLMResponse(content=_decision("早收尾", "先到这里"), tool_calls=[], usage={}),
        LLMResponse(content=_decision("确认目标", "最终答案"), tool_calls=[], usage={}),
    ]
    captured = _patch_provider(monkeypatch, responses)

    from sn_agent.runtime.agent import run_task

    result = await run_task(
        "登录在线游戏，持续完成长期成长目标",
        config=_config(tmp_path), session_id="gate-1", max_steps=20,
    )

    assert result.final_content == "最终答案"
    assert _gate_prompt_seen(captured), "早收尾应被持续推进检查点拦截"


@pytest.mark.asyncio
async def test_non_stateful_task_finalizes_immediately(tmp_path, monkeypatch):
    """非有状态任务（coding）→ gate=None，首个 final 直接收尾，零注入。"""
    responses = [
        LLMResponse(content=_decision("完成", "排序函数写好了"), tool_calls=[], usage={}),
    ]
    captured = _patch_provider(monkeypatch, responses)

    from sn_agent.runtime.agent import run_task

    result = await run_task(
        "写一个排序函数并跑通测试",
        config=_config(tmp_path), session_id="gate-2", max_steps=20,
    )

    assert result.final_content == "排序函数写好了"
    assert result.steps == 1
    assert not _gate_prompt_seen(captured)
