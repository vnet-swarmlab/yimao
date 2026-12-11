"""确定性上游错误的处理（S4 层三）。

实证故障：网关返回 <400> DataInspectionFailed。这是对 payload 本身的确定性拒绝，
重发一模一样的内容永远同样失败。而运行时把它当瞬时故障：3 次原样重试 + 指数退避
（每轮白等 ~12 秒），随后"降级"只是**追加**一条恢复提示——触发拒绝的内容仍在历史里，
历史又只增不减 ⇒ 下一轮必然重蹈，循环到预算耗尽。
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.runner import AgentRunner, AgentRunSpec


class TestDeterministicClassification:
    @pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 422])
    def test_client_errors_are_deterministic(self, status):
        response = LLMResponse(content=None, finish_reason="error", error_status_code=status)
        assert AgentRunner._is_deterministic_llm_error(response) is True

    @pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503])
    def test_transient_and_server_errors_are_not(self, status):
        """限流/冲突等一等真的会变；5xx 是上游自身故障，都值得原样重试。"""
        response = LLMResponse(content=None, finish_reason="error", error_status_code=status)
        assert AgentRunner._is_deterministic_llm_error(response) is False

    def test_missing_status_is_not_assumed_deterministic(self):
        """拿不到状态码时保守处理：仍走原有的快速重试。"""
        response = LLMResponse(content=None, finish_reason="error")
        assert AgentRunner._is_deterministic_llm_error(response) is False


class TestDropLastExchange:
    def test_removes_the_most_recent_turn(self):
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "污染正文"},
        ]
        removed = AgentRunner._drop_last_exchange(messages)
        assert removed == 2
        assert [m["role"] for m in messages] == ["system", "user"]

    def test_never_removes_system_or_the_first_user_message(self):
        """删掉它们等于换了个任务。"""
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "task"},
        ]
        assert AgentRunner._drop_last_exchange(messages) == 0
        assert len(messages) == 2

    def test_no_assistant_turn_is_a_noop(self):
        messages = [{"role": "user", "content": "task"}]
        assert AgentRunner._drop_last_exchange(messages) == 0


class TestReasoningReplayRepair:
    def test_classifies_provider_replay_rejection(self):
        response = LLMResponse(
            content=(
                "Invalid request: The reasoning_content in the thinking mode "
                "must be passed back to the API."
            ),
            finish_reason="error",
            error_status_code=400,
        )
        assert AgentRunner._is_reasoning_replay_error(response) is True

    def test_removes_only_unreplayable_tool_exchange(self):
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "bad"}],
            },
            {"role": "tool", "tool_call_id": "bad", "content": "bad result"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "opaque-valid-state",
                "tool_calls": [{"id": "good"}],
            },
            {"role": "tool", "tool_call_id": "good", "content": "good result"},
        ]

        removed = AgentRunner._drop_unreplayable_tool_exchanges(messages)

        assert removed == 2
        assert all(message.get("tool_call_id") != "bad" for message in messages)
        assert any(message.get("tool_call_id") == "good" for message in messages)
        assert any(
            message.get("reasoning_content") == "opaque-valid-state"
            for message in messages
        )


# ---------- 端到端 ----------


def _spec(provider_messages: list, **kwargs) -> AgentRunSpec:
    tools = MagicMock()
    tools.get_definitions.return_value = []
    return AgentRunSpec(
        initial_messages=provider_messages,
        tools=tools,
        model="test-model",
        max_iterations=kwargs.pop("max_iterations", 20),
        max_tool_result_chars=6000,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_deterministic_error_is_not_retried_verbatim(monkeypatch):
    """400 不做原样重试：等 2 秒不会改变上游对同一份 payload 的判断。"""
    slept: list[float] = []

    async def _fake_sleep(delay):
        slept.append(delay)

    monkeypatch.setattr("sn_agent.runtime.runner.asyncio.sleep", _fake_sleep)

    calls = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        calls["n"] += 1
        return LLMResponse(
            content="Error: <400> DataInspectionFailed",
            finish_reason="error",
            error_status_code=400,
        )

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry

    result = await AgentRunner(provider).run(_spec([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
    ]))

    assert result.stop_reason == "llm_error"
    # 3 次降级即收手，没有把 20 步预算烧完
    assert calls["n"] <= 4
    # 停止说明只给用户；历史末尾是中性占位，续跑时模型不会照抄这段报错
    assert "kept rejecting the request" in result.final_content
    assert result.messages[-1]["content"] == "[Assistant reply unavailable due to model error.]"
    assert not any("kept rejecting" in str(m.get("content")) for m in result.messages)
    assert slept == [], "确定性错误不应有退避等待"


@pytest.mark.asyncio
async def test_transient_error_still_retries_with_backoff(monkeypatch):
    """反向保护：5xx 仍然原样重试并退避。"""
    slept: list[float] = []

    async def _fake_sleep(delay):
        slept.append(delay)

    monkeypatch.setattr("sn_agent.runtime.runner.asyncio.sleep", _fake_sleep)

    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(
            content="Error: 503 upstream unavailable",
            finish_reason="error",
            error_status_code=503,
        )

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry

    await AgentRunner(provider).run(_spec([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
    ], max_iterations=8))

    assert slept, "瞬时错误应保留退避重试"


@pytest.mark.asyncio
async def test_provider_retry_exhaustion_is_not_retried_by_runner(monkeypatch):
    """Provider 已耗尽重试预算时，runner 不应再乘一层原样重试。"""
    slept: list[float] = []

    async def _fake_sleep(delay):
        slept.append(delay)

    monkeypatch.setattr("sn_agent.runtime.runner.asyncio.sleep", _fake_sleep)
    calls = 0

    async def chat_with_retry(*, messages, **kwargs):
        nonlocal calls
        calls += 1
        return LLMResponse(
            content="Error: upstream unavailable after provider retries",
            finish_reason="error",
            error_status_code=503,
            error_should_retry=True,
            retry_exhausted=True,
        )

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry

    result = await AgentRunner(provider).run(_spec([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
    ]))

    assert calls == 1
    assert slept == []
    assert result.stop_reason == "llm_error"
    # 停止说明只给用户；历史里留中性占位，续跑时模型不会照抄整段报错（03ef12 实例）
    assert "exhausted its retry budget" in result.final_content
    assert result.messages[-1]["content"] == "[Assistant reply unavailable due to model error.]"
    assert not any("exhausted its retry" in str(m.get("content")) for m in result.messages)


@pytest.mark.asyncio
async def test_degrade_removes_the_suspect_turn(monkeypatch):
    """降级必须真的降级：移除最近一轮，而不是只追加恢复提示。"""
    async def _fake_sleep(_delay):
        return None

    monkeypatch.setattr("sn_agent.runtime.runner.asyncio.sleep", _fake_sleep)

    seen: list[int] = []

    async def chat_with_retry(*, messages, **kwargs):
        seen.append(len(messages))
        return LLMResponse(
            content="Error: <400> DataInspectionFailed",
            finish_reason="error",
            error_status_code=400,
        )

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry

    await AgentRunner(provider).run(_spec([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "污染正文"},
    ]))

    # 第一次请求带着污染内容；降级摘掉那一轮后，后续请求不该越发越长
    assert seen[0] > 2
    assert min(seen[1:]) < seen[0], f"降级后上下文应变短，实际 {seen}"


@pytest.mark.asyncio
async def test_reasoning_replay_error_repairs_exact_exchange_without_prompt(monkeypatch):
    monkeypatch.setattr("sn_agent.runtime.runner.asyncio.sleep", AsyncMock())
    requests: list[list[dict]] = []

    async def chat_with_retry(*, messages, **kwargs):
        requests.append([dict(message) for message in messages])
        if len(requests) == 1:
            return LLMResponse(
                content=(
                    "Invalid request: The reasoning_content in the thinking mode "
                    "must be passed back to the API."
                ),
                finish_reason="error",
                error_status_code=400,
            )
        return LLMResponse(content="recovered")

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    result = await AgentRunner(provider).run(_spec([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "bad"}]},
        {"role": "tool", "tool_call_id": "bad", "content": "bad result"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "opaque-valid-state",
            "tool_calls": [{"id": "good"}],
        },
        {"role": "tool", "tool_call_id": "good", "content": "good result"},
    ]))

    assert result.final_content == "recovered"
    assert all(message.get("tool_call_id") != "bad" for message in requests[1])
    assert any(message.get("tool_call_id") == "good" for message in requests[1])
    assert not any(
        "[Recovery checkpoint]" in str(message.get("content") or "")
        for message in requests[1]
    )


@pytest.mark.asyncio
async def test_success_resets_degrade_streak(monkeypatch):
    monkeypatch.setattr("sn_agent.runtime.runner.asyncio.sleep", AsyncMock())
    calls = 0

    async def chat_with_retry(*, messages, **kwargs):
        nonlocal calls
        calls += 1
        if calls in {1, 3, 5}:
            return LLMResponse(
                content="Error: deterministic request rejection",
                finish_reason="error",
                error_status_code=400,
            )
        if calls in {2, 4}:
            return LLMResponse(
                content="continue",
                tool_calls=[ToolCallRequest(
                    id=f"call-{calls}",
                    name="probe",
                    arguments={},
                )],
            )
        return LLMResponse(content="done")

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    spec = _spec([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
    ], max_iterations=8)
    spec.tools.execute = AsyncMock(return_value="ok")

    result = await AgentRunner(provider).run(spec)

    assert result.final_content == "done"
    assert result.stop_reason == "completed"
    assert calls == 6


@pytest.mark.parametrize("status", [None, 400, 403, 429])
async def test_quota_exhaustion_preserves_tool_exchange_and_hands_off(status):
    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(return_value=LLMResponse(
        content="[ORG_MONTHLY_QUOTA_EXHAUSTED] 部门月度预算已用尽",
        finish_reason="error", error_status_code=status,
        error_code="ORG_MONTHLY_QUOTA_EXHAUSTED",
    ))
    initial = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1", "type": "function", "function": {"name": "probe", "arguments": "{}"},
        }]},
        {"role": "tool", "tool_call_id": "c1", "name": "probe", "content": "fresh-state:6428"},
    ]
    handoff = MagicMock(side_effect=lambda reason: reason + "\nresume saved-run")
    result = await AgentRunner(provider).run(_spec(initial, handoff_callback=handoff))
    assert provider.chat_with_retry.await_count == 1
    assert result.stop_reason == "provider_quota_exhausted"
    assert result.task_outcome == "incomplete"
    assert any(m.get("content") == "fresh-state:6428" for m in result.messages)
    assert any(m.get("tool_calls") for m in result.messages)
    assert "resume saved-run" in result.final_content
    assert result.run_state.task_outcome == "incomplete"
    handoff.assert_called_once()


