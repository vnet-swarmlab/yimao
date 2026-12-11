"""LLM 交互层的协议完整性：半截流、用量累计、思考语义。

三条都是 codex review 指出、我逐一复现过的真实缺陷，且都属于「测试覆盖了单次
返回的格式，没覆盖多轮协议与中途断流」这一类盲区。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sn_agent.runtime.providers.base import (
    GenerationSettings,
    LLMProvider,
    LLMResponse,
    thinking_requested,
)
from sn_agent.runtime.providers.openai_compat_provider import OpenAICompatProvider
from sn_agent.runtime.providers.openai_responses.parsing import consume_sdk_stream


class _Stream:
    def __init__(self, events):
        self._events = events

    def __aiter__(self):
        async def generate():
            for event in self._events:
                yield event

        return generate()


class TestTruncatedStreamsAreNotCommitted:
    """流必须收到明确终止事件才算完成。

    复现：只发一个 delta 就断连，此前返回 ``content='partial'``、
    ``finish_reason='stop'`` —— 一段半截输出被当成完整回答提交进历史，
    后续所有轮次都建立在一条残缺的助手消息上。
    """

    @pytest.mark.asyncio
    async def test_a_stream_without_a_terminal_event_raises(self):
        stream = _Stream([
            SimpleNamespace(type="response.output_text.delta", delta="partial"),
        ])
        with pytest.raises(RuntimeError, match="without a terminal event"):
            await consume_sdk_stream(stream)

    @pytest.mark.asyncio
    async def test_a_completed_stream_is_returned_normally(self):
        stream = _Stream([
            SimpleNamespace(type="response.output_text.delta", delta="done"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(status="completed", usage=None, output=[]),
            ),
        ])
        content, _calls, finish, _usage, _reasoning, _state = await consume_sdk_stream(stream)
        assert content == "done"
        assert finish == "stop"

    def test_a_protocol_stream_without_finish_reason_becomes_a_retryable_error(self):
        chunk = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(
                content="partial", tool_calls=None,
            ))],
        )
        result = OpenAICompatProvider._parse_chunks([chunk])
        assert result.finish_reason == "error"
        assert result.error_code == "incomplete_stream"
        assert result.error_should_retry is True

    def test_a_plain_text_stream_still_completes(self):
        """自定义 provider 可以直接流纯文本，那种流读完即完成，不该被判成半截。"""
        result = OpenAICompatProvider._parse_chunks(["hello ", "world"])
        assert result.finish_reason == "stop"
        assert result.content == "hello world"


class TestEveryPhysicalRequestIsBilled:
    """重试是真实计费请求，用量必须累计。

    复现：第一次 102 token 失败、第二次 113 token 成功，最终 usage 只有 113。
    而 ``max_total_tokens`` 是 runner 循环首判的硬终止条件——少计等于预算保护失效。
    """

    def _provider(self, responses):
        queue = list(responses)

        class _P(LLMProvider):
            name = "fake"

            def get_default_model(self):
                return "m"

            async def chat_stream(self, **kwargs):
                return queue.pop(0)

            async def chat(self, **kwargs):
                return await self.chat_stream(**kwargs)

        provider = _P.__new__(_P)
        provider.generation = GenerationSettings()
        return provider

    @pytest.mark.asyncio
    async def test_failed_attempts_are_added_to_the_total(self):
        provider = self._provider([
            LLMResponse(
                content="500 server error", finish_reason="error",
                usage={"total_tokens": 102, "prompt_tokens": 90},
                error_kind="http", error_should_retry=True,
            ),
            LLMResponse(
                content="ok", finish_reason="stop",
                usage={"total_tokens": 113, "prompt_tokens": 95},
            ),
        ])
        response = await provider.chat_with_retry(
            messages=[{"role": "user", "content": "hi"}], caller="main",
        )
        assert response.usage["total_tokens"] == 215
        assert response.usage["prompt_tokens"] == 185

    @pytest.mark.asyncio
    async def test_each_attempt_records_its_own_usage_and_caller(self):
        provider = self._provider([
            LLMResponse(
                content="500", finish_reason="error", usage={"total_tokens": 10},
                error_kind="http", error_should_retry=True,
            ),
            LLMResponse(content="ok", finish_reason="stop", usage={"total_tokens": 20}),
        ])
        response = await provider.chat_with_retry(
            messages=[{"role": "user", "content": "hi"}], caller="status",
        )
        assert [item["usage"]["total_tokens"] for item in response.attempts] == [10, 20]
        assert {item["caller"] for item in response.attempts} == {"status"}

    @pytest.mark.asyncio
    async def test_a_single_successful_call_is_unchanged(self):
        provider = self._provider([
            LLMResponse(content="ok", finish_reason="stop", usage={"total_tokens": 42}),
        ])
        response = await provider.chat_with_retry(
            messages=[{"role": "user", "content": "hi"}],
        )
        assert response.usage == {"total_tokens": 42}

    @pytest.mark.asyncio
    async def test_image_fallback_is_also_billed(self):
        provider = self._provider([
            LLMResponse(
                content="model does not support images",
                finish_reason="error",
                usage={"total_tokens": 10},
            ),
            LLMResponse(
                content="ok",
                finish_reason="stop",
                usage={"total_tokens": 20},
            ),
        ])
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "inspect"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
            ],
        }]

        response = await provider.chat_with_retry(messages=messages, caller="main")

        assert response.usage["total_tokens"] == 30
        assert [item["attempt"] for item in response.attempts] == [1, 2]


class TestThinkingIntentIsProviderNeutral:
    """同一个配置值在各 provider 下必须是同一个意思。

    复现：``bool("none") is True`` —— Anthropic 会把 ``"none"`` 当成开启思考，
    而 OpenAI-compat 显式排除它。status 代理与上下文摘要固定传 ``"none"``，
    于是这些本该省钱的旁路请求在 Anthropic 下反而启用了推理。
    """

    @pytest.mark.parametrize("value", ["none", "None", " off ", "minimal", "", None])
    def test_disabled_values_do_not_request_thinking(self, value):
        assert thinking_requested(value) is False

    @pytest.mark.parametrize("value", ["low", "medium", "high", "adaptive"])
    def test_enabled_values_request_thinking(self, value):
        assert thinking_requested(value) is True

    def test_both_providers_share_the_predicate(self):
        import inspect

        from sn_agent.runtime.providers import anthropic_provider, openai_compat_provider

        assert "thinking_requested(reasoning_effort)" in inspect.getsource(anthropic_provider)
        assert "thinking_requested(reasoning_effort)" in inspect.getsource(
            openai_compat_provider
        )
