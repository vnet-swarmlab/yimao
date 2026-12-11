from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from sn_agent.runtime.providers.anthropic_provider import AnthropicProvider
from sn_agent.runtime.providers.openai_compat_provider import OpenAICompatProvider
from sn_agent.runtime.providers.openai_responses.parsing import consume_sdk_stream


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
async def test_chat_completions_delivers_reasoning_before_final_response(field):
    reasoning, content = AsyncMock(), AsyncMock()

    async def stream():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[], **{field: "核对回执"}), finish_reason=None)])
        reasoning.assert_awaited_once_with("核对回执")
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="完成", tool_calls=[]), finish_reason="stop")])

    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider(default_model="test")
    provider._client.chat.completions.create = AsyncMock(return_value=stream())
    result = await provider.chat_stream_with_retry(
        [{"role": "user", "content": "test"}], on_reasoning_delta=reasoning,
        on_content_delta=content, retry_mode="never",
    )
    assert result.content == "完成" and result.reasoning_content == "核对回执"
    content.assert_awaited_once_with("完成")


@pytest.mark.asyncio
async def test_anthropic_streams_public_thinking_without_signature():
    reasoning, content = AsyncMock(), AsyncMock()

    class Stream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def __aiter__(self):
            yield SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="thinking_delta", thinking="检查新证据"))
            reasoning.assert_awaited_once_with("检查新证据")
            yield SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="signature_delta", signature="opaque-secret"))
            yield SimpleNamespace(type="content_block_start", content_block=SimpleNamespace(type="redacted_thinking", data="opaque-secret"))
            yield SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="完成"))

        async def get_final_message(self):
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="完成")], stop_reason="end_turn", usage=None)

    with patch("anthropic.AsyncAnthropic"):
        provider = AnthropicProvider(api_key="test")
    provider._client.messages.stream.return_value = Stream()
    result = await provider.chat_stream_with_retry(
        [{"role": "user", "content": "test"}], on_reasoning_delta=reasoning,
        on_content_delta=content, retry_mode="never",
    )
    assert result.content == "完成"
    reasoning.assert_awaited_once_with("检查新证据")
    content.assert_awaited_once_with("完成")


@pytest.mark.asyncio
async def test_responses_stream_displays_only_returned_summary():
    reasoning = AsyncMock()

    async def stream():
        yield SimpleNamespace(type="response.reasoning_summary_text.delta", delta="检查证据摘要")
        reasoning.assert_awaited_once_with("检查证据摘要")
        yield SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed", output=[
            SimpleNamespace(type="reasoning", encrypted_content="opaque-secret", summary=[]),
        ]))

    await consume_sdk_stream(stream(), on_reasoning_delta=reasoning)
    reasoning.assert_awaited_once_with("检查证据摘要")
