"""Declared route capabilities, wire formats, and single physical request policy."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from sn_agent.config.schema import Config, ProviderModelCapabilities
from sn_agent.runtime.providers.anthropic_provider import AnthropicProvider
from sn_agent.runtime.providers.factory import make_provider
from sn_agent.runtime.providers.openai_compat_provider import OpenAICompatProvider
from sn_agent.runtime.providers.registry import find_by_name


SCHEMA = {"type": "object", "additionalProperties": False, "required": ["order"],
          "properties": {"order": {"type": "array", "items": {"type": "string", "enum": ["G", "C", "D"]}}}}


async def request(provider, model="arbitrary-model"):
    return await provider.chat_with_retry(messages=[{"role": "user", "content": "Return JSON"}],
        model=model, tools=[], response_schema=SCHEMA, reasoning_effort="none",
        max_tokens=4096, temperature=0, retry_mode="single", caller="context_sort")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["text", "json_object", "json_schema"])
async def test_compatible_formats_are_declared_and_model_specific(mode):
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider(spec=find_by_name("custom"))
    provider.model_capabilities = {"arbitrary-model": {"structured_output": mode,
                                  "disable_thinking_body": {"thinking": {"type": "disabled"}}}}
    create = AsyncMock(return_value={"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]})
    provider._client.chat.completions.create = create
    await request(provider)
    wire = create.call_args.kwargs
    assert wire["extra_body"]["thinking"] == {"type": "disabled"}
    assert wire.get("response_format", {}).get("type", "text") == mode
    if mode == "json_schema":
        assert wire["response_format"]["json_schema"]["schema"] == SCHEMA
    assert create.await_count == 1
    await request(provider, "new-model")
    wire = create.call_args.kwargs
    assert "response_format" not in wire and "extra_body" not in wire
    assert provider.structured_capabilities("new-model")["thinking_control"] == "unknown"


@pytest.mark.asyncio
async def test_responses_schema_has_no_compatibility_retry():
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider(spec=find_by_name("openai"))
    provider.model_capabilities = {"gpt-5-test": {"structured_output": "json_schema"}}
    error = Exception("unsupported response format")
    error.status_code = 400
    provider._client.responses.create = AsyncMock(side_effect=error)
    provider._client.chat.completions.create = AsyncMock()
    response = await request(provider, "gpt-5-test")
    assert response.finish_reason == "error"
    wire = provider._client.responses.create.call_args.kwargs
    assert wire["text"]["format"]["schema"] == SCHEMA
    assert provider._client.responses.create.await_count == 1
    provider._client.chat.completions.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["text", "json_object", "json_schema"])
async def test_native_schema_or_text_fallback_without_temperature_retry(mode):
    with patch("anthropic.AsyncAnthropic"):
        provider = AnthropicProvider()
    provider.model_capabilities = {"arbitrary-model": {"structured_output": mode}}
    provider._client.messages.create = AsyncMock(return_value=SimpleNamespace(
        content=[SimpleNamespace(type="text", text="{}")], stop_reason="end_turn", usage=None))
    await request(provider)
    wire = provider._client.messages.create.call_args.kwargs
    assert ("output_config" in wire) == (mode == "json_schema")
    assert "thinking" not in wire
    provider._client.messages.create = AsyncMock(side_effect=Exception("temperature is not supported"))
    result = await request(provider)
    assert result.finish_reason == "error" and provider._client.messages.create.await_count == 1


def test_factory_carries_exact_route_profile_and_rejects_request_overwrites():
    cfg = Config.model_validate({"agents": {"defaults": {"model": "future", "provider": "custom"}},
        "providers": {"custom": {"modelCapabilities": {"future": {
            "structuredOutput": "json_schema", "contextWindowTokens": 8000,
            "disableThinkingBody": {"enable_thinking": False}}}}}})
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = make_provider(cfg)
    cap = provider.structured_capabilities("future")
    assert cap["response_mode"] == "json_schema" and cap["context_window_tokens"] == 8000
    assert provider.structured_capabilities("unknown")["response_mode"] == "text"
    with pytest.raises(ValueError, match="thinking/reasoning"):
        ProviderModelCapabilities(disable_thinking_body={"messages": []})


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", [None, "length", "stop"])
async def test_structured_response_cannot_invent_completion(finish):
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider(spec=find_by_name("custom"))
    provider._client.chat.completions.create = AsyncMock(return_value={"choices": [{
        "message": {"content": '{"order":["G","C","D"]}'}, "finish_reason": finish}]})
    response = await request(provider)
    assert response.finish_reason == (finish or "unknown")


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [None, "", '{"order":["G","C","D"]}'])
@pytest.mark.parametrize("sdk_object", [False, True])
async def test_structured_response_never_promotes_reasoning(content, sdk_object):
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider(spec=find_by_name("custom"))
    raw = {"choices": [{"index": 0, "message": {"role": "assistant", "content": content,
           "reasoning_content": '{"order":["D","C","G"]}'}, "finish_reason": "stop"}]}
    if sdk_object:
        from openai.types.chat import ChatCompletion
        raw = ChatCompletion.model_validate({**raw, "id": "test", "created": 0, "model": "future",
                                            "object": "chat.completion"})
    provider._client.chat.completions.create = AsyncMock(return_value=raw)
    response = await request(provider)
    assert response.content == content
    assert response.reasoning_content == '{"order":["D","C","G"]}'
