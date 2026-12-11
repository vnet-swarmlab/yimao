"""Tests for reasoning_content extraction in OpenAICompatProvider.

Covers non-streaming (_parse) and streaming (_parse_chunks) paths for
providers that return a reasoning_content field (e.g. MiMo, DeepSeek-R1).
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.providers.openai_compat_provider import OpenAICompatProvider

# ── _parse: non-streaming ─────────────────────────────────────────────────


def test_parse_dict_extracts_reasoning_content() -> None:
    """reasoning_content at message level is surfaced in LLMResponse."""
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider()

    response = {
        "choices": [{
            "message": {
                "content": "42",
                "reasoning_content": "Let me think step by step…",
            },
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
    }

    result = provider._parse(response)

    assert result.content == "42"
    assert result.reasoning_content == "Let me think step by step…"


def test_parse_dict_reasoning_content_none_when_absent() -> None:
    """reasoning_content is None when the response doesn't include it."""
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider()

    response = {
        "choices": [{
            "message": {"content": "hello"},
            "finish_reason": "stop",
        }],
    }

    result = provider._parse(response)

    assert result.reasoning_content is None


# ── _parse_chunks: streaming dict branch ─────────────────────────────────


def test_parse_chunks_dict_accumulates_reasoning_content() -> None:
    """reasoning_content deltas in dict chunks are joined into one string."""
    chunks = [
        {
            "choices": [{
                "finish_reason": None,
                "delta": {"content": None, "reasoning_content": "Step 1. "},
            }],
        },
        {
            "choices": [{
                "finish_reason": None,
                "delta": {"content": None, "reasoning_content": "Step 2."},
            }],
        },
        {
            "choices": [{
                "finish_reason": "stop",
                "delta": {"content": "answer"},
            }],
        },
    ]

    result = OpenAICompatProvider._parse_chunks(chunks)

    assert result.content == "answer"
    assert result.reasoning_content == "Step 1. Step 2."


def test_parse_chunks_dict_reasoning_content_none_when_absent() -> None:
    """reasoning_content is None when no chunk contains it."""
    chunks = [
        {"choices": [{"finish_reason": "stop", "delta": {"content": "hi"}}]},
    ]

    result = OpenAICompatProvider._parse_chunks(chunks)

    assert result.content == "hi"
    assert result.reasoning_content is None


# ── _parse_chunks: streaming SDK-object branch ────────────────────────────


def _make_reasoning_chunk(reasoning: str | None, content: str | None, finish: str | None):
    delta = SimpleNamespace(content=content, reasoning_content=reasoning, tool_calls=None)
    choice = SimpleNamespace(finish_reason=finish, delta=delta)
    return SimpleNamespace(choices=[choice], usage=None)


def test_parse_chunks_sdk_accumulates_reasoning_content() -> None:
    """reasoning_content on SDK delta objects is joined across chunks."""
    chunks = [
        _make_reasoning_chunk("Think… ", None, None),
        _make_reasoning_chunk("Done.", None, None),
        _make_reasoning_chunk(None, "result", "stop"),
    ]

    result = OpenAICompatProvider._parse_chunks(chunks)

    assert result.content == "result"
    assert result.reasoning_content == "Think… Done."


def test_parse_chunks_sdk_reasoning_content_none_when_absent() -> None:
    """reasoning_content is None when SDK deltas carry no reasoning_content."""
    chunks = [_make_reasoning_chunk(None, "hello", "stop")]

    result = OpenAICompatProvider._parse_chunks(chunks)

    assert result.reasoning_content is None


def _tool_response(*, reasoning_content: str | None) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCallRequest(id="call-1", name="probe", arguments={})],
        finish_reason="tool_calls",
        reasoning_content=reasoning_content,
    )


def test_replay_protocol_rejects_tool_call_without_reasoning_content() -> None:
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider()
    history = [{
        "role": "assistant",
        "content": None,
        "reasoning_content": "opaque-previous-state",
        "tool_calls": [{"id": "old-call"}],
    }]

    result = provider._validate_response_protocol(
        _tool_response(reasoning_content=None),
        history,
        reasoning_effort="high",
    )

    assert result.finish_reason == "error"
    assert result.error_code == "missing_reasoning_content"
    assert result.error_should_retry is True
    assert result.tool_calls == []


def test_replay_protocol_is_not_inferred_from_history() -> None:
    """Opportunistic historical reasoning must not enable a permanent gate."""
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider()
    history = [{
        "role": "assistant",
        "content": None,
        "reasoning_content": "optional-previous-reasoning",
        "tool_calls": [{"id": "old-call"}],
    }]

    result = provider._validate_response_protocol(
        _tool_response(reasoning_content=None),
        history,
        reasoning_effort=None,
    )

    assert result.finish_reason == "tool_calls"
    assert result.error_code is None
    assert result.has_tool_calls is True


@pytest.mark.asyncio
async def test_replay_protocol_retries_before_returning_tool_call(monkeypatch) -> None:
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider()
    provider.chat = AsyncMock(side_effect=[
        _tool_response(reasoning_content=None),
        _tool_response(reasoning_content="opaque-current-state"),
    ])
    monkeypatch.setattr(
        "sn_agent.runtime.providers.base.asyncio.sleep",
        AsyncMock(),
    )
    history = [{
        "role": "assistant",
        "content": None,
        "reasoning_content": "opaque-previous-state",
        "tool_calls": [{"id": "old-call"}],
    }]

    result = await provider.chat_with_retry(
        messages=history,
        reasoning_effort="high",
    )

    assert result.finish_reason == "tool_calls"
    assert result.reasoning_content == "opaque-current-state"
    assert provider.chat.await_count == 2
    assert result.attempts[0]["error_kind"] == "protocol"


@pytest.mark.asyncio
async def test_responses_encrypted_state_satisfies_replay_protocol() -> None:
    """Native Responses state is valid even when no readable summary exists."""
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider()
    response = _tool_response(reasoning_content=None)
    response.provider_state = {
        "openai_responses_items": [{
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "opaque",
            "summary": [],
        }],
    }

    result = provider._validate_response_protocol(
        response,
        [],
        reasoning_effort="high",
    )

    assert result is response
    assert result.finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_replay_protocol_exhaustion_is_marked_for_outer_runner(monkeypatch) -> None:
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI"):
        provider = OpenAICompatProvider()
    provider.chat = AsyncMock(return_value=_tool_response(reasoning_content=None))
    monkeypatch.setattr(
        "sn_agent.runtime.providers.base.asyncio.sleep",
        AsyncMock(),
    )

    result = await provider.chat_with_retry(
        messages=[],
        reasoning_effort="high",
    )

    assert result.finish_reason == "error"
    assert result.error_code == "missing_reasoning_content"
    assert result.retry_exhausted is True
    assert provider.chat.await_count == 4


def test_thinking_replay_check_is_logged_for_diagnosis(monkeypatch):
    """协议判错必须留下可复盘的日志，且只落盘、不上终端。

    实证：一次 run 里 27 次调用触发该判错、17 次三连重试全败、run 以 llm_error
    收场，而事后只能靠翻 llm_io 原始日志才拼出因果——终端和运行日志里都没有
    「要求了什么 / 拿到了什么」这组关键事实。
    """
    from loguru import logger

    from sn_agent.runtime.providers.base import LLMResponse
    from sn_agent.runtime.providers.openai_compat_provider import OpenAICompatProvider

    records: list[tuple[str, str, dict]] = []
    sink_id = logger.add(
        lambda message: records.append((
            message.record["level"].name,
            message.record["message"],
            dict(message.record["extra"]),
        )),
        level="DEBUG",
    )
    try:
        response = LLMResponse(content="", finish_reason="tool_calls", usage={})
        response.tool_calls = [{"id": "1", "function": {"name": "exec", "arguments": "{}"}}]
        response.reasoning_content = None
        rejected = OpenAICompatProvider._validate_response_protocol(
            None, response, [], reasoning_effort="medium",
        )
    finally:
        logger.remove(sink_id)

    assert rejected.error_code == "missing_reasoning_content"
    diagnostics = [item for item in records if item[2].get("diag") == "llm_protocol"]
    assert len(diagnostics) == 2, "应同时记录检查结果与拒绝原因"
    assert all(level == "DEBUG" for level, _, _ in diagnostics), (
        "必须是 DEBUG：两个 stderr sink 都是 INFO，这样才不会打到终端上"
    )
    assert any("reasoning_chars=0" in message for _, message, _ in diagnostics)
    assert any("REJECTED" in message for _, message, _ in diagnostics)


def test_a_passing_check_is_also_logged(monkeypatch):
    """放行的那次也要留痕，否则无法区分「没触发」和「没走到」。"""
    from loguru import logger

    from sn_agent.runtime.providers.base import LLMResponse
    from sn_agent.runtime.providers.openai_compat_provider import OpenAICompatProvider

    records: list[str] = []
    sink_id = logger.add(
        lambda message: records.append(message.record["message"]), level="DEBUG",
    )
    try:
        response = LLMResponse(content="", finish_reason="tool_calls", usage={})
        response.tool_calls = [{"id": "1", "function": {"name": "exec", "arguments": "{}"}}]
        response.reasoning_content = None
        OpenAICompatProvider._validate_response_protocol(
            None, response, [], reasoning_effort=None,
        )
    finally:
        logger.remove(sink_id)

    assert any("enforced=False" in item for item in records)
