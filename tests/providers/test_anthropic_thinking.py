"""Tests for Anthropic provider thinking / reasoning_effort modes."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from sn_agent.runtime.providers.anthropic_provider import AnthropicProvider


def _make_provider(model: str = "claude-sonnet-4-6") -> AnthropicProvider:
    with patch("anthropic.AsyncAnthropic"):
        return AnthropicProvider(api_key="sk-test", default_model=model)


def _build(provider: AnthropicProvider, reasoning_effort: str | None, **overrides):
    defaults = dict(
        messages=[{"role": "user", "content": "hello"}],
        tools=None,
        model=None,
        max_tokens=4096,
        temperature=0.7,
        reasoning_effort=reasoning_effort,
        tool_choice=None,
        supports_caching=False,
    )
    defaults.update(overrides)
    return provider._build_kwargs(**defaults)


def test_adaptive_sets_type_adaptive() -> None:
    kw = _build(_make_provider(), "adaptive")
    assert kw["thinking"] == {"type": "adaptive"}


def test_adaptive_forces_temperature_one() -> None:
    kw = _build(_make_provider(), "adaptive")
    assert kw["temperature"] == 1.0


def test_adaptive_does_not_inflate_max_tokens() -> None:
    kw = _build(_make_provider(), "adaptive", max_tokens=2048)
    assert kw["max_tokens"] == 2048


def test_adaptive_no_budget_tokens() -> None:
    kw = _build(_make_provider(), "adaptive")
    assert "budget_tokens" not in kw["thinking"]


def test_high_uses_enabled_with_budget() -> None:
    kw = _build(_make_provider(), "high", max_tokens=4096)
    assert kw["thinking"]["type"] == "enabled"
    assert kw["thinking"]["budget_tokens"] == max(8192, 4096)
    assert kw["max_tokens"] >= kw["thinking"]["budget_tokens"] + 4096


def test_low_uses_small_budget() -> None:
    kw = _build(_make_provider(), "low")
    assert kw["thinking"] == {"type": "enabled", "budget_tokens": 1024}


def test_none_does_not_enable_thinking() -> None:
    kw = _build(_make_provider(), None)
    assert "thinking" not in kw
    assert kw["temperature"] == 0.7


def test_claude_48_omits_deprecated_temperature() -> None:
    kw = _build(_make_provider("claude-opus-4-8"), None)
    assert "temperature" not in kw


def test_claude_48_thinking_omits_deprecated_temperature() -> None:
    kw = _build(_make_provider("claude-opus-4-8"), "adaptive")
    assert kw["thinking"] == {"type": "adaptive"}
    assert "temperature" not in kw


def test_anthropic_api_base_strips_trailing_v1() -> None:
    with patch("anthropic.AsyncAnthropic") as mock_client:
        provider = AnthropicProvider(
            api_key="sk-test",
            api_base="http://localhost:8080/v1/",
            default_model="claude-opus-4-8",
        )

    assert provider.api_base == "http://localhost:8080"
    assert mock_client.call_args.kwargs["base_url"] == "http://localhost:8080"


@pytest.mark.asyncio
async def test_temperature_deprecated_error_retries_without_temperature() -> None:
    class FakeTemperatureError(Exception):
        body = {
            "error": {
                "message": "`temperature` is deprecated for this model.",
                "type": "server_error",
            }
        }

    fake_response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")],
        stop_reason="end_turn",
        usage=None,
    )
    fake_client = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(side_effect=[
            FakeTemperatureError(),
            fake_response,
        ]))
    )

    with patch("anthropic.AsyncAnthropic", return_value=fake_client):
        provider = AnthropicProvider(api_key="sk-test", default_model="claude-sonnet-4-6")

    response = await provider.chat(
        messages=[{"role": "user", "content": "hello"}],
        model="claude-sonnet-4-6",
        temperature=0.7,
    )

    assert response.content == "ok"
    first_call, second_call = fake_client.messages.create.await_args_list
    assert "temperature" in first_call.kwargs
    assert "temperature" not in second_call.kwargs
