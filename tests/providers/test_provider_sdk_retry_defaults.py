from unittest.mock import patch

from sn_agent.runtime.providers.anthropic_provider import AnthropicProvider
from sn_agent.runtime.providers.openai_compat_provider import OpenAICompatProvider


def test_openai_compat_disables_sdk_retries_by_default() -> None:
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI") as mock_client:
        OpenAICompatProvider(api_key="sk-test", default_model="gpt-4o")

    kwargs = mock_client.call_args.kwargs
    assert kwargs["max_retries"] == 0
    assert kwargs["timeout"] == 180.0


def test_anthropic_disables_sdk_retries_by_default() -> None:
    with patch("anthropic.AsyncAnthropic") as mock_client:
        AnthropicProvider(api_key="sk-test", default_model="claude-sonnet-4-5")

    kwargs = mock_client.call_args.kwargs
    assert kwargs["max_retries"] == 0
    assert kwargs["timeout"] == 180.0


def test_provider_request_timeout_can_be_overridden(monkeypatch) -> None:
    monkeypatch.setenv("SN_AGENT_LLM_REQUEST_TIMEOUT_S", "45")
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI") as mock_client:
        OpenAICompatProvider(api_key="sk-test", default_model="gpt-4o")

    assert mock_client.call_args.kwargs["timeout"] == 45.0


def test_openai_compat_accepts_a_call_site_timeout_default() -> None:
    with patch("sn_agent.runtime.providers.openai_compat_provider.AsyncOpenAI") as mock_client:
        OpenAICompatProvider(
            api_key="sk-test",
            default_model="gpt-4o",
            request_timeout_seconds=300.0,
        )

    assert mock_client.call_args.kwargs["timeout"] == 300.0


def test_anthropic_accepts_a_call_site_timeout_default() -> None:
    with patch("anthropic.AsyncAnthropic") as mock_client:
        AnthropicProvider(
            api_key="sk-test",
            default_model="claude-sonnet-4-5",
            request_timeout_seconds=300.0,
        )

    assert mock_client.call_args.kwargs["timeout"] == 300.0
