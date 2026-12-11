from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sn_agent.config.loader import resolve_config_env_vars
from sn_agent.config.schema import Config
from sn_agent.runtime.goal.session import GoalSessionDriver
from sn_agent.runtime.providers import factory


def test_goal_model_budgets_use_the_original_defaults():
    defaults = Config().agents.defaults
    assert defaults.goal_reflection_max_tokens == 32_768
    assert defaults.goal_fast_reflection_max_tokens == 4096
    assert "goal_consultation_max_tokens" not in type(defaults).model_fields
    assert "goal_consultation_timeout_seconds" not in type(defaults).model_fields


def test_unconfigured_goal_preserves_existing_model_and_provider():
    config = Config()
    assert factory.goal_model_config(config) is config


def test_goal_transport_is_independent_even_with_same_provider(monkeypatch):
    config = Config.model_validate({
        "agents": {"defaults": {"model": "action-model", "provider": "custom", "maxTokens": 8192},
                   "goal": {"llm": {"model": "goal-model", "provider": "custom",
                                    "apiBase": "https://goal.example/v1", "apiKey": "${GOAL_TEST_KEY}",
                                    "extraHeaders": {"X-Role": "goal"}}}},
        "providers": {"custom": {"apiBase": "https://action.example/v1", "apiKey": "action-key"}},
    })
    monkeypatch.setenv("GOAL_TEST_KEY", "goal-key")
    config = resolve_config_env_vars(config)
    original = config.model_dump()
    goal = factory.goal_model_config(config)
    assert goal.agents.defaults.model == "goal-model"
    assert goal.get_provider_name() == "custom"
    assert goal.get_api_key() == "goal-key"
    assert goal.get_api_base() == "https://goal.example/v1"
    assert goal.get_provider().extra_headers == {"X-Role": "goal"}
    assert goal.agents.defaults.max_tokens == config.agents.defaults.max_tokens
    assert goal.agents.defaults.goal_reflection_max_tokens == config.agents.defaults.goal_reflection_max_tokens
    assert goal.agents.budget == config.agents.budget
    assert config.model_dump() == original
    assert Config.model_validate(config.model_dump(by_alias=True)).agents.goal == config.agents.goal


def test_goal_extra_body_reaches_goal_requests_without_touching_action():
    """agents.goal.llm.extraBody 此前被静默丢弃；现在应进入 Goal 请求体，Action 不受影响。"""
    config = Config.model_validate({
        "agents": {"defaults": {"model": "deepseek-v4.1-flash", "provider": "custom"},
                   "goal": {"llm": {"model": "deepseek-v4.1-flash", "provider": "custom",
                                    "extraBody": {"reasoning_effort": "none"}}}},
        "providers": {"custom": {"apiBase": "https://gw.example/v1", "apiKey": "k",
                                 "extraBody": {"keep": "action"}}},
    })
    goal = factory.goal_model_config(config)
    assert goal.agents.goal.llm.extra_body == {"reasoning_effort": "none"}
    goal_body = factory.make_provider(goal)._build_kwargs(
        [{"role": "user", "content": "hi"}], None, "deepseek-v4.1-flash", 64, 0, None, None,
    )["extra_body"]
    assert goal_body == {"reasoning_effort": "none"}
    assert config.get_provider().extra_body == {"keep": "action"}
    action_body = factory.make_provider(config)._build_kwargs(
        [{"role": "user", "content": "hi"}], None, "deepseek-v4.1-flash", 64, 0, None, None,
    )["extra_body"]
    assert action_body == {"keep": "action"}


def test_goal_model_only_uses_auto_routing_not_action_forced_provider():
    config = Config()
    config.agents.defaults.provider = "anthropic"
    config.agents.goal.llm.model = "deepseek/goal-model"
    config.providers.deepseek.api_key = "test-key"
    goal = factory.goal_model_config(config)
    assert goal.agents.defaults.provider == "auto"
    assert goal.get_provider_name() == "deepseek"
    assert config.agents.defaults.provider == "anthropic"


@pytest.mark.asyncio
@pytest.mark.parametrize("separate", [False, True])
async def test_goal_provider_ownership_and_shared_budget(tmp_path, monkeypatch, separate):
    config = Config()
    action, goal = SimpleNamespace(aclose=AsyncMock()), SimpleNamespace(aclose=AsyncMock())
    if separate:
        config.agents.goal.llm.model = "goal-model"
    seen = []
    def make(cfg):
        seen.append(cfg.agents.defaults.model)
        return goal
    monkeypatch.setattr(factory, "make_provider", make)
    session = SimpleNamespace(config=config, _provider=action, run_dir=tmp_path)
    driver = GoalSessionDriver(session)
    assert driver.model_session._provider.provider is (goal if separate else action)
    assert seen == (["goal-model"] if separate else [])
    driver._consume_usage({"prompt_tokens": 12, "completion_tokens": 3})
    assert driver.usage == {"prompt_tokens": 12, "completion_tokens": 3}
    await driver.aclose()
    await driver.aclose()
    assert goal.aclose.await_count == int(separate)
    action.aclose.assert_not_awaited()
