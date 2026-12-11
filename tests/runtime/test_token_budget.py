"""token 硬预算（agents.budget.maxTotalTokens）：schema 解析 + 主循环终止。

背景：预算此前只有迭代数一个维度，而单轮上下文可达数万 token，
长任务在无人值守下会烧掉远超预期的额度。
"""

from __future__ import annotations

import json
from io import StringIO
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from sn_agent.config.schema import Config
from sn_agent.console import ConsoleHook
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.runner import AgentRunner

pytestmark = pytest.mark.usefixtures("action_executor_only")


class TestTokenBudgetSchema:
    def test_default_is_unlimited(self):
        """缺省不限制：保持既有行为，避免升级即中断存量长任务。"""
        assert Config().agents.budget.max_total_tokens is None

    def test_camel_case_key_parses(self):
        config = Config.model_validate(
            {"agents": {"budget": {"maxTotalTokens": 123456}}}
        )
        assert config.agents.budget.max_total_tokens == 123456


class TestUsedTokens:
    def test_sums_prompt_and_completion_only(self):
        """provider 常额外回传 total_tokens；全量求和会重复计入。"""
        usage = {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130}
        assert AgentRunner._used_tokens(usage) == 130

    def test_missing_keys_count_as_zero(self):
        assert AgentRunner._used_tokens({}) == 0
        assert AgentRunner._used_tokens({"prompt_tokens": 7}) == 7


# ---------- 端到端：run_task 走 config 接线 ----------


def _decision(wm: str, trailing: str = "") -> str:
    payload = json.dumps({"working_memory": wm, "reasoning": ""}, ensure_ascii=False)
    return f"```json\n{payload}\n```\n{trailing}"


def _patch_provider(monkeypatch, responses: list[LLMResponse]) -> None:
    calls = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        resp = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return resp

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)


def _config(tmp_path) -> Config:
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    return config


def _busy_responses(n: int, *, tokens_per_call: int) -> list[LLMResponse]:
    return [
        LLMResponse(
            content=_decision(f"忙 {i}"),
            tool_calls=[
                ToolCallRequest(id=f"c{i}", name="exec", arguments={"command": f"echo step{i}"})
            ],
            usage={"prompt_tokens": tokens_per_call, "completion_tokens": 0},
        )
        for i in range(n)
    ]


@pytest.mark.asyncio
async def test_budget_stops_run_before_max_steps(tmp_path, monkeypatch):
    """每轮 100 token、上限 250 → 第 3 轮轮首判定超限，远早于 30 步预算。"""
    _patch_provider(monkeypatch, _busy_responses(40, tokens_per_call=100))
    config = _config(tmp_path)
    config.agents.budget.max_total_tokens = 250
    console = Console(file=StringIO(), width=200, force_terminal=False)

    from sn_agent.runtime.agent import run_task

    result = await run_task(
        "长程任务", config=config, session_id="tb-1",
        hook=ConsoleHook(console), max_steps=30,
    )
    assert result.stop_reason == "token_budget_exhausted"
    assert result.steps < 30
    assert "token budget" in (result.final_content or "").lower()


@pytest.mark.asyncio
async def test_unlimited_budget_runs_to_max_iterations(tmp_path, monkeypatch):
    """缺省 None → 行为与加此功能之前完全一致，仍由迭代数收口。"""
    _patch_provider(monkeypatch, _busy_responses(40, tokens_per_call=100))
    config = _config(tmp_path)
    assert config.agents.budget.max_total_tokens is None
    console = Console(file=StringIO(), width=200, force_terminal=False)

    from sn_agent.runtime.agent import run_task

    result = await run_task(
        "长程任务", config=config, session_id="tb-2",
        hook=ConsoleHook(console), max_steps=4,
    )
    assert result.stop_reason == "max_iterations"


@pytest.mark.asyncio
async def test_budget_above_actual_usage_does_not_trigger(tmp_path, monkeypatch):
    """上限高于实际用量 → 不干扰正常收尾。"""
    _patch_provider(monkeypatch, [
        LLMResponse(
            content=_decision("完成", "任务已完成"),
            tool_calls=[],
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        ),
    ])
    config = _config(tmp_path)
    config.agents.budget.max_total_tokens = 1_000_000
    console = Console(file=StringIO(), width=200, force_terminal=False)

    from sn_agent.runtime.agent import run_task

    result = await run_task(
        "简单任务", config=config, session_id="tb-3",
        hook=ConsoleHook(console), max_steps=10,
    )
    assert result.stop_reason == "completed"


def test_budget_exhaustion_is_classified_as_incomplete():
    """与 max_iterations 同语义：循环跑完了，任务没验证完成。

    task_outcome 会流进奖励/进化管线，落成 unverified 会让预算耗尽的 run 被误分类。
    """
    from sn_agent.runtime.action_outcome import task_outcome_from_terminal

    assert task_outcome_from_terminal(
        None, stop_reason="token_budget_exhausted", error=None
    ) == "incomplete"
    assert task_outcome_from_terminal(
        None, stop_reason="max_iterations", error=None
    ) == "incomplete"
