"""预算策略配置化（agents.budget）：schema 解析 + 检查点/收尾闸按配置生效。"""

from __future__ import annotations

import json
from io import StringIO
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console

from sn_agent.config.schema import AgentDefaults, Config
from sn_agent.console import ConsoleHook
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
from sn_agent.runtime.trace import TraceRecorder

pytestmark = pytest.mark.usefixtures("action_executor_only")


class TestBudgetConfigSchema:
    def test_context_governance_defaults_are_bounded(self):
        defaults = AgentDefaults()
        assert defaults.context_window_tokens == 65_536
        assert defaults.context_block_limit is None
        assert defaults.max_tokens == 8192
        assert defaults.max_tool_result_chars == 6000
        assert defaults.max_tool_iterations == 200

    def test_explicit_unbounded_iterations(self):
        assert AgentDefaults.model_validate({"maxToolIterations": None}).max_tool_iterations is None

    def test_unbounded_continuation_gate_accepts_no_total(self):
        from sn_agent.runtime.agent import AgentSession
        session = AgentSession()
        session.config = Config()
        session._session_meta = {"task_type": "interactive_env"}
        gate = session._build_continuation_gate()
        assert gate is not None
        assert gate(1, None) is None

    def test_legacy_generated_40k_cap_migrates_to_dynamic_budget(self):
        from sn_agent.runtime.agent import _effective_context_cap

        assert _effective_context_cap(40_000) is None
        assert _effective_context_cap(None) is None
        assert _effective_context_cap(48_000) == 48_000

    def test_defaults_match_previous_hardcoded_values(self):
        budget = Config().agents.budget
        assert budget.checkpoint_fractions == [0.5, 0.8]
        assert budget.checkpoint_min_budget == 30
        assert budget.continuation_gate_ratio == 0.7
        assert budget.max_continuation_gates == 3

    def test_camel_case_keys_parse(self):
        config = Config.model_validate({
            "agents": {"budget": {
                "checkpointFractions": [0.6],
                "checkpointMinBudget": 10,
                "continuationGateRatio": 0.5,
                "maxContinuationGates": 1,
            }}
        })
        budget = config.agents.budget
        assert budget.checkpoint_fractions == [0.6]
        assert budget.checkpoint_min_budget == 10
        assert budget.continuation_gate_ratio == 0.5
        assert budget.max_continuation_gates == 1


# ---------- 端到端：run_task 走 config 接线 ----------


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


def _busy_responses(n: int) -> list[LLMResponse]:
    return [
        LLMResponse(
            content=_decision(f"忙 {i}"),
            tool_calls=[ToolCallRequest(id=f"c{i}", name="exec",
                                        arguments={"command": f"echo step{i}"})],
            usage={},
        )
        for i in range(n)
    ]


def _budget_recoveries(tmp_path, session_id):
    run = TraceRecorder(tmp_path / "data" / "runs" / session_id).read_run()
    return [r for r in (run.progress_recoveries or [])
            if "budget checkpoint" in (r.get("detail") or "")]


@pytest.mark.asyncio
async def test_custom_fraction_fires_once(tmp_path, monkeypatch):
    """配置单一 50% 检查点 → 只触发一次（缺省是 50%/80% 两次）。"""
    _patch_provider(monkeypatch, _busy_responses(40))
    config = _config(tmp_path)
    config.agents.budget.checkpoint_fractions = [0.5]
    console = Console(file=StringIO(), width=200, force_terminal=False)

    from sn_agent.runtime.agent import run_task

    await run_task("长程任务", config=config, session_id="bc-1",
                   hook=ConsoleHook(console), max_steps=30)
    budget = _budget_recoveries(tmp_path, "bc-1")
    assert len(budget) == 1 and "50%" in budget[0]["detail"]


@pytest.mark.asyncio
async def test_min_budget_above_max_steps_disables_checkpoint(tmp_path, monkeypatch):
    """checkpoint_min_budget 抬高到超过预算 → 检查点整体停用。"""
    _patch_provider(monkeypatch, _busy_responses(40))
    config = _config(tmp_path)
    config.agents.budget.checkpoint_min_budget = 100
    console = Console(file=StringIO(), width=200, force_terminal=False)

    from sn_agent.runtime.agent import run_task

    await run_task("长程任务", config=config, session_id="bc-2",
                   hook=ConsoleHook(console), max_steps=30)
    assert _budget_recoveries(tmp_path, "bc-2") == []


@pytest.mark.asyncio
async def test_gate_ratio_zero_never_blocks(tmp_path, monkeypatch):
    """continuation_gate_ratio=0 → 有状态任务的早收尾也直接放行。"""
    captured = _patch_provider(monkeypatch, [
        LLMResponse(content=_decision("早收尾", "先到这里"), tool_calls=[], usage={}),
    ])
    config = _config(tmp_path)
    config.agents.budget.continuation_gate_ratio = 0.0

    from sn_agent.runtime.agent import run_task

    result = await run_task(
        "登录远程训练服务，持续完成长期成长目标",
        config=config, session_id="bc-3", max_steps=20,
    )
    assert result.final_content == "先到这里"
    assert not any(
        "持续推进检查点" in str(m.get("content", ""))
        for msgs in captured for m in msgs
    )


# ---------- runner 层：max_continuation_gates 按 spec 生效 ----------


def _tools() -> MagicMock:
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="ok")
    return tools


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


@pytest.mark.asyncio
async def test_max_continuation_gates_configurable():
    """上限配为 1：第 2 次 final（间隔足够）直接放行，不再被闸。"""
    gate_text = "[持续推进检查点] 自检"
    final = LLMResponse(content="f", tool_calls=[], usage={})
    tool = lambda i: LLMResponse(  # noqa: E731
        content="working",
        tool_calls=[ToolCallRequest(id=f"c{i}", name="exec", arguments={"command": "x"})],
        usage={},
    )
    responses = [final, tool(1), tool(2), tool(3), final]
    provider = _provider(responses)
    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "go"}],
        tools=_tools(),
        model="test-model",
        max_iterations=30,
        max_tool_result_chars=AgentDefaults().max_tool_result_chars,
        continuation_gate=lambda used, total: gate_text,
        max_continuation_gates=1,
    ))
    gates = sum(
        1
        for messages in provider.seen_messages
        for message in messages
        if message.get("role") == "user"
        and gate_text in str(message.get("content", ""))
    )
    assert gates == 1
    assert all(
        gate_text not in str(message.get("content", ""))
        for message in result.messages
    )
    assert result.stop_reason == "completed"
