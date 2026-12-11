"""预算检查点：通用确定性兜底——用掉设定比例迭代预算仍未完成时强制复盘。

针对真实 run 实证的框架盲区：动作多样、输出各异、观察新颖度高的长程 thrash
会绕过所有模式类停滞检测（progress/milestone），396 步烧满 max_iterations 且
零在线干预。本检查点纯按迭代计数触发，对任务无感知。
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
from sn_agent.runtime.trace import TraceRecorder

pytestmark = pytest.mark.usefixtures("action_executor_only")


def _decision(wm: str) -> str:
    payload = json.dumps({"working_memory": wm, "reasoning": ""}, ensure_ascii=False)
    return f"```json\n{payload}\n```\n"


def _patch_provider(monkeypatch, responses: list[LLMResponse]):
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


def _budget_recoveries(tmp_path, session_id):
    run = TraceRecorder(tmp_path / "data" / "runs" / session_id).read_run()
    return [r for r in (run.progress_recoveries or [])
            if "budget checkpoint" in (r.get("detail") or "")]


@pytest.mark.asyncio
async def test_budget_checkpoint_fires_on_unfinished_long_run(tmp_path, monkeypatch):
    """动作各异、永不收尾的长程 run：模式检测抓不到，预算检查点仍确定性触发。"""
    # 每轮发不同的 exec（不同动作 + 不同输出 → 绕过 ProgressMonitor 的 repeated），永不 final
    responses = [
        LLMResponse(
            content=_decision(f"忙 {i}"),
            tool_calls=[ToolCallRequest(id=f"c{i}", name="exec",
                                        arguments={"command": f"echo step{i}"})],
            usage={},
        )
        for i in range(40)
    ]
    _patch_provider(monkeypatch, responses)
    console = Console(file=StringIO(), width=200, force_terminal=False)

    from sn_agent.runtime.agent import run_task

    # max=30（≥ _MIN_BUDGET_ITERS）→ 50%/80% 检查点在第 15、24 步触发
    result = await run_task(
        "长程任务", config=_config(tmp_path), session_id="budget-1",
        hook=ConsoleHook(console), max_steps=30,
    )
    assert result.stop_reason == "max_iterations"
    budget = _budget_recoveries(tmp_path, "budget-1")
    assert len(budget) == 2, f"应在 50%/80% 各触发一次，实际 {budget}"
    assert "50%" in budget[0]["detail"] and "80%" in budget[1]["detail"]


@pytest.mark.asyncio
async def test_budget_checkpoint_silent_when_task_finishes_early(tmp_path, monkeypatch):
    """任务早早收尾（未逼近预算）→ 不触发预算检查点，无误报。"""
    responses = [
        LLMResponse(content=_decision("完成") + "答案", tool_calls=[], usage={}),
    ]
    _patch_provider(monkeypatch, responses)
    console = Console(file=StringIO(), width=200, force_terminal=False)

    from sn_agent.runtime.agent import run_task

    # max=40（≥ 阈值）→ 唯一“不触发”的原因是任务第 1 步就收尾、远未逼近预算
    await run_task(
        "简单任务", config=_config(tmp_path), session_id="budget-2",
        hook=ConsoleHook(console), max_steps=40,
    )
    assert _budget_recoveries(tmp_path, "budget-2") == []
