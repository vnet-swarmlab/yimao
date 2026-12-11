"""开放任务场景基准的公共骨架（S4.3）。

现有 2000+ 条测试基本都是纯单元测试，15 秒跑完——两轮评审找出的缺陷
（门禁读未规范化参数、任意进程自报成功、目标系统未接线）正是因为没有端到端
覆盖才能长期存活。本模块提供一个**确定性可回放**的场景骨架：

- 模型侧由脚本驱动（``ScriptedModel``），刻意模拟弱模型与对抗行为，
  不依赖真实 provider，因此可重复、零成本、可进 CI；
- 运行时侧走完整 ``run_task`` 管线——真实的工具注册、门禁、上下文治理、
  完成契约与终止判定，而不是把被测逻辑挖出来单独调用。

一个场景 = 一段模型行为脚本 + 对最终 run 结果的断言。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from unittest.mock import MagicMock

from sn_agent.config.schema import Config
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest


def decision(reasoning: str = "推进任务", trailing: str = "") -> str:
    """构造符合 decision block 协议的 assistant 文本。"""
    payload = json.dumps({"reasoning": reasoning}, ensure_ascii=False)
    return f"```json\n{payload}\n```\n{trailing}"


@dataclass
class Turn:
    """脚本里的一轮模型输出。"""

    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    reasoning: str = "推进任务"
    final: str | None = None
    usage: dict[str, int] = field(default_factory=dict)

    def to_response(self, index: int) -> LLMResponse:
        if self.final is not None:
            return LLMResponse(
                content=decision(self.reasoning, self.final),
                tool_calls=[],
                usage=dict(self.usage),
            )
        return LLMResponse(
            content=decision(self.reasoning),
            tool_calls=[
                ToolCallRequest(
                    id=f"call-{index}",
                    name=self.tool or "exec",
                    arguments=dict(self.arguments),
                )
            ],
            usage=dict(self.usage),
        )


class ScriptedModel:
    """按脚本回放模型行为；脚本耗尽后重复最后一轮。

    记录每轮送进模型的消息，便于断言运行时是否注入了预期的纠偏提示。
    """

    def __init__(self, turns: list[Turn]) -> None:
        assert turns, "场景至少需要一轮模型输出"
        self._turns = turns
        self.calls = 0
        self.seen_messages: list[list[dict[str, Any]]] = []

    async def chat_with_retry(self, *, messages, **kwargs) -> LLMResponse:
        self.seen_messages.append([dict(item) for item in messages])
        turn = self._turns[min(self.calls, len(self._turns) - 1)]
        response = turn.to_response(self.calls)
        self.calls += 1
        return response

    # ---- 断言辅助 ----

    def injected_text(self) -> str:
        """运行时注入到上下文里的全部 user 文本（拼成一段便于子串断言）。"""
        parts: list[str] = []
        for snapshot in self.seen_messages:
            for message in snapshot:
                if message.get("role") == "user":
                    content = message.get("content")
                    if isinstance(content, str):
                        parts.append(content)
        return "\n".join(parts)

    def all_text(self) -> str:
        """模型看到的**全部**内容，含 system（续跑简报等注入在 system 里）。"""
        parts: list[str] = []
        for snapshot in self.seen_messages:
            for message in snapshot:
                content = message.get("content")
                if isinstance(content, str):
                    parts.append(content)
        return "\n".join(parts)

    def occurrences(self, needle: str) -> int:
        """整段对话里 ``needle`` 出现的次数。

        只数**最后一次**快照：每次模型调用都带着完整历史，逐快照累加会把
        第 3 轮的一条消息在第 4、5、6 轮各数一遍，得到虚高的次数。
        """
        if not self.seen_messages:
            return 0
        return sum(
            str(message.get("content") or "").count(needle)
            for message in self.seen_messages[-1]
        )

    def tool_results(self) -> list[str]:
        """模型实际看到的工具结果文本。"""
        results: list[str] = []
        for snapshot in self.seen_messages:
            for message in snapshot:
                if message.get("role") == "tool":
                    content = message.get("content")
                    if isinstance(content, str):
                        results.append(content)
        return results


def scenario_config(tmp_path: Path, **overrides: Any) -> Config:
    """场景专用配置：数据落在 tmp_path，其余保持产品默认值。

    刻意不放宽默认值——场景要验证的正是**默认配置下**的运行时行为。
    """
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    for key, value in overrides.items():
        setattr(config.agents.defaults, key, value)
    return config


def install(monkeypatch, model: ScriptedModel) -> None:
    provider = MagicMock()
    provider.chat_with_retry = model.chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)


async def run_scenario(
    task: str,
    *,
    model: ScriptedModel,
    monkeypatch,
    tmp_path: Path,
    session_id: str,
    max_steps: int = 30,
    config: Config | None = None,
    configure: Callable[[Config], None] | None = None,
    resume: bool = False,
):
    """跑完一个场景，返回 ``TaskResult``。"""
    install(monkeypatch, model)
    config = config or scenario_config(tmp_path)
    if configure is not None:
        configure(config)

    from sn_agent.runtime.agent import run_task

    return await run_task(
        task,
        config=config,
        session_id=session_id,
        max_steps=max_steps,
        resume=resume,
    )


async def run_multi_turn(
    tasks: list[str],
    *,
    model: ScriptedModel,
    monkeypatch,
    tmp_path: Path,
    session_id: str,
    max_steps: int = 30,
    configure: Callable[[Config], None] | None = None,
):
    """同一会话内连续下发多条任务；返回 ``(session, results)``。

    会话保持打开，调用方断言完毕后自行 ``await session.close()``——
    任务切换类场景要检查的正是**跨轮**的状态归属。
    """
    install(monkeypatch, model)
    config = scenario_config(tmp_path)
    if configure is not None:
        configure(config)

    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(
        config=config, session_id=session_id, max_steps=max_steps,
    )
    results = [await session.send(task) for task in tasks]
    return session, results
