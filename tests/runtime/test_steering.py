"""转向通道：在下一次模型调用之前把消息插进上下文，用于运行中途纠偏。

与既有 ``injection_callback`` 的区别是**取用时机**：
- 注入（follow-up 语义）：模型调用之后、错误路径或收尾时取用，等于排队一项后续
  工作；中途想改方向必须等整轮跑完。
- 转向（steering 语义）：每个回合边界、进入上下文治理之前取用，当轮即可达模型。

实证背景：规则停滞时只能干等一轮跑完，没有中途纠偏的入口。
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from sn_agent.runtime.providers.base import LLMResponse


def _spec(**kwargs):
    from sn_agent.runtime.runner import AgentRunSpec

    tools = MagicMock()
    tools.get_definitions.return_value = []
    defaults = dict(
        initial_messages=[{"role": "user", "content": "开始"}],
        tools=tools,
        model="m",
        max_iterations=1,
        max_tool_result_chars=1000,
    )
    defaults.update(kwargs)
    return AgentRunSpec(**defaults)


class TestDrainSteering:
    @pytest.mark.asyncio
    async def test_no_callback_returns_empty(self):
        from sn_agent.runtime.runner import AgentRunner

        runner = AgentRunner(MagicMock())
        assert await runner._drain_steering(_spec()) == []

    @pytest.mark.asyncio
    async def test_normalizes_plain_objects_to_user_messages(self):
        from sn_agent.runtime.runner import AgentRunner

        class _Msg:
            def __init__(self, content):
                self.content = content

        async def cb():
            return [_Msg("改用二分法"), _Msg("别再重试同一条命令")]

        runner = AgentRunner(MagicMock())
        assert await runner._drain_steering(_spec(steering_callback=cb)) == [
            {"role": "user", "content": "改用二分法"},
            {"role": "user", "content": "别再重试同一条命令"},
        ]

    @pytest.mark.asyncio
    async def test_caps_per_turn(self):
        from sn_agent.runtime.runner import _MAX_STEERING_PER_TURN, AgentRunner

        async def cb():
            return [f"m{i}" for i in range(_MAX_STEERING_PER_TURN + 2)]

        runner = AgentRunner(MagicMock())
        result = await runner._drain_steering(_spec(steering_callback=cb))
        assert len(result) == _MAX_STEERING_PER_TURN

    @pytest.mark.asyncio
    async def test_limit_is_passed_to_aware_callbacks(self):
        from sn_agent.runtime.runner import _MAX_STEERING_PER_TURN, AgentRunner

        seen: list[int] = []

        async def cb(*, limit: int):
            seen.append(limit)
            return []

        runner = AgentRunner(MagicMock())
        await runner._drain_steering(_spec(steering_callback=cb))
        assert seen == [_MAX_STEERING_PER_TURN]

    @pytest.mark.asyncio
    async def test_callback_failure_does_not_break_run(self):
        """取不到转向消息不该让整个 run 挂掉。"""
        from sn_agent.runtime.runner import AgentRunner

        async def cb():
            raise RuntimeError("队列炸了")

        runner = AgentRunner(MagicMock())
        assert await runner._drain_steering(_spec(steering_callback=cb)) == []

    @pytest.mark.asyncio
    async def test_blank_content_ignored(self):
        from sn_agent.runtime.runner import AgentRunner

        async def cb():
            return ["   ", "有效内容"]

        runner = AgentRunner(MagicMock())
        assert await runner._drain_steering(_spec(steering_callback=cb)) == [
            {"role": "user", "content": "有效内容"},
        ]


class TestSteeringReachesModel:
    """核心契约：转向消息必须在**本轮**模型调用里就能看到。"""

    @pytest.mark.asyncio
    async def test_message_present_in_first_model_call(self):
        from sn_agent.runtime.runner import AgentRunner

        captured: list[list[dict]] = []

        async def chat_with_retry(*, messages, **kwargs):
            captured.append([dict(m) for m in messages])
            return LLMResponse(content="好的", tool_calls=[], usage={})

        provider = MagicMock()
        provider.chat_with_retry = chat_with_retry

        fired = {"n": 0}

        async def steering_cb():
            fired["n"] += 1
            return ["改用二分法"] if fired["n"] == 1 else []

        runner = AgentRunner(provider)
        await runner.run(_spec(steering_callback=steering_cb))

        assert captured, "模型未被调用"
        texts = " ".join(
            str(m.get("content")) for m in captured[0] if m.get("role") == "user"
        )
        assert "改用二分法" in texts, "转向消息未进入本轮模型上下文"

    @pytest.mark.asyncio
    async def test_no_callback_leaves_context_untouched(self):
        """未配置转向回调时，上下文必须和以前逐字一致。"""
        from sn_agent.runtime.runner import AgentRunner

        captured: list[list[dict]] = []

        async def chat_with_retry(*, messages, **kwargs):
            captured.append([dict(m) for m in messages])
            return LLMResponse(content="好的", tool_calls=[], usage={})

        provider = MagicMock()
        provider.chat_with_retry = chat_with_retry

        runner = AgentRunner(provider)
        await runner.run(_spec())
        assert captured[0][-1]["content"] == "开始"
