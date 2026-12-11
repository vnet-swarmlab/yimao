"""Tests for the runner's stuck-detection / reflection nudge."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.config.schema import AgentDefaults
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
from sn_agent.utils.runtime import STUCK_REFLECTION_PROMPT

_MAX_TOOL_RESULT_CHARS = AgentDefaults().max_tool_result_chars


def _always_tool_call_provider() -> MagicMock:
    """Provider that requests one tool call on every turn (never finalizes)."""
    provider = MagicMock()
    n = {"i": 0}
    provider.seen_messages = []

    async def chat_with_retry(*, messages, **kwargs):
        n["i"] += 1
        provider.seen_messages.append([dict(message) for message in messages])
        return LLMResponse(
            content="trying",
            tool_calls=[ToolCallRequest(id=f"c{n['i']}", name="exec", arguments={"command": "x"})],
            usage={},
        )

    provider.chat_with_retry = chat_with_retry
    return provider


def _reflection_count(messages: list[dict]) -> int:
    return sum(
        1
        for m in messages
        if m.get("role") == "user" and STUCK_REFLECTION_PROMPT in str(m.get("content", ""))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("goal_managed", [False, True])
async def test_injects_reflection_after_consecutive_failures(goal_managed):
    """Three consecutive all-failed iterations trigger exactly one reflection nudge."""
    provider = _always_tool_call_provider()
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=RuntimeError("boom"))

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "go"}],
        tools=tools,
        model="test-model",
        max_iterations=6,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        action_handoff=(lambda context: None) if goal_managed else None,
    ))

    # One nudge per failure streak, even though failures continue past the threshold.
    assert _reflection_count(result.messages) == 0
    assert sum(_reflection_count(batch) for batch in provider.seen_messages) == 1


@pytest.mark.asyncio
async def test_no_reflection_when_failures_are_interspersed_with_success():
    """A success resets the streak, so the threshold is never reached."""
    provider = _always_tool_call_provider()
    tools = MagicMock()
    tools.get_definitions.return_value = []
    # fail, fail, ok, fail, fail, fail  -> max consecutive failures before a
    # success is 2 (< threshold of 3) until the very end.
    tools.execute = AsyncMock(side_effect=[
        RuntimeError("e1"), RuntimeError("e2"), "ok", RuntimeError("e3"), RuntimeError("e4"),
    ])

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "go"}],
        tools=tools,
        model="test-model",
        max_iterations=5,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert _reflection_count(result.messages) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("goal_managed", [False, True])
async def test_semantic_failures_keep_telemetry_without_duplicate_goal_checkpoint(goal_managed):
    provider = MagicMock()
    calls = {"n": 0}
    seen_messages: list[list[dict]] = []

    async def chat_with_retry(*, messages, **kwargs):
        calls["n"] += 1
        seen_messages.append([dict(message) for message in messages])
        return LLMResponse(
            content="trying a variant",
            tool_calls=[ToolCallRequest(
                id=f"c{calls['n']}",
                name="exec",
                arguments={"command": f"ask-variant-{calls['n']}"},
            )],
            usage={},
        )

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=[
        "对不起，无可奉告。",
        "我从没听说过这事，你去问别人吧。",
        "没听说过，没听说过。",
        "你到达了苏州。",
    ])

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "找到前往目标地点的方法"}],
        tools=tools,
        model="test-model",
        max_iterations=4,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        action_handoff=(lambda context: None) if goal_managed else None,
    ))
    checkpoints = [
        message
        for batch in seen_messages
        for message in batch
        if "[Open-task progress checkpoint]" in str(message.get("content", ""))
    ]
    assert len(checkpoints) == (0 if goal_managed else 1)
    assert not any(
        "[Open-task progress checkpoint]" in str(message.get("content", ""))
        for message in result.messages
    )
    if not goal_managed:
        assert "Stop producing synonyms" in checkpoints[0]["content"]
    observations = [event for event in result.tool_events if event.get("name") == "progress_monitor"]
    assert observations and "semantic stagnation=3" in observations[0]["detail"]
    assert observations[0]["status"] == ("observation" if goal_managed else "recovery")
    assert tools.execute.await_count == 4
    assert any("没听说过" in str(message.get("content", "")) for message in seen_messages[-1])
