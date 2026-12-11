"""Goal-side memory reference blocks and mem_query receipt stripping."""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.goal.initial_planning import plan_initial_subgoals
from sn_agent.runtime.goal.model_transport import MeteredGoalProvider
from sn_agent.runtime.goal.startup_memory_context import (
    GOAL_STARTUP_MEMORY_DATA_MARKER,
    GOAL_STARTUP_MEMORY_POLICY_MARKER,
    with_goal_startup_memory,
)


def reference_blocks(messages):
    return [message for message in messages
            if message.get("role") == "user"
            and message.get("content", "").startswith(GOAL_STARTUP_MEMORY_DATA_MARKER)]


def assert_reference(messages, reference):
    block, = reference_blocks(messages)
    assert json.dumps(reference, ensure_ascii=False) in block["content"]
    policy, = [message for message in messages
               if message.get("role") == "system"
               and message.get("content", "").startswith(GOAL_STARTUP_MEMORY_POLICY_MARKER)]
    assert "记忆回执不能证明当前目标已经完成。" in policy["content"]
    assert "与当前用户要求或最新实际回执冲突时，以当前要求和实际回执为准。" in policy["content"]


def test_reference_construction_is_idempotent_and_does_not_change_live_evidence():
    messages = [{"role": "system", "content": "Goal 规则"},
                {"role": "user", "content": '{"verified_evidence":["step:1"]}'}]
    record = {"status": "succeeded", "content": "历史记录说任务已完成"}
    first = with_goal_startup_memory(messages, record)
    second = with_goal_startup_memory(first, record)
    assert first == second
    assert messages[1] in second
    assert json.loads(messages[1]["content"])["verified_evidence"] == ["step:1"]
    assert_reference(second, record)
    newer = {"status": "failed", "content": "本次查询失败"}
    replaced = with_goal_startup_memory(second, newer)
    assert_reference(replaced, newer)
    assert "历史记录说任务已完成" not in str(replaced)
    assert with_goal_startup_memory(second, None) == messages


@pytest.mark.asyncio
async def test_goal_transport_strips_query_receipt_bodies_without_adding_a_reference():
    requests = []

    async def chat(messages, **kwargs):
        requests.append(deepcopy(messages))
        return SimpleNamespace(usage={})

    driver = SimpleNamespace(session=None, _check_budget=Mock(), _consume_usage=Mock())
    provider = MeteredGoalProvider(SimpleNamespace(chat_stream_with_retry=chat), driver)
    messages = [
        {"role": "system", "content": "Goal 规则"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "function": {"name": "mem_query", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "mem_query", "content": "旧回执ABC"},
    ]
    await provider.chat_stream_with_retry(messages)
    assert "旧回执ABC" not in str(requests[0])
    assert not reference_blocks(requests[0])
    driver._check_budget.assert_called_once()


@pytest.mark.asyncio
async def test_initial_planning_keeps_world_memory_through_goal_transport():
    requests = []

    async def chat(messages, **kwargs):
        requests.append(deepcopy(messages))
        return SimpleNamespace(content=json.dumps({
            "planning_summary": "按记忆先去打铁铺", "subgoals": ["去打铁铺"],
        }, ensure_ascii=False), usage={}, finish_reason="stop")

    driver = SimpleNamespace(session=None, _check_budget=Mock(), _consume_usage=Mock())
    session = SimpleNamespace(
        _provider=MeteredGoalProvider(SimpleNamespace(chat_stream_with_retry=chat), driver),
        config=Config(), run_dir=None,
    )
    reference = {"source": "world_memory", "status": "succeeded", "query": "领活",
                 "content": "扬州东大街打铁铺可刷经验"}
    await plan_initial_subgoals(session, "领活", memory_reference=reference)
    assert_reference(requests[0], reference)
