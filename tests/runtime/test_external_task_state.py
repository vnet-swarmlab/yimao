"""Contracts for generic long-running tool lifecycle tracking."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.runtime.external_task_state import ExternalTaskTracker
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.runner import AgentRunner, AgentRunSpec


def test_tracker_observes_json_and_releases_completed_task() -> None:
    tracker = ExternalTaskTracker()
    tracker.observe(json.dumps({
        "task_lifecycle": {
            "id": "campaign-1",
            "status": "running",
            "summary": "4/50 units complete",
            "resume_hint": "Call the progress tool.",
        }
    }))

    guard = tracker.completion_guard_message()
    assert guard is not None
    assert "campaign-1" in guard
    assert "4/50 units complete" in guard

    tracker.observe({
        "task_lifecycle": {"id": "campaign-1", "status": "completed"}
    })
    assert tracker.completion_guard_message() is None


def test_tracker_ignores_tools_without_lifecycle_contract() -> None:
    tracker = ExternalTaskTracker()
    tracker.observe({"ok": True, "result": "ordinary tool output"})
    tracker.observe("not json")
    assert tracker.completion_guard_message() is None


def test_tracker_persists_and_restores_unfinished_task(tmp_path) -> None:
    path = tmp_path / "external_tasks.json"
    tracker = ExternalTaskTracker(path)
    tracker.observe({
        "task_lifecycle": {
            "id": "campaign-1", "status": "running", "summary": "5/50"
        }
    })

    restored = ExternalTaskTracker(path)
    assert restored.snapshot()[0]["summary"] == "5/50"
    assert restored.completion_guard_message() is not None


@pytest.mark.asyncio
async def test_runner_defers_final_until_external_task_reports_completed() -> None:
    tracker = ExternalTaskTracker()
    tracker.observe({
        "task_lifecycle": {"id": "campaign-1", "status": "running"}
    })
    provider = MagicMock()
    responses = iter([
        LLMResponse(content="I am done early.", tool_calls=[], usage={}),
        LLMResponse(
            content="continuing",
            tool_calls=[ToolCallRequest(id="c1", name="progress", arguments={})],
            usage={},
        ),
        LLMResponse(content="Actually complete.", tool_calls=[], usage={}),
    ])

    async def chat_with_retry(**kwargs):
        return next(responses)

    async def execute(name, params):
        tracker.observe({
            "task_lifecycle": {"id": "campaign-1", "status": "completed"}
        })
        return json.dumps({
            "ok": True,
            "task_lifecycle": {"id": "campaign-1", "status": "completed"},
        })

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=execute)

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "finish campaign"}],
        tools=tools,
        model="test-model",
        max_iterations=5,
        max_tool_result_chars=10_000,
        completion_guard=tracker.completion_guard_message,
    ))

    assert result.final_content == "Actually complete."
    assert tools.execute.await_count == 1
