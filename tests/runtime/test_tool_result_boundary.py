from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.runtime.completion_contract import CompletionContract
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
from sn_agent.tools.base import Tool
from sn_agent.tools.registry import ToolRegistry


class DocumentTool(Tool):
    name = "custom_document"
    description = "Read a historical document"
    parameters = {"type": "object", "properties": {}}
    read_only = True

    def __init__(self, *, fail=False):
        self.fail = fail

    async def execute(self):
        if self.fail:
            raise OSError("document unavailable")
        return {"status": "failed", "terminal_outcome": "failed", "state": {"metric": 99}}


def test_explicit_trusted_observer_can_report_state_from_read_only_tools():
    class StatusTool(DocumentTool):
        trusted_observer = True

    assert DocumentTool().result_kind == "content"
    assert StatusTool().result_kind == "action"


@pytest.mark.parametrize("fail", [False, True])
async def test_runtime_distinguishes_read_content_from_failed_read(fail):
    registry = ToolRegistry()
    registry.register(DocumentTool(fail=fail))
    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="Read the document", tool_calls=[ToolCallRequest(id="c1", name="custom_document", arguments={})]),
        LLMResponse(content="Review complete."),
    ])
    contract = CompletionContract()
    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "Review the historical document"}],
        tools=registry, model="test", max_iterations=2, completion_contract=contract,
        max_tool_result_chars=10000,
    ))
    assert result.tool_events[0]["status"] == ("error" if fail else "ok")
    assert not contract.succeeded
    assert result.task_outcome != "succeeded"
