import pytest

from sn_agent.tools.base import Tool
from sn_agent.tools.registry import ToolRegistry


class StatefulTool(Tool):
    closed = False

    @property
    def name(self):
        return "stateful"

    @property
    def description(self):
        return "test"

    @property
    def parameters(self):
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        return "ok"

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_registry_closes_stateful_tools_idempotently():
    registry = ToolRegistry()
    tool = StatefulTool()
    registry.register(tool)
    await registry.aclose()
    await registry.aclose()
    assert tool.closed
    assert registry.tool_names == []
