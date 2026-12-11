from __future__ import annotations

import json
from typing import Any

import pytest

from sn_agent.tools.base import Tool
from sn_agent.tools.implementations.capability_search import CapabilitySearchTool
from sn_agent.tools.registry import ToolRegistry


class _Capability(Tool):
    def __init__(self, name: str, description: str) -> None:
        self._name = name
        self._description = description

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> Any:
        return kwargs


@pytest.mark.asyncio
async def test_capability_search_activates_matches_and_resets_on_new_epoch(tmp_path):
    registry = ToolRegistry()
    registry.register(_Capability("write_file", "edit files in the workspace"))
    registry.register(_Capability("web_search", "search public websites"))
    epoch = [1]
    state_path = tmp_path / "capability_runtime_state.json"
    search = CapabilitySearchTool(
        registry,
        state_path,
        task_epoch_fn=lambda: epoch[0],
    )
    registry.register(search)

    first = json.loads(await search.execute("edit files"))
    assert [item["name"] for item in first["activated_for_next_iteration"]] == ["write_file"]
    assert json.loads(state_path.read_text(encoding="utf-8"))["activated"] == ["write_file"]

    epoch[0] = 2
    second = json.loads(await search.execute("search public websites"))
    assert [item["name"] for item in second["activated_for_next_iteration"]] == ["web_search"]
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["activated"] == ["web_search"] and state["task_epoch"] == 2
    assert state["version"] == 2 and set(state["tools"]) == {"web_search"}
