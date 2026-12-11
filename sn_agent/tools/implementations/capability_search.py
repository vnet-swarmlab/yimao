"""Run-local discovery for Tool Schemas hidden by context governance."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sn_agent.tools.base import Tool, tool_parameters
from sn_agent.tools.registry import ToolRegistry


def _terms(text: str) -> set[str]:
    value = str(text or "").lower()
    terms = set(re.findall(r"[a-z0-9_]{2,}", value))
    for run in re.findall(r"[\u4e00-\u9fff]+", value):
        terms.update(run[index : index + 2] for index in range(max(0, len(run) - 1)))
    return terms


@tool_parameters(
    {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Describe the capability needed for the next action.",
                "minLength": 1,
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "description": "Maximum matching capabilities to activate (default 5).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }
)
class CapabilitySearchTool(Tool):
    """Discover and activate hidden registered tools for later model requests."""

    def __init__(
        self,
        registry: ToolRegistry,
        state_path: str | Path,
        *,
        task_epoch_fn: Callable[[], int] | None = None,
        decision_step_fn: Callable[[], int] | None = None,
        activation_ttl_steps: int = 32,
        persist_activation: bool = True,
    ) -> None:
        self._decision_step_fn = decision_step_fn or (lambda: 0)
        self._activation_ttl_steps = activation_ttl_steps
        self._persist_activation = persist_activation
        self._registry = registry
        self._state_path = Path(state_path)
        self._task_epoch_fn = task_epoch_fn or (lambda: 1)

    @property
    def name(self) -> str:
        return "capability_search"

    @property
    def description(self) -> str:
        return (
            "Search registered but currently hidden tools and activate the best matches "
            "for the next model decision. Use when the needed tool is not visible."
        )

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, query: str, limit: int = 5, **_: Any) -> str:
        wanted = _terms(query)
        matches: list[tuple[float, str, str]] = []
        for schema in self._registry.get_definitions():
            name = self._registry._schema_name(schema)
            if not name or name == self.name:
                continue
            function = schema.get("function")
            description = (
                str(function.get("description") or "") if isinstance(function, dict) else ""
            )
            haystack = _terms(f"{name} {description}")
            overlap = wanted & haystack
            if overlap:
                matches.append((len(overlap) / max(1, len(wanted)), name, description))
        selected = sorted(matches, key=lambda item: (-item[0], item[1]))[
            : max(1, min(int(limit), 10))
        ]
        epoch = max(1, int(self._task_epoch_fn()))
        from sn_agent.runtime.tool_visibility import visibility_state
        visibility_state(self._state_path, epoch=epoch, step=self._decision_step_fn(),
                         ttl=self._activation_ttl_steps,
                         activate=[name for _, name, _ in selected], source="search",
                         persist=self._persist_activation)
        return json.dumps(
            {
                "query": query,
                "activated_for_next_iteration": [
                    {"name": name, "description": description, "score": score}
                    for score, name, description in selected
                ],
                "task_epoch": epoch,
            },
            ensure_ascii=False,
        )
