"""Malformed calls must fail locally before any tool side effects."""

import asyncio

import pytest

from sn_agent.tools.base import Schema, Tool
from sn_agent.tools.registry import ToolRegistry


class _Tool(Tool):
    name = "probe"
    description = "test probe"
    parameters = {"type": "object", "properties": {}}
    calls = 0

    async def execute(self, **kwargs):
        self.calls += 1
        return "ok"


@pytest.mark.parametrize("method", ["cast_params", "validate_params"])
async def test_parameter_extension_failure_is_returned_without_execution(method, monkeypatch):
    registry = ToolRegistry()
    tool = _Tool()
    registry.register(tool)

    def fail(*args):
        raise ValueError("invalid extension parameter")

    monkeypatch.setattr(tool, method, fail)
    result = await registry.execute("probe", {})
    assert result.startswith("Error:")
    assert "invalid extension parameter" in result
    assert tool.calls == 0


async def test_tool_cancellation_is_not_converted_to_retryable_error(monkeypatch):
    registry = ToolRegistry()
    tool = _Tool()
    registry.register(tool)

    async def cancel(**kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(tool, "execute", cancel)
    with pytest.raises(asyncio.CancelledError):
        await registry.execute("probe", {})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_cannot_bypass_numeric_limits(value):
    assert Schema.validate_json_schema_value(value, {"type": "number", "minimum": 0, "maximum": 1})


def test_additional_properties_are_validated_recursively():
    schema = {
        "type": "object", "additionalProperties": False,
        "properties": {"env": {"type": "object", "additionalProperties": {"type": "string"}}},
    }
    assert Schema.validate_json_schema_value({"env": {"KEY": "value"}}, schema) == []
    assert Schema.validate_json_schema_value({"env": {"KEY": 1}}, schema) == ["env.KEY should be string"]
    assert Schema.validate_json_schema_value({"typo": 1}, schema) == ["unexpected parameter typo"]
