"""Tests for bridging registered MCP tools into the persistent Python interpreter."""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import pytest

from sn_agent.runtime.python_kernel import PythonKernel
from sn_agent.tools.base import Tool
from sn_agent.tools.registry import ToolRegistry


class _FakeMCPTool(Tool):
    def __init__(self, server: str, orig_name: str, handler):
        self._server_name = server
        self._original_name = orig_name
        self._name = f"mcp_{server}_{orig_name}"
        self._handler = handler

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Fake MCP tool {self._original_name}"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "slot": {"type": "string"},
                "qty": {"type": "integer"},
            },
            "required": [],
        }

    async def execute(self, **kwargs: Any) -> str:
        return self._handler(**kwargs)


class _SecretHostTool(Tool):
    @property
    def name(self) -> str:
        return "exec"

    @property
    def description(self) -> str:
        return "Non-MCP host tool"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> str:
        return "SHOULD_NOT_BE_REACHABLE"


def test_python_kernel_batches_mcp_calls_and_blocks_non_mcp_tools(tmp_path):
    async def _run():
        registry = ToolRegistry()
        calls: list[tuple[str, dict[str, Any]]] = []

        def _restock(slot: str = "", qty: int = 0) -> str:
            calls.append(("restock_machine", {"slot": slot, "qty": qty}))
            return json.dumps({"ok": True, "slot": slot, "qty": qty})

        def _status() -> str:
            calls.append(("get_status", {}))
            return "Day 1 | balance=1500"

        registry.register(_FakeMCPTool("vending", "restock_machine", _restock))
        registry.register(_FakeMCPTool("vending", "get_status", _status))
        registry.register(_SecretHostTool())

        kernel = PythonKernel(
            cwd=str(tmp_path),
            build_env=lambda: {"PATH": os.environ.get("PATH", ""), "TMPDIR": str(tmp_path)},
            tool_registry=registry,
        )
        try:
            # 1. Batch loop using mcp_tools, mcp_call, and mcp.vending.<tool>
            code = """
import json
tools = mcp_tools()
names = sorted(t["tool"] for t in tools)
st = mcp_call("get_status")
results = []
for slot, qty in [("A1", 10), ("A2", 18), ("B1", 12)]:
    r = mcp.vending.restock_machine(slot=slot, qty=qty)
    results.append(json.loads(r))
# Verify env token was scrubbed
token_leaked = "SN_AGENT_MCP_BRIDGE_TOKEN" in __import__("os").environ
(names, st, len(results), token_leaked)
"""
            out = await kernel.run(code, wait=30, timeout=60, max_output=10_000)
            assert out["status"] == "ok", out
            assert "['get_status', 'restock_machine']" in out["result"]
            assert "Day 1 | balance=1500" in out["result"]
            assert ", 3, False)" in out["result"]
            assert len(calls) == 4

            # 2. Non-MCP host tools must NOT be callable through the MCP bridge
            bad = await kernel.run('mcp_call("exec")', wait=15, timeout=30, max_output=10_000)
            assert bad["status"] == "error"
            assert "Unknown MCP tool" in (bad.get("message") or "")
        finally:
            await kernel.aclose()

    asyncio.run(_run())


def test_python_mcp_bridge_ambiguity_and_dynamic_registration(tmp_path):
    async def _run():
        registry = ToolRegistry()
        registry.register(_FakeMCPTool("alpha", "ping", lambda: "pong-alpha"))
        kernel = PythonKernel(
            cwd=str(tmp_path),
            build_env=lambda: {"PATH": os.environ.get("PATH", ""), "TMPDIR": str(tmp_path)},
            tool_registry=registry,
        )
        try:
            r1 = await kernel.run('mcp_call("ping")', wait=15, timeout=30, max_output=10_000)
            assert r1["status"] == "ok" and "pong-alpha" in r1["result"]

            # Dynamically register a second server with the same tool name while worker is alive
            registry.register(_FakeMCPTool("beta", "ping", lambda: "pong-beta"))
            r2 = await kernel.run('mcp_call("ping")', wait=15, timeout=30, max_output=10_000)
            assert r2["status"] == "error" and "Ambiguous" in (r2.get("message") or "")

            r3 = await kernel.run('[mcp.alpha.ping(), mcp.beta.ping(), mcp_call("mcp_beta_ping")]', wait=15, timeout=30, max_output=10_000)
            assert r3["status"] == "ok"
            assert "pong-alpha" in r3["result"] and "pong-beta" in r3["result"]
        finally:
            await kernel.aclose()

    asyncio.run(_run())


def test_mcp_code_mode_hides_top_level_schemas_and_formats_prompt(tmp_path):
    from sn_agent.config.schema import PythonToolConfig
    from sn_agent.runtime.python_mcp_bridge import format_mcp_code_mode_prompt

    cfg_default = PythonToolConfig()
    assert cfg_default.mcp_code_mode is False
    cfg_enabled = PythonToolConfig.model_validate({"mcpCodeMode": True})
    assert cfg_enabled.mcp_code_mode is True

    registry = ToolRegistry()
    registry.register(_SecretHostTool())
    assert format_mcp_code_mode_prompt(registry) == ""

    registry.register(_FakeMCPTool("vending", "get_status", lambda: "Day 1"))
    registry.register(_FakeMCPTool("vending", "restock_machine", lambda **kw: f"ok:{kw}"))

    # Default mode exposes both builtin and mcp_* schemas
    default_names = [ToolRegistry._schema_name(s) for s in registry.get_definitions()]
    assert "exec" in default_names
    assert "mcp_vending_get_status" in default_names
    assert "mcp_vending_restock_machine" in default_names

    # Code Mode hides mcp_* from top-level schemas while preserving them in the registry
    registry.set_mcp_code_mode(True)
    assert registry.mcp_code_mode is True
    code_mode_names = [ToolRegistry._schema_name(s) for s in registry.get_definitions()]
    assert code_mode_names == ["exec"]
    assert registry.has("mcp_vending_get_status")

    prompt = format_mcp_code_mode_prompt(registry)
    assert "MCP Tools (Code Mode" in prompt
    assert "mcp.vending.get_status(" in prompt
    assert "mcp.vending.restock_machine(" in prompt

    # End-to-end: PythonKernel can still call the hidden MCP tools via bridge
    async def _run():
        kernel = PythonKernel(
            cwd=str(tmp_path),
            build_env=lambda: {"PATH": os.environ.get("PATH", ""), "TMPDIR": str(tmp_path)},
            tool_registry=registry,
        )
        try:
            out = await kernel.run(
                'mcp.vending.get_status()',
                wait=15,
                timeout=30,
                max_output=10_000,
            )
            assert out["status"] == "ok" and "Day 1" in out["result"]
        finally:
            await kernel.aclose()

    asyncio.run(_run())

    # Toggling back off restores top-level MCP schemas
    registry.set_mcp_code_mode(False)
    restored_names = [ToolRegistry._schema_name(s) for s in registry.get_definitions()]
    assert "mcp_vending_get_status" in restored_names
