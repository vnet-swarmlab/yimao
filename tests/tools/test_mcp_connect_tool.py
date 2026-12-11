"""运行时动态连接 MCP 服务器：agent 连上后其工具即时可调用（内核自扩展）。"""

from __future__ import annotations

from typing import Any

from sn_agent.tools.base import Tool
from sn_agent.tools.implementations import mcp as mcp_mod
from sn_agent.tools.registry import ToolRegistry


class _FakeMcpTool(Tool):
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "fake mcp tool"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> str:
        return "ok"


class _FakeStack:
    async def aclose(self) -> None:
        pass


def _tool() -> tuple[Any, ToolRegistry, dict]:
    reg = ToolRegistry()
    stacks: dict = {}
    tool = mcp_mod.McpConnectTool(reg, stacks)
    reg.register(tool)
    return tool, reg, stacks


async def test_requires_name_and_transport():
    tool, _, _ = _tool()
    assert "需要 name" in await tool.execute(name="")
    assert "command" in await tool.execute(name="srv")  # 无 command/url


async def test_connect_registers_tools_and_tracks_stack(monkeypatch):
    tool, reg, stacks = _tool()

    async def fake_connect(servers, registry):
        assert list(servers) == ["srv"]
        registry.register(_FakeMcpTool("mcp_srv_echo"))
        return {"srv": _FakeStack()}

    monkeypatch.setattr(mcp_mod, "connect_mcp_servers", fake_connect)
    out = await tool.execute(name="srv", command="npx", args=["-y", "echo-mcp"])
    assert "已连接" in out and "mcp_srv_echo" in out
    assert "mcp_srv_echo" in reg.tool_names           # 即时可调用
    assert "srv" in stacks                            # 纳入 session 清理

    # 重复连接拒绝
    dup = await tool.execute(name="srv", command="npx")
    assert dup.startswith("Error") and "已连接" in dup


async def test_connect_failure_reports_and_no_leak(monkeypatch):
    tool, reg, stacks = _tool()

    async def boom(servers, registry):
        raise RuntimeError("server down")

    monkeypatch.setattr(mcp_mod, "connect_mcp_servers", boom)
    out = await tool.execute(name="srv", url="https://x/sse")
    assert out.startswith("Error") and "server down" in out
    assert stacks == {}  # 失败不留栈


async def test_connect_no_tools_reported(monkeypatch):
    tool, _, stacks = _tool()
    monkeypatch.setattr(mcp_mod, "connect_mcp_servers",
                        lambda servers, registry: _aempty())
    out = await tool.execute(name="srv", command="x")
    assert out.startswith("Error") and stacks == {}


async def _aempty() -> dict:
    return {}
