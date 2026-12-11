"""Local authenticated IPC bridge exposing registered MCP tools to the persistent Python worker.

Only tools registered under the ``mcp_`` namespace (MCPToolWrapper / MCP tools)
are reachable through this bridge; built-in host tools (shell, filesystem,
subagents, etc.) are never exposed.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import sys
import tempfile
from pathlib import Path
from typing import Any

_IS_WINDOWS = sys.platform == "win32"
_MAX_LINE_BYTES = 4 * 1024 * 1024


class PythonMCPBridge:
    """Async local bridge server forwarding MCP tool calls from PythonWorker to ToolRegistry."""

    def __init__(self, registry: Any, *, socket_dir: str | Path | None = None) -> None:
        self._registry = registry
        self._socket_dir = Path(socket_dir) if socket_dir is not None else None
        self._token = secrets.token_hex(16)
        self._server: asyncio.AbstractServer | None = None
        self._address: str = ""
        self._socket_path: Path | None = None

    @property
    def address(self) -> str:
        return self._address

    @property
    def token(self) -> str:
        return self._token

    @property
    def running(self) -> bool:
        return self._server is not None and self._server.is_serving()

    async def start(self) -> None:
        if self.running:
            return
        if not _IS_WINDOWS:
            sock_path = self._choose_socket_path()
            with _suppress_oserror():
                sock_path.unlink()
            self._server = await asyncio.start_unix_server(
                self._handle_client,
                path=str(sock_path),
                limit=_MAX_LINE_BYTES,
            )
            with _suppress_oserror():
                os.chmod(sock_path, 0o600)
            self._socket_path = sock_path
            self._address = f"unix://{sock_path}"
        else:
            self._server = await asyncio.start_server(
                self._handle_client,
                host="127.0.0.1",
                port=0,
                limit=_MAX_LINE_BYTES,
            )
            sock = self._server.sockets[0]
            host, port = sock.getsockname()[:2]
            self._address = f"tcp://{host}:{port}"

    async def aclose(self) -> None:
        server = self._server
        self._server = None
        if server is not None:
            server.close()
            try:
                await server.wait_closed()
            except Exception:
                pass
        if self._socket_path is not None:
            with _suppress_oserror():
                self._socket_path.unlink()
            self._socket_path = None
        self._address = ""

    def _choose_socket_path(self) -> Path:
        """Pick a Unix socket path <= 100 bytes inside socket_dir (Seatbelt-friendly) or /tmp."""
        filename = f"sn-mcp-{os.getpid()}-{self._token[:8]}.sock"
        candidates = []
        if self._socket_dir is not None:
            candidates.append(self._socket_dir / filename)
        candidates.append(Path(tempfile.gettempdir()) / filename)
        candidates.append(Path("/tmp") / filename)
        for path in candidates:
            if len(str(path).encode("utf-8")) <= 100:
                path.parent.mkdir(parents=True, exist_ok=True)
                return path
        fallback = Path("/tmp") / filename
        fallback.parent.mkdir(parents=True, exist_ok=True)
        return fallback

    def _iter_mcp_tools(self) -> list[tuple[str, str, str, Any]]:
        """Return (registered_name, server_name, original_name, tool) for all registered MCP tools."""
        tools_map = getattr(self._registry, "_tools", None)
        if not isinstance(tools_map, dict):
            return []
        entries: list[tuple[str, str, str, Any]] = []
        for reg_name, tool in tools_map.items():
            if not isinstance(reg_name, str) or not reg_name.startswith("mcp_"):
                continue
            orig_name = getattr(tool, "_original_name", None)
            server_name = getattr(tool, "_server_name", None)
            if not server_name:
                rest = reg_name[4:]
                if orig_name and rest.endswith("_" + orig_name):
                    server_name = rest[: -(len(orig_name) + 1)]
                else:
                    parts = rest.split("_", 1)
                    server_name = parts[0]
                    orig_name = orig_name or (parts[1] if len(parts) > 1 else rest)
            orig_name = orig_name or reg_name
            entries.append((reg_name, str(server_name), str(orig_name), tool))
        entries.sort(key=lambda item: item[0])
        return entries

    def _resolve_tool(self, name: str, server: str | None = None) -> tuple[str, Any]:
        entries = self._iter_mcp_tools()
        if not entries:
            raise KeyError("No MCP tools are currently connected.")
        # 1. Explicit server + tool name
        if server:
            target_full = f"mcp_{server}_{name}"
            for reg_name, srv, orig, tool in entries:
                if reg_name == target_full or (srv == server and (orig == name or reg_name == name)):
                    return reg_name, tool
            available = [orig for _, srv, orig, _ in entries if srv == server]
            raise KeyError(
                f"Unknown MCP tool '{name}' on server '{server}'. "
                f"Available on '{server}': {available[:20]}"
            )
        # 2. Exact registered name (e.g. mcp_vending_get_status)
        for reg_name, _, _, tool in entries:
            if reg_name == name:
                return reg_name, tool
        # 3. Unambiguous original tool name (e.g. get_status)
        matches = [(reg_name, tool) for reg_name, _, orig, tool in entries if orig == name]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = [m[0] for m in matches]
            raise KeyError(f"Ambiguous MCP tool '{name}'; specify server or full name from: {names}")
        sample = [reg_name for reg_name, _, _, _ in entries[:20]]
        raise KeyError(f"Unknown MCP tool '{name}'. Available MCP tools: {sample}")

    async def _dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        if not secrets.compare_digest(str(req.get("token", "")), self._token):
            return {"ok": False, "error": "unauthorized"}
        op = req.get("op")
        if op == "list":
            server_filter = req.get("server")
            items = []
            for reg_name, srv, orig, tool in self._iter_mcp_tools():
                if server_filter and srv != server_filter:
                    continue
                items.append({
                    "name": reg_name,
                    "server": srv,
                    "tool": orig,
                    "description": getattr(tool, "description", ""),
                    "parameters": getattr(tool, "parameters", {}),
                })
            return {"ok": True, "result": items}

        if op == "call":
            tool_name = str(req.get("tool") or "").strip()
            server = req.get("server")
            server_str = str(server).strip() if server else None
            arguments = req.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return {"ok": False, "error": "arguments must be a JSON object"}
            try:
                reg_name, tool = self._resolve_tool(tool_name, server=server_str)
            except KeyError as exc:
                return {"ok": False, "error": str(exc)}

            # Use ToolRegistry.prepare_call for schema casting/validation when available.
            params = arguments
            prepare = getattr(self._registry, "prepare_call", None)
            if callable(prepare):
                prepared_tool, cast_params, err = prepare(reg_name, arguments)
                if err:
                    return {"ok": False, "error": str(err)}
                if prepared_tool is not None:
                    tool = prepared_tool
                params = cast_params

            try:
                result = await tool.execute(**params)
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            runtime_facts = getattr(self._registry, "runtime_facts", None)
            if runtime_facts is not None:
                try:
                    runtime_facts.observe(result, source_tool=reg_name)
                except Exception:
                    pass
            return {"ok": True, "result": result}

        return {"ok": False, "error": f"unknown op: {op}"}

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw = await reader.readline()
            if not raw:
                return
            try:
                req = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                resp = {"ok": False, "error": f"invalid request JSON: {exc}"}
            else:
                if not isinstance(req, dict):
                    resp = {"ok": False, "error": "request must be a JSON object"}
                else:
                    resp = await self._dispatch(req)
            writer.write((json.dumps(resp, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
            await writer.drain()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


class _suppress_oserror:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc, tb) -> bool:
        return exc_type is not None and issubclass(exc_type, OSError)


def _format_mcp_params(params: Any) -> str:
    if not isinstance(params, dict):
        return ""
    props = params.get("properties")
    if not isinstance(props, dict) or not props:
        return ""
    required = set(params.get("required") or [])
    parts: list[str] = []
    # Required params first in declaration order, then optional
    for key in props:
        if key in required:
            parts.append(key)
    for key in props:
        if key not in required:
            parts.append(f"{key}=None")
    return ", ".join(parts)


def format_mcp_code_mode_prompt(registry: Any) -> str:
    """Build a compact system-prompt catalog of connected MCP tools for Code Mode."""
    bridge = PythonMCPBridge(registry)
    entries = bridge._iter_mcp_tools()
    if not entries:
        return ""

    by_server: dict[str, list[tuple[str, Any]]] = {}
    for _, server_name, orig_name, tool in entries:
        by_server.setdefault(server_name, []).append((orig_name, tool))

    lines: list[str] = [
        "## MCP Tools (Code Mode — Call via `python`)",
        "Connected MCP tools are NOT registered as separate top-level tool calls; call them inside the persistent `python` tool.",
        "Batch multi-step workflows, loops, inventory checks, pricing calculations, and helper functions inside a single `python` turn whenever possible.",
        "",
        "Calling syntax inside `python`:",
        "- `mcp.<server>.<tool>(**kwargs)` (returns the tool result string)",
        "- `mcp_call(tool_name, **kwargs)` or `mcp_call(server, tool_name, **kwargs)`",
        "- `mcp_tools()` returns the full JSON catalog including parameter schemas.",
    ]

    for server_name in sorted(by_server):
        server_entries = sorted(by_server[server_name], key=lambda item: item[0])
        lines.append("")
        lines.append(f"### MCP server `{server_name}` ({len(server_entries)} tools)")
        for orig_name, tool in server_entries:
            sig = _format_mcp_params(getattr(tool, "parameters", None))
            desc = " ".join(str(getattr(tool, "description", "") or "").split())
            if len(desc) > 120:
                desc = desc[:117] + "..."
            entry = f"- `mcp.{server_name}.{orig_name}({sig})`"
            if desc:
                entry += f" — {desc}"
            lines.append(entry)

    return "\n".join(lines)
