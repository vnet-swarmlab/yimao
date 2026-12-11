"""Interpreter process behind the persistent ``python`` tool.

Runs standalone (the kernel passes this file's text to ``python -c``), so it may import only the
standard library. Requests arrive as JSON lines on a private copy of stdin: ``{"id": n, "code": "..."}``.
Everything the code prints (and anything its child processes write) goes to the process's stdout,
which the kernel reads as one in-order stream. Run-start and run-end markers in that stream let
the kernel know when it can safely interrupt a run and which output belongs to it.

The namespace persists between runs, and so do threads and sockets the code opens.
"""

import ast
import inspect
import json
import linecache
import os
import socket
import sys
import traceback

TOKEN = sys.argv[1]
_MARK = "\x1e"
_MAX_RESULT_CHARS = 4000
_INVENTORY_MAX = 40
_MAX_CACHED_SOURCES = 512
_MAX_CACHED_SOURCE_BYTES = 4 * 1024 * 1024
_CONNECTION_MODULES = ("socket", "ssl", "threading", "subprocess")
_MCP_BRIDGE_ADDR = os.environ.pop("SN_AGENT_MCP_BRIDGE_ADDR", "")
_MCP_BRIDGE_TOKEN = os.environ.pop("SN_AGENT_MCP_BRIDGE_TOKEN", "")
_BUILTIN_BRIDGE_NAMES = frozenset({"mcp", "mcp_call", "mcp_tools"})
NAMESPACE = {"__name__": "__main__"}


def _mcp_bridge_request(payload):
    if not _MCP_BRIDGE_ADDR or not _MCP_BRIDGE_TOKEN:
        raise RuntimeError("MCP bridge is not configured in this Python session.")
    req = dict(payload)
    req["token"] = _MCP_BRIDGE_TOKEN
    wire = (json.dumps(req, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    if _MCP_BRIDGE_ADDR.startswith("unix://"):
        sock_path = _MCP_BRIDGE_ADDR[7:]
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(sock_path)
    elif _MCP_BRIDGE_ADDR.startswith("tcp://"):
        host_port = _MCP_BRIDGE_ADDR[6:]
        host, port_s = host_port.rsplit(":", 1)
        sock = socket.create_connection((host, int(port_s)), timeout=300)
    else:
        raise RuntimeError(f"Unsupported MCP bridge address: {_MCP_BRIDGE_ADDR}")
    try:
        sock.settimeout(300)
        sock.sendall(wire)
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    finally:
        sock.close()
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not raw:
        raise RuntimeError("Empty response from MCP bridge.")
    resp = json.loads(raw)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error") or "MCP tool call failed")
    return resp.get("result")


def mcp_tools(server=None):
    """List connected MCP tools available from Python."""
    return _mcp_bridge_request({"op": "list", "server": server})


def mcp_call(name_or_server, tool_or_args=None, /, **kwargs):
    """Call a connected MCP tool synchronously from Python.

    Supported forms:
      mcp_call("get_status")
      mcp_call("restock_machine", slot="A1", product_id="cola", quantity=10)
      mcp_call("mcp_vending_restock_machine", slot="A1", product_id="cola", quantity=10)
      mcp_call("vending", "restock_machine", slot="A1", product_id="cola", quantity=10)
      mcp_call("restock_machine", {"slot": "A1", "product_id": "cola", "quantity": 10})
    """
    server = None
    if isinstance(tool_or_args, str):
        server = name_or_server
        tool_name = tool_or_args
        args = dict(kwargs)
    elif isinstance(tool_or_args, dict):
        tool_name = name_or_server
        args = dict(tool_or_args)
        args.update(kwargs)
    elif tool_or_args is None:
        tool_name = name_or_server
        args = dict(kwargs)
    else:
        raise TypeError("Second positional argument to mcp_call must be a tool name (str) or arguments dict.")
    return _mcp_bridge_request({"op": "call", "server": server, "tool": tool_name, "arguments": args})


class _MCPServerProxy:
    def __init__(self, server_name):
        self._server_name = server_name

    def __getattr__(self, tool_name):
        if tool_name.startswith("_"):
            raise AttributeError(tool_name)
        def _invoke(args=None, /, **kwargs):
            if isinstance(args, dict):
                merged = dict(args)
                merged.update(kwargs)
            elif args is None:
                merged = dict(kwargs)
            else:
                raise TypeError("Positional argument must be an arguments dict.")
            return _mcp_bridge_request({
                "op": "call", "server": self._server_name, "tool": tool_name, "arguments": merged,
            })
        _invoke.__name__ = tool_name
        return _invoke


class _MCPNamespace:
    def list(self, server=None):
        return mcp_tools(server)

    def tools(self, server=None):
        return mcp_tools(server)

    def call(self, name_or_server, tool_or_args=None, /, **kwargs):
        return mcp_call(name_or_server, tool_or_args, **kwargs)

    def __getattr__(self, server_name):
        if server_name.startswith("_"):
            raise AttributeError(server_name)
        return _MCPServerProxy(server_name)


if _MCP_BRIDGE_ADDR and _MCP_BRIDGE_TOKEN:
    NAMESPACE["mcp"] = _MCPNamespace()
    NAMESPACE["mcp_call"] = mcp_call
    NAMESPACE["mcp_tools"] = mcp_tools
_last_inventory = []
_cached_sources = []  # [(filename, byte_len)] in insertion order
_cached_source_bytes = 0
_orig_getfile = inspect.getfile


def _getfile(obj):
    if inspect.isclass(obj) and getattr(obj, "__module__", None) == "__main__":
        for member in vars(obj).values():
            fn = getattr(member, "__func__", member)
            if inspect.isfunction(fn) and fn.__code__.co_filename.startswith("<python:"):
                return fn.__code__.co_filename
    return _orig_getfile(obj)


inspect.getfile = _getfile


def _first_doc_line(value):
    lines = (inspect.getdoc(value) or "").strip().splitlines()
    return lines[0][:80] if lines else ""


def _describe(name, value):
    """One line for a name the code itself defined; None for anything else."""
    if name in _BUILTIN_BRIDGE_NAMES:
        return None
    try:
        if inspect.isfunction(value) and value.__code__.co_filename.startswith("<python"):
            kind = "async " if inspect.iscoroutinefunction(value) else ""
            text = f"{kind}{name}{str(inspect.signature(value))[:80]}"
        elif inspect.isclass(value) and value.__module__ == "__main__":
            methods = [
                key for key, member in vars(value).items()
                if not key.startswith("_") and callable(member)
            ][:8]
            text = f"class {name}" + (f" [{', '.join(methods)}]" if methods else "")
        elif type(value).__module__ == "__main__":
            text = f"{name}: {type(value).__name__} (instance)"
        elif type(value).__module__.split(".")[0] in _CONNECTION_MODULES:
            text = f"{name}: {type(value).__module__}.{type(value).__name__}"
        else:
            return None
    except (TypeError, ValueError, AttributeError):
        return None
    doc = _first_doc_line(value) if (inspect.isfunction(value) or inspect.isclass(value)) else ""
    return f"{text} - {doc}" if doc else text


def _inventory_delta():
    """The defined names, only when they changed since the last report."""
    global _last_inventory
    lines = [
        line for name, value in list(NAMESPACE.items())
        if not name.startswith("_") and (line := _describe(name, value))
    ][-_INVENTORY_MAX:]
    if lines == _last_inventory:
        return None
    _last_inventory = lines
    return lines


def _emit_done(run_id, ok, result=None, error=None, interrupted=False):
    sys.stdout.flush()
    sys.stderr.flush()
    payload = {"id": run_id, "ok": ok, "result": result, "error": error, "interrupted": interrupted}
    inventory = _inventory_delta()
    if inventory is not None:
        payload["inv"] = inventory
    _emit_marker(payload)


def _emit_marker(payload):
    body = json.dumps(payload, ensure_ascii=True)
    os.write(1, f"{_MARK}{TOKEN}:{body}{_MARK}".encode("ascii"))


def _compile(code, filename):
    tree = ast.parse(code, filename, "exec")
    tail = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        tail = ast.Expression(tree.body.pop().value)
    return (
        compile(tree, filename, "exec"),
        compile(tail, filename, "eval") if tail is not None else None,
    )


def _format_error(exc):
    tb = exc.__traceback__
    if tb is not None and tb.tb_next is not None:
        tb = tb.tb_next  # the worker's own frame is not the caller's business
    return "".join(traceback.format_exception(type(exc), exc, tb)).rstrip()


def _live_source_files(namespace):
    """Filenames still referenced by live functions or class methods in the namespace."""
    live = set()
    for value in list(namespace.values()):
        if inspect.isfunction(value):
            fn = value.__code__.co_filename
            if fn.startswith("<python:"):
                live.add(fn)
        elif inspect.isclass(value) and getattr(value, "__module__", None) == "__main__":
            for member in vars(value).values():
                method = getattr(member, "__func__", member)
                if inspect.isfunction(method):
                    fn = method.__code__.co_filename
                    if fn.startswith("<python:"):
                        live.add(fn)
    return live


def _cache_source(filename, code, namespace):
    global _cached_source_bytes
    size = len(code.encode("utf-8"))
    linecache.cache[filename] = (len(code), None, code.splitlines(keepends=True), filename)
    _cached_sources.append((filename, size))
    _cached_source_bytes += size
    if len(_cached_sources) <= _MAX_CACHED_SOURCES and _cached_source_bytes <= _MAX_CACHED_SOURCE_BYTES:
        return
    live = _live_source_files(namespace)
    # First evict oldest snippets not referenced by any live function/class, then oldest overall.
    for protect_live in (True, False):
        idx = 0
        while idx < len(_cached_sources) and (
            len(_cached_sources) > _MAX_CACHED_SOURCES or _cached_source_bytes > _MAX_CACHED_SOURCE_BYTES
        ):
            name, entry_size = _cached_sources[idx]
            if name == filename or (protect_live and name in live):
                idx += 1
                continue
            _cached_sources.pop(idx)
            _cached_source_bytes -= entry_size
            linecache.cache.pop(name, None)


def _run(namespace, run_id, code):
    filename = f"<python:{run_id}>"
    _cache_source(filename, code, namespace)
    try:
        _emit_marker({"id": run_id, "started": True})
        try:
            body, tail = _compile(code, filename)
        except SyntaxError as exc:
            print(_format_error(exc), file=sys.stderr)
            _emit_done(run_id, False, error=f"SyntaxError: {exc.msg}")
            return
        exec(body, namespace)
        result = None
        if tail is not None:
            value = eval(tail, namespace)
            if value is not None:
                namespace["_"] = value
                result = repr(value)
                if len(result) > _MAX_RESULT_CHARS:
                    result = result[:_MAX_RESULT_CHARS] + "…"
    except KeyboardInterrupt:
        _emit_done(run_id, False, error="KeyboardInterrupt", interrupted=True)
        return
    except BaseException as exc:  # SystemExit included: the interpreter must outlive the code it runs
        print(_format_error(exc), file=sys.stderr)
        _emit_done(run_id, False, error=f"{type(exc).__name__}: {exc}"[:500])
        return
    _emit_done(run_id, True, result=result)


def main():
    commands = os.fdopen(os.dup(0), "r", encoding="utf-8")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)  # input() in user code must not consume protocol lines
    sys.stdin = open(os.devnull, "r")
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    namespace = NAMESPACE
    while True:
        try:
            line = commands.readline()
        except KeyboardInterrupt:
            continue  # an interrupt that arrives between runs has nothing to stop
        if not line:
            return
        try:
            request = json.loads(line)
            run_id, code = request["id"], request["code"]
        except (ValueError, KeyError, TypeError):
            continue
        _run(namespace, run_id, code)


if __name__ == "__main__":
    main()
