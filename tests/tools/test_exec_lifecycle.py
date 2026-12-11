import asyncio
import shlex
import shutil
import subprocess
import sys

import pytest

from sn_agent.tools.implementations.shell import ExecTool, WriteStdinTool
from sn_agent.tools.registry import ToolRegistry


def _python(source):
    if sys.platform == "win32":
        return subprocess.list2cmdline([sys.executable, "-u", "-c", source])
    return f"{shlex.quote(sys.executable)} -u -c {shlex.quote(source)}"


@pytest.mark.parametrize(
    ("submitted", "expected"),
    [(60000, 30000), ("60000", 30000), (-1, 0), (None, 10000)],
)
def test_exec_normalizes_yield_hint_before_validation(submitted, expected):
    registry = ToolRegistry()
    registry.register(ExecTool())

    _tool, params, error = registry.prepare_call(
        "exec",
        {"command": "true", "yield_time_ms": submitted},
    )

    assert error is None
    assert params["yield_time_ms"] == expected


@pytest.mark.parametrize("legacy_null", [False, True])
async def test_default_and_legacy_null_share_managed_execution(tmp_path, monkeypatch, legacy_null):
    tool = ExecTool(working_dir=str(tmp_path))
    waits = []
    original_wait = tool.kernel._wait

    async def fast_wait(record, seconds):
        waits.append(seconds)
        await original_wait(record, min(seconds, 0.1))

    monkeypatch.setattr(tool.kernel, "_wait", fast_wait)
    registry = ToolRegistry()
    registry.register(tool)
    args = {"command": _python("import time; print('ready'); time.sleep(30)")}
    if legacy_null:
        args["yield_time_ms"] = None
    try:
        result = await registry.execute("exec", args)
        assert waits == [10.0]
        assert result["status"] == "running"
        record = tool.kernel._processes[result["process_id"]]
        assert record.watchdog is None
        assert record.deadline is None
        assert record.idle_timeout is None
        assert "ready" in result["output"]
    finally:
        await registry.aclose()


async def test_noninteractive_stdin_gets_eof_and_exit_code_is_structured(tmp_path):
    tool = ExecTool(working_dir=str(tmp_path))
    try:
        result = await tool.execute(command=_python("import sys; print(repr(sys.stdin.read())); sys.exit(7)"))
        assert result["status"] == "exited"
        assert result["exit_code"] == 7
        assert "''" in result["output"]
    finally:
        await tool.aclose()


async def test_pipe_interaction_can_send_eof(tmp_path):
    tool = ExecTool(working_dir=str(tmp_path))
    try:
        result = await tool.execute(
            command=_python("import sys; print('ready'); print(sys.stdin.read())"),
            stdin_open=True, yield_time_ms=100,
        )
        assert result["status"] == "running"
        ended = await WriteStdinTool(tool.kernel).execute(
            process_id=result["process_id"], chars="hello\n", close_stdin=True,
        )
        assert ended["exit_code"] == 0
        assert "hello" in ended["output"]
    finally:
        await tool.aclose()


async def test_cancelled_initial_call_cleans_owned_process(tmp_path):
    tool = ExecTool(working_dir=str(tmp_path))
    task = asyncio.create_task(tool.execute(command=_python("import time; time.sleep(30)")))
    try:
        for _ in range(100):
            if tool.kernel._processes:
                break
            await asyncio.sleep(0.01)
        assert tool.kernel._processes
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert all(not record.alive for record in tool.kernel._processes.values())
        assert all(reader.done() for record in tool.kernel._processes.values() for reader in record.readers)
    finally:
        await tool.aclose()


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("script"), reason="POSIX PTY test")
async def test_real_pty_preserves_terminal_and_line_interaction(tmp_path):
    tool = ExecTool(working_dir=str(tmp_path))
    try:
        result = await tool.execute(
            command=_python("import sys; print('TTY='+str(sys.stdin.isatty())); print('GOT='+input())"),
            tty=True, yield_time_ms=300,
        )
        assert result["status"] == "running"
        assert "TTY=True" in result["output"]
        ended = await WriteStdinTool(tool.kernel).execute(
            process_id=result["process_id"], chars="你好\n", wait_ms=1000,
        )
        assert "GOT=你好" in ended["output"]
        assert ended["exit_code"] == 0
    finally:
        await tool.aclose()


async def test_closed_stdin_fails_clearly_but_polling_still_works(tmp_path):
    tool = ExecTool(working_dir=str(tmp_path))
    try:
        started = await tool.execute(command=_python("import time; time.sleep(5)"), yield_time_ms=50)
        writer = WriteStdinTool(tool.kernel)
        failed = await writer.execute(process_id=started["process_id"], chars="input\n")
        assert failed["status"] == "error"
        assert "stdin_open=true" in failed["message"]
        polled = await writer.execute(process_id=started["process_id"], wait_ms=1)
        assert polled["status"] == "running"
    finally:
        await tool.aclose()


async def test_exec_names_a_workspace_file_past_the_size_limit_once(tmp_path, monkeypatch):
    # learn5: an agent-written client rewrote its whole log on every receive, 4.4 GB unnoticed.
    tool = ExecTool(working_dir=str(tmp_path), watch_dir=str(tmp_path))
    monkeypatch.setattr(ExecTool, "_LARGE_FILE_BYTES", 10)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "live.log").write_text("x" * 20)
    first = await tool.execute("true")
    assert "scripts/live.log" in first["notice"]
    assert "notice" not in await tool.execute("true")
