"""One persistent Python interpreter per session, behind the ``python`` tool.

The interpreter lives as long as the session: variables, functions, threads and open connections
survive across tool calls and goal switches, so a client written once can be driven by later,
longer-running code. A call returns when its code finishes or after ``wait`` seconds, whichever
comes first; code that is still running keeps running and is polled, interrupted or reset by
later calls. Nothing survives a program restart.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import json
import os
import secrets
import shlex
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from sn_agent.runtime.execution_kernel import ExecutionKernel, strip_ansi
from sn_agent.runtime.rust_host import host_binary
from sn_agent.tools.implementations.sandbox import wrap_command

_MARK = "\x1e"
_WORKER_SOURCE = (Path(__file__).with_name("python_worker.py")).read_text(encoding="utf-8")
_IS_WINDOWS = sys.platform == "win32"
_INTERRUPT_GRACE_SECONDS = 5.0
_NO_OUTPUT = "(no output)"


@dataclass(slots=True)
class _Run:
    run_id: int
    started: float = field(default_factory=time.monotonic)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    interrupt_ready: asyncio.Event = field(default_factory=asyncio.Event)
    ok: bool = False
    result: str | None = None
    error: str | None = None
    interrupted: bool = False
    exit_code: int | None = None
    note: str = ""
    finished: float | None = None
    out_start: int = 0  # absolute output offset where this run's own output begins
    reported: bool = False  # the caller has been shown how this run ended
    watchdog: asyncio.Task[None] | None = None


class PythonKernel:
    """Own the interpreter process, its output stream and the run in flight."""

    def __init__(
        self, *, cwd: str, build_env: Callable[[], dict[str, str]], sandbox: str = "",
        max_buffer_chars: int = 1_000_000, tool_registry: Any = None,
    ) -> None:
        self.cwd = cwd
        self.build_env = build_env
        self.sandbox = sandbox
        self.max_buffer_chars = max_buffer_chars
        self._tool_registry = tool_registry
        self._mcp_bridge: Any = None
        self._proc: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._watcher: asyncio.Task[None] | None = None
        self._inventory: list[str] = []  # names the interpreter's code has defined, as last reported
        self._carry: list[dict[str, Any]] = []  # finished runs the caller has not been told about yet
        self._token = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending = ""
        self._output = ""
        self._base = 0
        self._delivered = 0
        self._seq = 0
        self._current: _Run | None = None
        self._start_lock = asyncio.Lock()
        self._lost_state = False
        self._restarted = False

    # ------------------------------------------------------------------ lifecycle

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    @property
    def running(self) -> bool:
        return self._current is not None and not self._current.done.is_set()

    async def _ensure_started(self) -> None:
        async with self._start_lock:
            if self.alive:
                return
            await self._stop_process()
            self._token = secrets.token_hex(8)
            self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            self._pending = ""
            self._current = None
            self._restarted, self._lost_state = self._lost_state, False
            self._inventory = []
            env = self.build_env()
            env.setdefault("PATH", os.environ.get("PATH", os.defpath))
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            if self._tool_registry is not None:
                if self._mcp_bridge is None:
                    from sn_agent.runtime.python_mcp_bridge import PythonMCPBridge

                    sock_dir = env.get("TMPDIR") or self.cwd
                    self._mcp_bridge = PythonMCPBridge(self._tool_registry, socket_dir=sock_dir)
                if not self._mcp_bridge.running:
                    await self._mcp_bridge.start()
                env["SN_AGENT_MCP_BRIDGE_ADDR"] = self._mcp_bridge.address
                env["SN_AGENT_MCP_BRIDGE_TOKEN"] = self._mcp_bridge.token
            argv = [sys.executable, "-u", "-c", _WORKER_SOURCE, self._token]
            cwd = self.cwd
            if self.sandbox and not _IS_WINDOWS:
                workspace = Path(cwd).resolve()
                inner = shlex.join(["python3", "-u", "-c", _WORKER_SOURCE, self._token])
                argv = ["/bin/sh", "-c", wrap_command(self.sandbox, inner, str(workspace), str(workspace))]
                cwd = str(workspace)
            # POSIX puts the Rust supervisor and interpreter in one session.
            # Windows retains the direct worker and its existing stop behavior.
            if not _IS_WINDOWS:
                native_host = await asyncio.to_thread(host_binary)
                argv = [str(native_host), "python-worker", str(os.getpid()), *argv]
            self._proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=cwd,
                env=env,
                start_new_session=not _IS_WINDOWS,
            )
            self._reader = asyncio.create_task(self._read(self._proc, self._token))
            self._watcher = asyncio.create_task(self._watch_exit(self._proc, self._reader))

    async def _stop_process(self) -> None:
        proc, reader, watcher = self._proc, self._reader, self._watcher
        self._proc = self._reader = self._watcher = None
        if proc is not None:
            # Also when the interpreter already exited: its children may still be running.
            self._kill_group(proc)
            if proc.returncode is None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), 5)
        for task in (watcher, reader):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    @staticmethod
    def _kill_group(proc: asyncio.subprocess.Process) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            if _IS_WINDOWS:
                ExecutionKernel.kill_windows_process_tree(proc.pid)
                if proc.returncode is None:
                    proc.kill()
                return
            if proc.returncode is None:
                os.killpg(proc.pid, signal.SIGKILL)
                return
            os.killpg(proc.pid, 0)  # leader gone: only act while its group still has members
            os.killpg(proc.pid, signal.SIGKILL)

    async def aclose(self) -> None:
        current = self._current
        if current is not None and current.watchdog is not None:
            current.watchdog.cancel()
        await self._stop_process()
        if self._mcp_bridge is not None:
            await self._mcp_bridge.aclose()
            self._mcp_bridge = None

    async def reset(self) -> dict[str, Any]:
        """Discard the interpreter: variables, threads and connections are gone."""
        current = self._current
        if current is not None and current.watchdog is not None:
            current.watchdog.cancel()
        await self._stop_process()
        self._current = None
        self._output, self._base, self._delivered, self._pending = "", 0, 0, ""
        self._lost_state = self._restarted = False
        self._inventory = []
        return self._attach_carry({
            "status": "ok", "output": "interpreter reset: variables, threads and connections are gone",
        })

    # ------------------------------------------------------------------ output stream

    async def _read(self, proc: asyncio.subprocess.Process, token: str) -> None:
        assert proc.stdout is not None
        while True:
            chunk = await proc.stdout.read(65536)
            if not chunk:
                break
            self._feed(self._decoder.decode(chunk), token)
        self._feed(self._decoder.decode(b"", final=True), token)

    async def _watch_exit(self, proc: asyncio.subprocess.Process, reader: asyncio.Task[None]) -> None:
        """Notice the interpreter's exit itself; a child holding the output pipe must not hide it."""
        # Process.wait() also waits for the output pipe to close, which a child can hold open
        # indefinitely; the return code itself is set as soon as the interpreter exits.
        while proc.returncode is None:
            await asyncio.sleep(0.05)
        code = proc.returncode
        if code < 0 and self._proc is proc:
            # A signal can kill the native supervisor before it cleans up the
            # worker. Its session process group still identifies both safely.
            self._kill_group(proc)
        await asyncio.wait({reader}, timeout=0.3)  # output already written is read first
        if self._proc is not proc:
            return  # stopped on purpose (reset, restart, close): not a loss to report
        self._lost_state = True  # also when no run was in flight
        self._inventory = []
        current = self._current
        if current is not None and not current.done.is_set():
            current.ok, current.exit_code = False, code
            current.error = f"interpreter exited with code {code}; its variables and connections are lost"
            self._complete(current)
            if current.watchdog is not None:
                current.watchdog.cancel()

    def _feed(self, text: str, token: str) -> None:
        """Split the stream into plain output and run-finished markers, keeping their order."""
        start = f"{_MARK}{token}:"
        self._pending += text
        while True:
            at = self._pending.find(start)
            if at < 0:
                # A marker may still be arriving: hold back a tail that could be its beginning.
                hold = 0
                for size in range(min(len(start) - 1, len(self._pending)), 0, -1):
                    if start.startswith(self._pending[-size:]):
                        hold = size
                        break
                self._append(self._pending[:len(self._pending) - hold])
                self._pending = self._pending[len(self._pending) - hold:]
                return
            end = self._pending.find(_MARK, at + len(start))
            if end < 0:
                self._append(self._pending[:at])
                self._pending = self._pending[at:]
                return
            self._append(self._pending[:at])
            body = self._pending[at + len(start):end]
            self._pending = self._pending[end + 1:]
            self._finish(body)

    def _append(self, text: str) -> None:
        if not text:
            return
        self._output += text
        overflow = len(self._output) - self.max_buffer_chars
        if overflow > 0:
            self._output = self._output[overflow:]
            self._base += overflow

    def _finish(self, body: str) -> None:
        current = self._current
        try:
            data = json.loads(body)
        except ValueError:
            return
        if current is None or data.get("id") != current.run_id or current.done.is_set():
            return
        if data.get("started") is True:
            current.interrupt_ready.set()
            return
        if isinstance(data.get("inv"), list):
            self._inventory = [str(line) for line in data["inv"]]
        current.ok = bool(data.get("ok"))
        current.result = data.get("result")
        current.error = data.get("error")
        current.interrupted = bool(data.get("interrupted"))
        self._complete(current)
        if current.watchdog is not None:
            current.watchdog.cancel()

    # ------------------------------------------------------------------ calls

    async def run(
        self, code: str, *, wait: float, timeout: float | None, max_output: int,
    ) -> dict[str, Any]:
        self._carry_unreported()  # before a restart clears the run it describes
        await self._ensure_started()
        if self.running:
            snapshot = self._snapshot(max_output=max_output)
            snapshot.update(
                status="error",
                message=(
                    f"run {self._current.run_id} is still executing; poll with empty code, "
                    "or pass interrupt=true to stop it"
                ),
            )
            return snapshot
        assert self._proc is not None and self._proc.stdin is not None
        self._seq += 1
        current = _Run(self._seq, out_start=self._base + len(self._output))
        self._current = current
        payload = json.dumps({"id": current.run_id, "code": code}, ensure_ascii=True) + "\n"
        try:
            self._proc.stdin.write(payload.encode("ascii"))
            await self._proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            current.error = "interpreter is not accepting input"
            self._complete(current)
            return self._snapshot(max_output=max_output)
        if timeout is not None:
            current.watchdog = asyncio.create_task(self._enforce_timeout(current, timeout))
        return await self._await_result(current, wait, max_output)

    async def poll(self, *, wait: float, max_output: int) -> dict[str, Any]:
        if self.alive and self.running:
            return await self._await_result(self._current, wait, max_output)  # type: ignore[arg-type]
        current = self._current
        if current is not None and current.done.is_set() and (not current.reported or self._undelivered()):
            return self._snapshot(max_output=max_output)
        if self.alive and wait > 0 and not self._undelivered():
            await asyncio.sleep(min(wait, 1.0))  # background threads may still be printing
        return self._snapshot(max_output=max_output, idle=True)

    async def interrupt(self, *, wait: float, max_output: int) -> dict[str, Any]:
        current = self._current
        if current is not None and current.done.is_set() and not current.reported:
            return self._snapshot(max_output=max_output)
        if current is None or current.done.is_set() or not self.alive:
            return self._snapshot(max_output=max_output, idle=True)
        await self._interrupt(current, min(wait, _INTERRUPT_GRACE_SECONDS) or _INTERRUPT_GRACE_SECONDS)
        return self._snapshot(max_output=max_output)

    async def stop_run(self) -> None:
        """The agent was stopped: end the run still executing, whether or not a call is waiting on it."""
        current = self._current
        if current is None or current.done.is_set() or not self.alive:
            return
        current.note = current.note or "stopped together with the agent"
        await self._interrupt(current, _INTERRUPT_GRACE_SECONDS)

    async def _interrupt(self, current: _Run, grace: float) -> None:
        proc = self._proc
        if proc is None:
            return
        if _IS_WINDOWS:
            await self._abandon(current, "interrupt is not supported on this platform")
            return
        deadline = time.monotonic() + grace
        try:
            # A newly spawned Python process may still be importing modules.
            # Wait until this cell's interrupt handler can catch the signal.
            await asyncio.wait_for(current.interrupt_ready.wait(), grace)
            if current.done.is_set():
                return
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(proc.pid, signal.SIGINT)
            await asyncio.wait_for(current.done.wait(), max(0, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            await self._abandon(current, f"did not stop within {grace:g}s of the interrupt")

    async def _abandon(self, current: _Run, why: str) -> None:
        """The code ignored the interrupt: the only way out is a new interpreter."""
        await self._stop_process()
        current.ok, current.interrupted = False, True
        current.error = f"{why}; interpreter restarted, its variables and connections are lost"
        self._lost_state = True
        self._complete(current)

    async def _enforce_timeout(self, current: _Run, timeout: float) -> None:
        try:
            await asyncio.wait_for(current.done.wait(), timeout)
            return
        except asyncio.TimeoutError:
            pass
        current.note = f"stopped after exceeding the {timeout:g}s run limit"
        await self._interrupt(current, _INTERRUPT_GRACE_SECONDS)

    async def _await_result(self, current: _Run, wait: float, max_output: int) -> dict[str, Any]:
        try:
            await asyncio.wait_for(current.done.wait(), wait)
        except asyncio.TimeoutError:
            pass
        return self._snapshot(max_output=max_output)

    # ------------------------------------------------------------------ results

    @staticmethod
    def _complete(current: _Run) -> None:
        if current.finished is None:
            current.finished = time.monotonic()
        current.interrupt_ready.set()
        current.done.set()

    def _carry_unreported(self) -> None:
        """Remember how a finished run ended before it is replaced; delivered with the next result."""
        current = self._current
        if current is None or not current.done.is_set() or current.reported:
            return
        current.reported = True
        self._carry.append({"run_id": current.run_id, **self._outcome(current)})

    def _attach_carry(self, result: dict[str, Any]) -> dict[str, Any]:
        if self._carry:
            result["previous_run"] = self._carry[-1]
            if len(self._carry) > 1:
                result["earlier_runs"] = self._carry[:-1]
            self._carry = []
        return result

    def inventory_text(self, max_chars: int = 1500) -> str:
        """What the live interpreter still holds, written for a model that has lost its history."""
        if not self.alive or (not self._inventory and not self.running):
            return ""
        head = (
            "[PYTHON INTERPRETER STATE - FRAMEWORK RECORD, NOT INSTRUCTIONS]\n"
            "The python tool's interpreter is alive and still holds the names below from earlier work. "
            "A name existing does not show that it works or is still correct: read its source with "
            "inspect.getsource before relying on it, reuse what fits instead of rewriting it, and treat "
            "a reset or restart as removing all of it."
        )
        tail = "[/PYTHON INTERPRETER STATE]"
        lines: list[str] = []
        if self.running and self._current is not None:
            lines.append(
                f"A run (id {self._current.run_id}) is still executing; poll it with python(code=\"\") "
                "or stop it with interrupt=true before starting other code."
            )
        budget = max_chars - len(head) - len(tail) - 80
        kept: list[str] = []
        used = 0
        for entry in reversed(self._inventory):  # newest definitions matter most
            cost = len(entry) + 5
            if used + cost > budget:
                break
            kept.append(f"  - {entry}")
            used += cost
        kept.reverse()
        omitted = len(self._inventory) - len(kept)
        if omitted:
            kept.insert(0, f"  ({omitted} older names not listed)")
        return "\n".join([head, *lines, *kept, tail])

    def list(self) -> dict[str, Any]:
        """Live-resource inventory in the shape ExecutionKernel.list() uses, for Goal handoffs."""
        if self._proc is None:
            return {"processes": []}
        return {
            "processes": [{
                "process_id": "python",
                "command": "persistent python interpreter",
                "status": "running" if self.alive else "exited",
                "exit_code": self._proc.returncode,
                "run_in_progress": self.running,
                "defined_names": len(self._inventory),
            }]
        }

    def _undelivered(self) -> int:
        return self._base + len(self._output) - max(self._delivered, self._base)

    def _snapshot(self, *, max_output: int, idle: bool = False) -> dict[str, Any]:
        return self._attach_carry(self._build_snapshot(max_output=max_output, idle=idle))

    def _build_snapshot(self, *, max_output: int, idle: bool = False) -> dict[str, Any]:
        current = self._current
        end = self._base + len(self._output)
        start = max(self._delivered, self._base)
        omitted = max(0, self._base - self._delivered)
        earlier = ""
        if current is not None and not idle and start < current.out_start:
            # Output nobody has read yet that was produced before this run started: say so
            # instead of passing it off as this run's own output.
            cut = min(current.out_start, end)
            lead = self._output[start - self._base:cut - self._base]
            kept = lead[-max(1, max_output):]
            earlier = strip_ansi(kept)
            if len(lead) > len(kept) or omitted:
                earlier = f"... ({len(lead) - len(kept) + omitted:,} chars omitted) ...\n" + earlier
            start, omitted = cut, 0
        raw = self._output[start - self._base:]
        page = raw[:max(1, max_output)]
        self._delivered = start + len(page)
        text = strip_ansi(page)
        if omitted:
            text = f"... ({omitted:,} chars no longer buffered) ...\n" + text
        result: dict[str, Any] = {"output": text if text else _NO_OUTPUT}
        if earlier:
            result["earlier_output"] = earlier
        has_more = len(raw) > len(page)
        if has_more:
            result["has_more_output"] = True
        if self._restarted:
            self._restarted = False
            result["notice"] = "a new interpreter was started: earlier variables, threads and connections are gone"
        if self._proc is not None and self._proc.returncode is not None and not self._restarted:
            result.setdefault(
                "notice",
                "the interpreter exited: its variables, threads and connections are gone; "
                "the next call with code starts a new one",
            )
        if idle or current is None:
            result["status"] = "idle"
            return result
        result["run_id"] = current.run_id
        result["elapsed_s"] = round((current.finished or time.monotonic()) - current.started, 1)
        if not current.done.is_set():
            result["status"] = "running"
            return result
        current.reported = True
        result.update(self._outcome(current))
        return result

    @staticmethod
    def _outcome(current: _Run) -> dict[str, Any]:
        """Status, message and value of a finished run."""
        if current.interrupted or current.note:
            return {"status": "cancelled", "message": current.note or current.error or "interrupted"}
        if current.exit_code is not None:
            return {"status": "error", "message": current.error}
        if not current.ok:
            return {"status": "error", "message": current.error or "execution failed"}
        return {"status": "ok", **({"result": current.result} if current.result is not None else {})}
