"""Unified lifecycle for long-running and interactive subprocesses."""

from __future__ import annotations

import asyncio
import codecs
import os
import re
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

SpawnProcess = Callable[[], Awaitable[asyncio.subprocess.Process]]

# 终端控制序列：CSI（含光标移动/清行/颜色）、OSC（窗口标题等）、双字符转义。
# 交互式程序（MUD、REPL、带色 CLI）会在每条回执里重绘提示符，实测这些序列占
# 回执文本的 25%，且同一轮内历史每步重发，纯属计费噪声——模型读不出定位码的语义。
_ANSI_SEQUENCE = re.compile(
    r"""
    \x1b\[ [0-?]* [ -/]* [@-~]        # CSI，如 \x1b[256D、\x1b[1;34m、\x1b[K
    | \x1b\] .*? (?: \x07 | \x1b\\ ) # OSC，以 BEL 或 ST 收尾
    | \x1b [@-Z\\-_]                  # 其余双字符转义
    """,
    re.VERBOSE | re.DOTALL,
)


def strip_ansi(text: str) -> str:
    """剥离终端控制序列，保留可读正文。"""
    return _ANSI_SEQUENCE.sub("", text)


# 已有输出后再静默多久，即认为本次回应结束、可以提前返回。
# 交互式进程（MUD、REPL、数据库客户端）永不退出，原实现只能等满 wait 秒：
# 实测一次 run 的 2292 次 write_stdin 累计空等 16.2 小时，占墙钟 41%，
# 而回应通常在数百毫秒内到达。游标保证提前返回不会丢输出，只可能把一次
# 回应拆到下一次读取。
_OUTPUT_SETTLE_SECONDS = 0.5


@dataclass(slots=True)
class ManagedProcess:
    process_id: str
    command: str
    process: asyncio.subprocess.Process
    readers: list[asyncio.Task[None]] = field(default_factory=list)
    exit_waiter: asyncio.Task[int] | None = None
    watchdog: asyncio.Task[None] | None = None
    output: bytearray = field(default_factory=bytearray)
    base_offset: int = 0
    delivered_offset: int = 0
    timed_out: bool = False
    idle_timeout: float | None = None
    last_activity: float = field(default_factory=time.monotonic)
    deadline: float | None = None
    timeout_kind: str | None = None
    process_group: bool = False
    interaction_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def alive(self) -> bool:
        return self.process.returncode is None


class ExecutionKernel:
    """Own subprocesses and expose cursor-based incremental output.

    Tool wrappers decide how commands are guarded and spawned. The kernel only
    owns process identity, I/O attribution, output cursors, deadlines, and
    cleanup, which makes it reusable by shells, REPLs, protocol clients, and
    future execution adapters.
    """

    def __init__(
        self, *, max_processes: int = 8, max_buffer_bytes: int = 1_000_000,
        max_completed: int = 32,
    ) -> None:
        self.max_processes = max_processes
        self.max_buffer_bytes = max_buffer_bytes
        self.max_completed = max(1, max_completed)
        self._processes: dict[str, ManagedProcess] = {}
        self._start_lock = asyncio.Lock()

    async def start(
        self,
        command: str,
        spawn: SpawnProcess,
        *,
        yield_time: float = 1.0,
        timeout: float | None = None,
        wall_timeout: float | None = None,
        stdin_open: bool = True,
        process_group: bool = False,
        id_prefix: str = "proc",
        max_output: int = 10_000,
    ) -> dict[str, Any]:
        async with self._start_lock:
            if sum(record.alive for record in self._processes.values()) >= self.max_processes:
                return {
                    "status": "error",
                    "message": f"process limit reached ({self.max_processes})",
                }
            completed = [
                key for key, item in self._processes.items()
                if not item.alive and all(reader.done() for reader in item.readers)
            ]
            for key in completed[:max(0, len(completed) - self.max_completed + 1)]:
                self._processes.pop(key)
            process = await spawn()
            process_id = f"{id_prefix}-{uuid.uuid4().hex[:10]}"
            record = ManagedProcess(
                process_id,
                command,
                process,
                idle_timeout=timeout,
                deadline=time.monotonic() + wall_timeout if wall_timeout is not None else None,
                process_group=process_group,
            )
            self._processes[process_id] = record
        if not stdin_open and process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            record.readers.append(asyncio.create_task(self._drain(record, process.stdout)))
        if process.stderr is not None:
            record.readers.append(
                asyncio.create_task(self._drain(record, process.stderr, prefix=b"STDERR:\n"))
            )
        record.exit_waiter = asyncio.create_task(process.wait())
        if timeout is not None or wall_timeout is not None:
            record.watchdog = asyncio.create_task(self._enforce_timeout(record))
        try:
            await self._wait(record, yield_time)
        except asyncio.CancelledError:
            await self._terminate(record)
            raise
        return self.snapshot(process_id, cursor=0, max_output=max_output)

    async def write(
        self,
        process_id: str,
        data: str,
        *,
        cursor: int | None = None,
        wait: float = 0.25,
        append_newline: bool = False,
        max_output: int = 10_000,
        close_stdin: bool = False,
    ) -> dict[str, Any]:
        record = self._processes.get(process_id)
        if record is None:
            return self._unknown(process_id)
        async with record.interaction_lock:
            if not record.alive:
                return self.snapshot(process_id, cursor=cursor, max_output=max_output)
            payload = data + "\n" if append_newline and not data.endswith("\n") else data
            stdin = record.process.stdin
            if stdin is None or stdin.is_closing():
                return {"process_id": process_id, "status": "error", "message": "stdin closed; start with tty=true or stdin_open=true"}
            try:
                if payload:
                    stdin.write(payload.encode("utf-8", errors="replace"))
                    await stdin.drain()
                    self._touch(record)
                if close_stdin:
                    stdin.close()
            except (BrokenPipeError, ConnectionResetError):
                pass
            await self._wait(record, wait)
            return self.snapshot(process_id, cursor=cursor, max_output=max_output)

    async def poll(
        self,
        process_id: str,
        *,
        cursor: int | None = None,
        wait: float = 0.0,
        max_output: int = 10_000,
    ) -> dict[str, Any]:
        record = self._processes.get(process_id)
        if record is None:
            return self._unknown(process_id)
        async with record.interaction_lock:
            await self._wait(record, wait, unread_counts=True)
            return self.snapshot(process_id, cursor=cursor, max_output=max_output)

    def snapshot(
        self, process_id: str, *, cursor: int | None = None, max_output: int = 10_000
    ) -> dict[str, Any]:
        record = self._processes.get(process_id)
        if record is None:
            return self._unknown(process_id)
        requested = max(
            0,
            int(record.delivered_offset if cursor is None else cursor),
        )
        omitted_before = max(0, record.base_offset - requested)
        end_cursor = record.base_offset + len(record.output)
        start_cursor = min(max(requested, record.base_offset), end_cursor)
        start = start_cursor - record.base_offset
        raw = bytes(record.output[start:])
        # Consume only the page actually returned, including only whole UTF-8
        # characters. A live stream can end in a partial character this poll.
        page = raw[:max(4, max_output)]
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text = decoder.decode(page, final=not record.alive and len(page) == len(raw))
        pending, _ = decoder.getstate()
        next_cursor = start_cursor + len(page) - len(pending)
        record.delivered_offset = next_cursor
        # 游标基于解码前的原始字节推进，剥离只作用于返回给调用方的文本，
        # 因此不会影响增量读取的正确性。
        text = strip_ansi(text)
        if omitted_before:
            text = f"... ({omitted_before:,} bytes no longer buffered) ...\n" + text
        status = "running" if record.alive else "exited"
        return {
            "process_id": process_id,
            "status": status,
            "output": text if text else "(no new output)",
            "next_cursor": next_cursor,
            "exit_code": record.process.returncode,
            "timed_out": record.timed_out,
            "timeout_kind": record.timeout_kind,
            "has_more_output": next_cursor < end_cursor,
            "omitted_bytes": omitted_before,
        }

    async def terminate(
        self,
        process_id: str,
        *,
        cursor: int | None = None,
        max_output: int = 10_000,
    ) -> dict[str, Any]:
        record = self._processes.get(process_id)
        if record is None:
            return self._unknown(process_id)
        await self._terminate(record)
        return self.snapshot(process_id, cursor=cursor, max_output=max_output)

    def list(self) -> dict[str, Any]:
        return {
            "processes": [
                {
                    "process_id": record.process_id,
                    "command": record.command,
                    "status": "running" if record.alive else "exited",
                    "exit_code": record.process.returncode,
                    "output_bytes": record.base_offset + len(record.output),
                    "next_cursor": record.delivered_offset,
                }
                for record in self._processes.values()
            ]
        }

    async def aclose(self) -> None:
        for record in list(self._processes.values()):
            await self._terminate(record)
        self._processes.clear()

    async def _drain(
        self,
        record: ManagedProcess,
        stream: asyncio.StreamReader,
        *,
        prefix: bytes = b"",
    ) -> None:
        first = True
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                return
            if first and prefix:
                record.output.extend(prefix)
                first = False
            record.output.extend(chunk)
            self._touch(record)
            if len(record.output) > self.max_buffer_bytes:
                # Keep the tail at the hard memory cap; snapshots explicitly
                # report any unread bytes dropped before the caller's cursor.
                dropped = len(record.output) - self.max_buffer_bytes
                del record.output[:dropped]
                record.base_offset += dropped

    @staticmethod
    def _timeout_pending_before(record: ManagedProcess, deadline: float) -> bool:
        """进程自身的显式超时是否会在本次等待窗口内触发。

        会触发就不能走静默提前返回：否则快照早于看门狗，``timed_out`` 永远读不到。
        """
        pending = [
            value
            for value in (
                record.deadline,
                None if record.idle_timeout is None else record.last_activity + record.idle_timeout,
            )
            if value is not None
        ]
        return bool(pending) and min(pending) <= deadline

    async def _wait(self, record: ManagedProcess, seconds: float, *, unread_counts: bool = False) -> None:
        """等待至多 seconds：进程退出、或已产出的输出静默够久即提前返回。

        从未产出任何输出时仍等满，不牺牲「响应慢」这一场景；轮询开始时已有未读输出则算已产出。
        """
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        deadline = time.monotonic() + seconds
        settle = max(0.05, min(_OUTPUT_SETTLE_SECONDS, seconds / 4))
        produced = len(record.output)
        # Output that arrived while the model was thinking counts as produced: run batch learn2
        # polled with wait_ms 240000 after the replies were already buffered and sat out all of it.
        # A write waits for the reply to what it sent, so only a poll counts what is already there.
        unread = unread_counts and record.base_offset + len(record.output) > record.delivered_offset
        quiet_since: float | None = time.monotonic() if unread else None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            try:
                await asyncio.wait_for(
                    asyncio.shield(record.exit_waiter),
                    timeout=min(remaining, settle / 2),
                )
            except TimeoutError:
                now = time.monotonic()
                current = len(record.output)
                if current != produced:
                    produced, quiet_since = current, now
                elif (
                    quiet_since is not None
                    and now - quiet_since >= settle
                    and not self._timeout_pending_before(record, deadline)
                ):
                    return
                continue
            break
        if record.readers:
            await asyncio.wait(record.readers, timeout=max(0, deadline - time.monotonic()))

    async def _enforce_timeout(self, record: ManagedProcess) -> None:
        """Enforce only explicit deadlines; polling does not renew an idle lease."""
        while record.alive:
            deadlines = []
            if record.idle_timeout is not None:
                deadlines.append((record.last_activity + record.idle_timeout, "idle"))
            if record.deadline is not None:
                deadlines.append((record.deadline, "wall"))
            deadline, kind = min(deadlines)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                record.timed_out = True
                record.timeout_kind = kind
                await self._terminate(record, cancel_watchdog=False)
                return
            try:
                await asyncio.wait_for(
                    asyncio.shield(record.exit_waiter), timeout=remaining,
                )
                return
            except TimeoutError:
                # Activity may have renewed the lease while this wait was in
                # flight. Recompute from the monotonic activity timestamp.
                continue

    @staticmethod
    def _touch(record: ManagedProcess) -> None:
        record.last_activity = time.monotonic()

    @staticmethod
    def _group_has_members(pgid: int) -> bool:
        """进程组里是否还有成员（0 号信号只做存在性探测，不投递）。

        直接子进程退出并不代表组空了：``nohup cmd &`` 这类写法让 shell 立刻退出，
        而后台孙进程留在同一组里继续跑。实证中一个这样的孙进程活了 10 天、父进程
        早已不在（PPID 1），仍占着外部连接——对资源租约而言，这意味着「锁释放了
        但资源没释放」，下一个持有者会拿到一个交付不了的独占承诺。
        """
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            return False
        except OSError:
            return False
        return True

    @staticmethod
    def _child_groups(pid: int) -> set[int]:
        """直接子进程各自所在的进程组（不含 pid 自己的组）。

        tty 模式经 ``script`` 启动，真正的 shell 在 pty 上另开会话、自成一组，
        杀 ``script`` 的组碰不到它。不在后台时 pty 挂断的 SIGHUP 会顺带结束它，
        但实验用 nohup 启动，SIGHUP 被忽略：learn3 磨药第 2 次 Agent 三次
        terminate 后，三个游戏脚本都空转了 14 小时。
        """
        try:
            out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return set()
        groups = set()
        for child in out.split():
            try:
                groups.add(os.getpgid(int(child)))
            except (ProcessLookupError, ValueError):
                continue
        return groups - {pid}

    @staticmethod
    def kill_windows_process_tree(pid: int) -> None:
        """Best-effort termination of a Windows process and all of its descendants."""
        if os.name != "nt" or pid <= 0:
            return
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                timeout=5,
                check=False,
                creationflags=creationflags,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    async def _terminate(self, record: ManagedProcess, *, cancel_watchdog: bool = True) -> None:
        # Only shell-owned groups created with start_new_session may be killed.
        # Their descendants can retain output pipes even after the shell exits.
        if (
            record.process_group and os.name != "nt"
            and (
                record.alive
                or any(not task.done() for task in record.readers)
                or self._group_has_members(record.process.pid)
            )
        ):
            groups = self._child_groups(record.process.pid) if record.alive else set()
            for pgid in (record.process.pid, *groups):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        if os.name == "nt" and (record.alive or any(not task.done() for task in record.readers)):
            self.kill_windows_process_tree(record.process.pid)
        if record.alive:
            if not record.process_group or os.name == "nt":
                try:
                    record.process.kill()
                except ProcessLookupError:
                    pass
            try:
                await asyncio.wait_for(record.process.wait(), timeout=5.0)
            except TimeoutError:
                pass
        if cancel_watchdog and record.watchdog and record.watchdog is not asyncio.current_task():
            record.watchdog.cancel()
        await asyncio.gather(*record.readers, return_exceptions=True)

    @staticmethod
    def _unknown(process_id: str) -> dict[str, Any]:
        return {"process_id": process_id, "status": "error", "message": "unknown process"}
