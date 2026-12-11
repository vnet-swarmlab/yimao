"""Session-scoped connection to the Rust host that schedules Goal and Action."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from itertools import count

from sn_agent.runtime.rust_host import host_binary

_current: ContextVar[SessionHost | None] = ContextVar("sn_agent_session_host", default=None)


class NativeHostError(RuntimeError):
    """A scheduling operation could not be completed by the native host."""


class SessionHost:
    def __init__(self) -> None:
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self.ids = count(1)
        self._closed = False

    @contextmanager
    def bind(self):
        token = _current.set(self)
        try:
            yield
        finally:
            _current.reset(token)

    async def request(self, operation: str, channel_id: int, **data) -> str:
        async with self._lock:
            if self._closed:
                raise NativeHostError("Rust session host is closed")
            # The stream is sequential. Even if the caller cancels after a write,
            # consume that reply before releasing the lock for another controller.
            transaction = asyncio.create_task(self._exchange(operation, channel_id, data))
            try:
                return await asyncio.shield(transaction)
            except asyncio.CancelledError:
                with suppress(Exception):
                    await transaction
                raise

    async def _exchange(self, operation, channel_id, data) -> str:
        proc = self._process
        if proc is None or proc.returncode is not None:
            if operation != "open":
                raise NativeHostError("Rust session host exited during scheduling")
            try:
                binary = await asyncio.to_thread(host_binary)
                proc = self._process = await asyncio.create_subprocess_exec(
                    str(binary), "serve", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    start_new_session=os.name == "posix", limit=1024 * 1024,
                )
            except (OSError, RuntimeError) as exc:
                raise NativeHostError(f"Could not start Rust session host: {exc}") from exc
        assert proc.stdin is not None and proc.stdout is not None
        frame = {"op": operation, "id": channel_id, **data}
        try:
            async with asyncio.timeout(10):
                proc.stdin.write((json.dumps(frame) + "\n").encode("utf-8"))
                await proc.stdin.drain()
                line = await proc.stdout.readline()
                if not line:
                    raise EOFError("scheduler closed its reply pipe")
                response = json.loads(line)
        except (OSError, EOFError, ValueError) as exc:
            # A lost reply cannot safely be retried. End this transport before
            # admitting a new controller, leaving persistent task state untouched.
            self._process = None
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.communicate()
            raise NativeHostError(f"Rust scheduler failed during {operation}: {exc}") from exc
        if not response["ok"]:
            raise NativeHostError(f"Rust session host: {response['error']}")
        return response["reply"]

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            proc, self._process = self._process, None
            if proc is not None:
                assert proc.stdin is not None
                proc.stdin.close()
                await proc.communicate()


class NativeChannel:
    """Scope one controller inside the current session, or own a standalone host."""

    def __init__(self, kind: str, *args: str):
        shared = _current.get()
        self._host = shared or SessionHost()
        self._owns_host = shared is None
        self._kind = kind
        self._args = args
        self._id = next(self._host.ids)

    async def __aenter__(self) -> NativeChannel:
        try:
            await self._host.request("open", self._id, kind=self._kind, args=self._args)
        except BaseException:
            # Cancellation can arrive immediately after the host allocated this ID.
            await self.__aexit__(*sys.exc_info())
            raise
        return self

    async def exchange(self, request: str) -> str:
        return await self._host.request("exchange", self._id, line=request)

    async def __aexit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None:
                await self._host.request("close", self._id)
            else:
                # A failed transport must not mask the original failure on cleanup.
                with suppress(Exception):
                    await self._host.request("close", self._id)
        finally:
            if self._owns_host:
                await self._host.close()
