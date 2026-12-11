"""Interactive task scheduling, independent of terminal painting and stdin."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from rich.text import Text

from sn_agent.console import ConsoleHook
from sn_agent.terminal_ui import InputEvent, TerminalUI


@dataclass
class PendingInput:
    text: str
    mode: Literal["steer", "follow_up"] = "steer"
    claimed: bool = False


class GuidanceInbox:
    """Taking an input is not delivery: retain it until a model request uses it."""

    def __init__(self, delivered: Callable[[str, int], None] | None = None) -> None:
        self.items: list[PendingInput] = []
        self.delivered = delivered

    def submit(self, text: str, mode: Literal["steer", "follow_up"] = "steer") -> None:
        self.items.append(PendingInput(text, mode))

    async def drain(self, limit: int | None = None) -> list[dict[str, str]]:
        available = [item for item in self.items if item.mode == "steer" and not item.claimed]
        selected = available if limit is None else available[:max(0, limit)]
        for item in selected:
            item.claimed = True
        return [{"role": "user", "content": item.text} for item in selected]

    def acknowledge(self, messages: list[dict[str, Any]], iteration: int) -> None:
        # Use the governed request, not raw history: rejected/compacted-away input
        # must remain visible. This is request inclusion, not proof of task success.
        texts = []
        for message in messages:
            if message.get("role") != "user":
                continue
            content = message.get("content", "")
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                texts.extend(str(block.get("text", "")) for block in content if isinstance(block, dict))
        request_text = "\n".join(texts)
        delivered = [item for item in self.items if item.claimed and item.text in request_text]
        for item in delivered:
            self.items.remove(item)
            if self.delivered:
                self.delivered(item.text, iteration)

    def release(self) -> None:
        for item in self.items:
            item.claimed = False

    def restore(self) -> str:
        available = [item for item in self.items if not item.claimed]
        self.items = [item for item in self.items if item.claimed]
        return "\n\n".join(item.text for item in available)


class InteractiveController:
    """One active turn, one permanent input queue, and explicit queue pause rules."""

    def __init__(
        self,
        ui: TerminalUI,
        session: Any,
        hook: ConsoleHook,
        *,
        command: Callable[[str, Any], Awaitable[tuple[bool, Any]]] | None = None,
        after_turn: Callable[[Any, Any], Awaitable[None]] | None = None,
        continuation: Callable[[Any], str | None] | None = None,
        exit_when_idle: bool = False,
        initial_is_task: bool = False,
    ) -> None:
        self.ui, self.session, self.hook = ui, session, hook
        self.command, self.after_turn, self.continuation = command, after_turn, continuation
        self.exit_when_idle = exit_when_idle
        self.initial_is_task = initial_is_task
        self.inbox = GuidanceInbox(self._delivered)
        self.active: asyncio.Task | None = None
        self.phase = "空闲"
        self.started: float | None = None
        self.queue_paused = False
        self.exiting = False
        self.exit_code = 0
        self.last_result: Any = None
        self.saved_input_path: Path | None = None
        self.input_save_error: str | None = None
        self._invalid_checkpoint = False
        self._continuation_text: str | None = None
        ui.status, ui.pending = self.status, self.pending
        ui.initializing = False
        # Resolve dynamically so /new cannot leave a bound method from the old session.
        hook.runtime_status = lambda: self.session.contract_status_line()

    def _delivered(self, text: str, iteration: int) -> None:
        self.ui.console.print(Text(f"↪ 引导已纳入第 {iteration} 轮请求：{text}", style="cyan"))

    def status(self) -> str:
        phase = "已暂停（/continue 处理队列）" if self.queue_paused and not self.active else self.phase
        if self.active is None:
            try:
                contract = str(self.hook.runtime_status() or "").strip()
            except Exception:
                contract = ""
            return f"{phase} · {contract}" if contract else phase
        elapsed = int(time.monotonic() - self.started) if self.started is not None else 0
        return f"{phase} · {self.hook.status_summary()} · {elapsed // 60:02d}:{elapsed % 60:02d}"

    def pending(self) -> str:
        items = self.inbox.items
        if not items:
            return ""
        lines = []
        for item in items[:1]:
            label = "后续任务" if item.mode == "follow_up" else "待纳入请求" if item.claimed else "待处理引导"
            lines.append(f"{label}：{item.text.replace(chr(10), ' ')[:120]}")
        lines.append(f"共 {len(items)} 条 · Alt+↑ /dequeue 取回未取用消息")
        return "\n".join(lines)

    def _start(self, text: str) -> None:
        self.phase, self.started = "运行中", time.monotonic()
        self.last_result = None
        self.hook.rendered_final_content = None
        self.ui.console.print(Text(f"› {text}", style="bold cyan"))
        self.active = asyncio.create_task(self._execute(text))

    async def _execute(self, text: str) -> Any:
        force_task, self.initial_is_task = self.initial_is_task, False
        callbacks = {
            "steering_callback": self.inbox.drain,
            "injection_callback": self.inbox.drain,
            "model_input_callback": self.inbox.acknowledge,
        }
        if force_task:
            callbacks["force_task"] = True
        result = await self.session.send(text, **callbacks)
        self.last_result = result
        self.hook.stop()
        self.phase = "收尾中（可继续编辑/排队）"
        if self.after_turn is not None:
            await self.after_turn(result, self.session)
        return result

    def _stop(self) -> None:
        self.queue_paused = True
        self._continuation_text = None
        if self.active is not None and not self.active.done():
            if self.phase != "停止中":
                self.phase = "停止中"
                self.exit_code = 130
                self.active.cancel()
        else:
            self.ui.console.print("[dim]输入草稿已保留；/exit 或空输入时 Ctrl+D 退出[/dim]")

    async def handle(self, event: InputEvent) -> None:
        if event.kind == "exit" or event.text.strip().lower() in {"/exit", "/quit"}:
            self.exiting = True
            self._stop()
            return
        if event.kind == "stop" or event.text.strip().lower() in {"/stop", "/cancel"}:
            self._stop()
            return
        if event.kind == "restore" or event.text.strip().lower() == "/dequeue":
            self.ui.restore_draft(self.inbox.restore())
            return
        text = event.text.strip()
        if not text:
            return
        if text == "/continue":
            self.queue_paused = False
            return
        if text.startswith("/"):
            name = text.split()[0].lower()
            if self.active is not None and name not in {"/help", "/plan", "/memory", "/session"}:
                self.ui.console.print("[yellow]请先 /stop，再切换会话。[/yellow]")
                return
            if name == "/new" and self.inbox.items:
                self.ui.console.print("[yellow]请先 /dequeue 取回待处理消息，再 /new。[/yellow]")
                return
            if self.command is not None:
                try:
                    previous = self.session
                    self.exiting, self.session = await self.command(text, self.session)
                    if self.session is not previous:
                        self.last_result = None
                        self.queue_paused = False
                        self.hook.reset_status()
                except Exception as exc:
                    self.ui.console.print(Text(f"命令失败：{exc}", style="red"))
            return
        if self.active is None:
            # A fresh explicit submission may start while older queued work is paused.
            self.continuation = None
            self._continuation_text = None
            self._start(text)
        else:
            mode = "steer" if event.kind == "submit" and self.phase == "运行中" else "follow_up"
            if mode == "follow_up":
                self.continuation = None
                self._continuation_text = None
            self.inbox.submit(text, mode)
            self.ui.console.print(Text(f"↳ 已排队{'引导' if mode == 'steer' else '后续任务'}：{text}", style="cyan"))

    async def _finished(self) -> None:
        assert self.active is not None
        task, self.active = self.active, None
        self.hook.stop()
        self.inbox.release()
        # Leftover guidance belongs to the turn that just ended. It can become
        # a subsequent task, but must never steer an unrelated newly started one.
        for item in self.inbox.items:
            item.mode = "follow_up"
        self.phase = "空闲"
        try:
            result = task.result()
        except asyncio.CancelledError:
            self.queue_paused = True
            self.exit_code = 130
            self.ui.console.print("[yellow]已停止；已执行的操作不会撤销。草稿和未处理消息已保留。[/yellow]")
        except Exception as exc:
            self.queue_paused = True
            self.exit_code = 1
            self.ui.console.print(Text(f"执行出错：{exc}", style="red"))
        else:
            self.exit_code = 0 if getattr(result, "error", None) is None else 1
            # Only a normal final answer can release follow-ups automatically.
            # Never use queueing to bypass budgets, quota failures or cancellation.
            reason = getattr(result, "stop_reason", "final_answer")
            if self.exit_code or reason not in {"final_answer", "completed", "objective_completed", "goal_completed"}:
                self.queue_paused = True
            elif self.continuation is not None and not self.queue_paused:
                self._continuation_text = self.continuation(result)

    async def run(self, initial: str | None = None) -> int:
        reader = asyncio.create_task(self.ui.events.get())
        if initial:
            self._start(initial)
        try:
            while not self.exiting:
                if self.active is None and not reader.done() and self.ui.events.empty():
                    if not self.queue_paused and self.inbox.items:
                        self._start(self.inbox.items.pop(0).text)
                    elif not self.queue_paused and self._continuation_text and not self.ui.draft:
                        text, self._continuation_text = self._continuation_text, None
                        self._start(text)
                    elif self.exit_when_idle and not self.inbox.items and not self.ui.draft:
                        break
                waiting = {reader}
                if self.active is not None:
                    waiting.add(self.active)
                await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                # Process submitted input first when it races task completion.
                if reader.done():
                    await self.handle(reader.result())
                    reader = asyncio.create_task(self.ui.events.get())
                if self.active is not None and self.active.done():
                    await self._finished()
            return self.exit_code
        finally:
            if reader.done() and not reader.cancelled():
                event = reader.result()
                if event.kind in {"submit", "follow_up"} and not event.text.startswith("/"):
                    self.inbox.submit(event.text, "follow_up")
            else:
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader
            if self.active is not None:
                if not self.active.done() and not self.active.cancelling():
                    self.active.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self.active
            self.hook.stop()
            self.checkpoint_inputs()

    def checkpoint_inputs(self) -> None:
        """Capture shutdown input, including typing while async session.close runs."""
        while not self.ui.events.empty():
            event = self.ui.events.get_nowait()
            if event.kind in {"submit", "follow_up"} and not event.text.lstrip().startswith("/"):
                self.inbox.submit(event.text, "follow_up")
        self.inbox.release()
        try:
            self.save_inputs()
            self.input_save_error = None
        except OSError as exc:
            self.input_save_error = str(exc)

    def save_inputs(self) -> None:
        """Private atomic checkpoint; never auto-execute restored pending input."""
        root = getattr(self.session, "run_dir", None)
        if root is None:
            return
        path = Path(root) / "terminal-input.json"
        if self._invalid_checkpoint:
            # Preserve an unreadable prior checkpoint instead of overwriting user input.
            path = Path(root) / "terminal-input-recovery.json"
        payload = {"draft": self.ui.draft, "pending": [
            {"text": item.text, "mode": item.mode} for item in self.inbox.items
        ]}
        if not payload["draft"] and not payload["pending"] and (self._invalid_checkpoint or not path.exists()):
            return
        fd, temporary = tempfile.mkstemp(prefix=".terminal-input-", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        if payload["draft"] or payload["pending"]:
            self.saved_input_path = path

    def restore_inputs(self) -> None:
        root = getattr(self.session, "run_dir", None)
        if root is None:
            return
        path = Path(root) / "terminal-input.json"
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            draft = payload.get("draft", "")
            if isinstance(draft, str):
                self.ui.restore_draft(draft)
            for item in payload.get("pending", []):
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    self.inbox.submit(item["text"], "follow_up")
            if self.inbox.items:
                self.queue_paused = True
                self.ui.console.print("[yellow]已恢复待处理消息；/continue 继续，/dequeue 取回编辑。[/yellow]")
        except (OSError, ValueError, AttributeError, TypeError):
            self._invalid_checkpoint = True
            self.ui.console.print("[yellow]无法读取保存的输入；原文件未改动。[/yellow]")
