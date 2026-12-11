"""One terminal owner: native scrollback above a compact persistent editor.

Rich formats output into a stream; only prompt_toolkit writes to the actual tty.
Task completion never exits or resets the editor. No runner code reads stdin.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import re
import signal
import sys
import threading
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Awaitable, Callable, Literal

from loguru import logger
from prompt_toolkit.application import Application
from prompt_toolkit.data_structures import Point
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import Input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl, UIContent, UIControl
from prompt_toolkit.output import Output
from prompt_toolkit.renderer import print_formatted_text
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import TextArea
from rich.console import Console

InputKind = Literal["submit", "follow_up", "stop", "exit", "restore"]
PaletteAction = Literal["submit", "scope"]
_STDERR_SINK = 0
_MAX_PENDING_OUTPUT = 1_000_000
_OUTPUT_BATCH = 64_000
_MAX_THINKING_BLOCKS = 5000
# Do not allow ANSI's zero-width escape delimiters or raw control characters.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1a\x1c-\x1f\x7f-\x9f]")


@lru_cache(maxsize=512)
def _wrapped_rows(text: str, width: int) -> list[list[tuple[str, str]]]:
    """Wrap history by terminal cells, not logical lines or Unicode codepoints."""
    width = max(1, width)
    rows: list[list[tuple[str, str]]] = []
    row: list[tuple[str, list[str]]] = []
    used = 0
    for style, fragment in to_formatted_text(ANSI(_CONTROL.sub("", text.expandtabs(4)))):
        for char in fragment:
            size = get_cwidth(char)
            if size > width:
                char, size = "?", 1
            if used + size > width:
                rows.append([(style, "".join(chars)) for style, chars in row])
                row, used = [], 0
            if not row or row[-1][0] != style:
                row.append((style, []))
            row[-1][1].append(char)
            used += size
    rows.append([(style, "".join(chars)) for style, chars in row])
    return rows


@dataclass(frozen=True)
class InputEvent:
    kind: InputKind
    text: str = ""


@dataclass(frozen=True)
class CommandPaletteItem:
    """One executable command or a navigation entry in the slash palette."""

    command: str
    description: str
    enabled: bool = True
    disabled_reason: str = ""
    action: PaletteAction = "submit"


class OutputBuffer(io.TextIOBase):
    """Thread-safe, bounded output mailbox. Overflow is visibly reported."""

    def __init__(self, capacity: int = 2048) -> None:
        self._chunks: deque[str] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._dropped = 0

    @property
    def encoding(self) -> str:
        return "utf-8"

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        with self._lock:
            for offset in range(0, len(text), 8192):
                if len(self._chunks) == self._chunks.maxlen:
                    self._dropped += 1
                self._chunks.append(text[offset:offset + 8192])
        return len(text)

    def drain(self) -> str:
        with self._lock:
            chunks = list(self._chunks)
            self._chunks.clear()
            dropped, self._dropped = self._dropped, 0
        notice = f"\n[输出过快，省略 {dropped} 块预览；请查看运行日志/transcript]\n" if dropped else ""
        return notice + "".join(chunks)


class TranscriptControl(UIControl):
    """Only visible lines are rendered; retained preview has a fixed upper bound."""

    def __init__(self, max_lines: int = 5000) -> None:
        self.lines: list[str] = []
        self.partial = ""
        self.max_lines = max_lines
        self.position: tuple[int, int] | None = None  # Absolute line id + wrapped row.
        self.first_line = 0
        self.visible_rows: list[list[tuple[str, str]]] = []

    def append(self, text: str) -> None:
        if not text:
            return
        parts = (self.partial + text.replace("\r\n", "\n").replace("\r", "\n")).split("\n")
        self.partial = parts.pop()
        # Split in linear time, including giant newline-terminated lines. Neither
        # parsing nor rendering a single long tool/log write may monopolize input.
        complete = max(0, (len(self.partial) - 1) // 8192) * 8192
        if complete:
            parts.append(self.partial[:complete])
            self.partial = self.partial[complete:]
        for part in parts:
            self.lines.extend(part[offset:offset + 8192] for offset in range(0, len(part), 8192))
            if not part:
                self.lines.append("")
        excess = max(0, len(self.lines) - self.max_lines)
        if excess:
            del self.lines[:excess]
            self.first_line += excess
            if self.position is not None:
                self.position = max(self.position, (self.first_line, 0))

    def replace(self, text: str) -> None:
        """Replace retained content while keeping the same layout control."""
        self.lines.clear()
        self.partial = ""
        self.position = None
        self.first_line = 0
        self.visible_rows.clear()
        self.append(text)

    @property
    def last_line(self) -> int:
        return self.first_line + max(0, len(self.lines) - (not self.partial))

    def _rows(self, line: int, width: int) -> list[list[tuple[str, str]]]:
        index = line - self.first_line
        text = self.lines[index] if index < len(self.lines) else self.partial
        return _wrapped_rows(text, width)

    def _move(self, anchor: tuple[int, int], amount: int, width: int) -> tuple[int, int]:
        line, row = anchor
        line = min(self.last_line, max(self.first_line, line))
        row = min(row, len(self._rows(line, width)) - 1)
        while amount < 0:
            if row + amount >= 0:
                return line, row + amount
            if line == self.first_line:
                return line, 0
            amount += row + 1
            line -= 1
            row = len(self._rows(line, width)) - 1
        while amount > 0:
            remaining = len(self._rows(line, width)) - row - 1
            if amount <= remaining:
                return line, row + amount
            if line == self.last_line:
                return line, len(self._rows(line, width)) - 1
            amount -= remaining + 1
            line, row = line + 1, 0
        return line, row

    def _tail_start(self, width: int, height: int) -> tuple[int, int]:
        last = self.last_line
        return self._move((last, len(self._rows(last, width)) - 1), -max(0, height - 1), width)

    def scroll(self, rows: int, *, width: int, height: int) -> None:
        tail = self._tail_start(width, height)
        anchor = self._move(self.position or tail, rows, width)
        self.position = None if rows > 0 and anchor >= tail else anchor

    def create_content(self, width: int, height: int) -> UIContent:
        line, offset = self._move(self.position or self._tail_start(width, height), 0, width)
        rows = []
        while line <= self.last_line and len(rows) < height:
            rows.extend(self._rows(line, width)[offset:offset + height - len(rows)])
            line, offset = line + 1, 0
        self.visible_rows = rows
        return UIContent(
            get_line=lambda index: rows[index], line_count=len(rows),
            cursor_position=Point(x=0, y=0), show_cursor=False,
        )


class TerminalUI:
    """The editor and event queue live for the whole interactive invocation."""

    def __init__(self, *, input: Input | None = None, output: Output | None = None) -> None:
        self.events: asyncio.Queue[InputEvent] = asyncio.Queue()
        self.stream = OutputBuffer()
        self.console = Console(file=self.stream, force_terminal=True, color_system="standard")
        self.transcript = TranscriptControl()
        self.expanded_transcript = TranscriptControl(max_lines=50_000)
        self.thinking_expanded = False
        self._thinking_blocks: dict[str, str] = {}
        self._thinking_serial = 0
        self.status: Callable[[], str] = lambda: "初始化中…"
        self.pending: Callable[[], str] = lambda: ""
        self.initializing = False
        self._worker: asyncio.Task | None = None
        self.reviewing = False
        self._unseen_outputs = 0
        self._native_pending = ""
        self._output_lock = asyncio.Lock()
        self.command_palette_items: Callable[[], list[CommandPaletteItem]] = lambda: []
        self.scope_palette_items: Callable[[], list[CommandPaletteItem]] = lambda: []
        self._palette_mode: Literal["base", "scope"] | None = None
        self._palette_selection = -1
        self._palette_offset = 0
        self._palette_dismissed_text: str | None = None
        self._scope_items: list[CommandPaletteItem] = []
        self._prompt_future: asyncio.Future[str] | None = None
        self._secret_input = False
        self._input_label = "› "
        self.editor = TextArea(
            multiline=True, wrap_lines=True, history=InMemoryHistory(),
            password=Condition(lambda: self._secret_input),
            prompt=lambda: [("class:prompt", self._input_label)],
            height=lambda: self._editor_height(), dont_extend_height=True,
        )
        bindings = KeyBindings()

        @bindings.add("enter")
        def submit(event):
            if self._palette_visible():
                self._activate_palette_selection()
            else:
                self.submit("submit")

        palette_visible = Condition(self._palette_visible)

        @bindings.add("up", filter=palette_visible)
        def palette_up(event):
            self._move_palette_selection(-1)

        @bindings.add("down", filter=palette_visible)
        def palette_down(event):
            self._move_palette_selection(1)

        @bindings.add("escape", filter=palette_visible)
        def dismiss_palette(event):
            self._dismiss_palette()

        @bindings.add("escape", "enter")
        def follow_up(event):
            self.submit("follow_up")

        @bindings.add("c-j")
        def newline(event):
            self.editor.buffer.insert_text("\n")

        @bindings.add("c-c")
        def stop(event):
            if self._prompt_future is not None:
                if not self._prompt_future.done():
                    self._prompt_future.set_exception(ValueError("已取消配置"))
                self.editor.buffer.reset()
            elif self.initializing:
                self._cancel_worker()
            else:
                self.events.put_nowait(InputEvent("stop"))

        @bindings.add("c-d")
        def exit_or_delete(event):
            if self._prompt_future is not None:
                if not self._prompt_future.done():
                    self._prompt_future.set_exception(ValueError("已取消配置"))
                self.editor.buffer.reset()
            elif self.draft:
                self.editor.buffer.delete()
            else:
                if self.initializing:
                    self._cancel_worker()
                else:
                    self.events.put_nowait(InputEvent("exit"))

        @bindings.add("escape", "up")
        def restore(event):
            self.events.put_nowait(InputEvent("restore"))

        @bindings.add("c-t")
        def toggle_thinking(event):
            if not self._thinking_blocks:
                return
            self.thinking_expanded = not self.thinking_expanded
            if self.thinking_expanded:
                self._collect_output()
                self._rebuild_expanded_transcript()
                self.reviewing = False
                self.expanded_transcript.position = None
            else:
                self._unseen_outputs = 0
            event.app.invalidate()

        @bindings.add("pageup")
        def page_up(event):
            if self.thinking_expanded:
                self.expanded_transcript.scroll(
                    -self._history_height(),
                    width=self.app.output.get_size().columns,
                    height=self._history_height(),
                )
                return
            self.reviewing = True
            self.transcript.scroll(-self._history_height(),
                                   width=self.app.output.get_size().columns,
                                   height=self._history_height())

        @bindings.add("pagedown")
        def page_down(event):
            if self.thinking_expanded:
                self.expanded_transcript.scroll(
                    self._history_height(),
                    width=self.app.output.get_size().columns,
                    height=self._history_height(),
                )
            elif self.reviewing:
                self.transcript.scroll(self._history_height(),
                                       width=self.app.output.get_size().columns,
                                       height=self._history_height())
                if self.transcript.position is None:
                    self._return_to_live()

        @bindings.add("c-end")
        def return_to_live(event):
            if self.thinking_expanded:
                self.expanded_transcript.position = None
                event.app.invalidate()
            else:
                self._return_to_live()

        self.history_window = Window(self.transcript, wrap_lines=False, always_hide_cursor=True,
                                     height=lambda: self._history_height())
        self.expanded_history_window = Window(
            self.expanded_transcript, wrap_lines=False, always_hide_cursor=True,
            height=lambda: self._history_height(),
        )
        layout = HSplit([
            ConditionalContainer(
                self.expanded_history_window,
                filter=Condition(lambda: self.thinking_expanded),
            ),
            ConditionalContainer(
                self.history_window,
                filter=Condition(lambda: self.reviewing and not self.thinking_expanded),
            ),
            ConditionalContainer(
                Window(FormattedTextControl(lambda: ANSI(_CONTROL.sub("", self._partial_output()))),
                       height=1, wrap_lines=False),
                filter=Condition(
                    lambda: bool(self._partial_output())
                    and not self.reviewing
                    and not self.thinking_expanded
                ),
            ),
            Window(FormattedTextControl(lambda: self.pending()),
                   height=lambda: self._pending_height(), style="class:pending"),
            ConditionalContainer(
                Window(
                    FormattedTextControl(self._palette_fragments),
                    height=lambda: self._palette_height(),
                    wrap_lines=False,
                ),
                filter=palette_visible,
            ),
            ConditionalContainer(Window(height=1, char="─", style="class:separator"),
                                 filter=Condition(lambda: self.app.output.get_size().rows >= 4)),
            self.editor,
            Window(FormattedTextControl(self._footer), height=1, style="class:status"),
        ])
        self.app: Application[int] = Application(
            layout=Layout(layout, focused_element=self.editor), key_bindings=bindings,
            full_screen=False, mouse_support=False, erase_when_done=True, input=input, output=output,
            min_redraw_interval=0.05, max_render_postpone_time=0.1,
            style=Style.from_dict({
                "prompt": "bold #7dd3fc", "separator": "#444444",
                "status": "#888888", "pending": "#7dd3fc",
                "palette.header": "bold #7dd3fc",
                "palette.item": "#d0d0d0",
                "palette.selected": "bold #ffffff bg:#1f4f6f",
                "palette.disabled": "#666666",
            }),
        )
        self.editor.buffer.on_text_changed += self._on_editor_text_changed

    def _on_editor_text_changed(self, _buffer) -> None:
        if self._prompt_future is not None:
            self._close_palette()
            return
        text = self.draft
        if self._palette_dismissed_text is not None and text != self._palette_dismissed_text:
            self._palette_dismissed_text = None
        if (
            not text.startswith("/")
            or "\n" in text
            or text == self._palette_dismissed_text
        ):
            self._close_palette()
            return
        self._palette_mode = "base"
        self._scope_items = []
        self._palette_offset = 0
        self._sync_palette_selection(reset=True)
        self.app.invalidate()

    def _base_palette_items(self) -> list[CommandPaletteItem]:
        try:
            items = list(self.command_palette_items())
        except Exception:
            logger.debug("Task-memory command palette provider failed")
            return []
        query = self.draft.strip().lower()
        if not query:
            return []
        return [
            item for item in items
            if item.command.lower().startswith(query)
            or item.command.lower().replace("<", "").replace(">", "").startswith(query)
        ]

    def _current_palette_items(self) -> list[CommandPaletteItem]:
        if self._palette_mode == "scope":
            return self._scope_items
        if self._palette_mode == "base":
            return self._base_palette_items()
        return []

    def _palette_visible(self) -> bool:
        if self._palette_mode == "scope":
            return True
        return self._palette_mode == "base" and bool(self._base_palette_items())

    def _sync_palette_selection(self, *, reset: bool = False) -> None:
        items = self._current_palette_items()
        selectable = [index for index, item in enumerate(items) if item.enabled]
        if not selectable:
            self._palette_selection = -1
            self._palette_offset = 0
            return
        if reset or self._palette_selection not in selectable:
            self._palette_selection = selectable[0]
        self._ensure_palette_selection_visible()

    def _ensure_palette_selection_visible(self) -> None:
        if self._palette_selection < 0:
            return
        page = self._palette_page_size()
        if self._palette_selection < self._palette_offset:
            self._palette_offset = self._palette_selection
        elif self._palette_selection >= self._palette_offset + page:
            self._palette_offset = self._palette_selection - page + 1

    def _move_palette_selection(self, delta: int) -> None:
        items = self._current_palette_items()
        selectable = [index for index, item in enumerate(items) if item.enabled]
        if not selectable:
            return
        try:
            position = selectable.index(self._palette_selection)
        except ValueError:
            position = 0
        self._palette_selection = selectable[(position + delta) % len(selectable)]
        self._ensure_palette_selection_visible()
        self.app.invalidate()

    def _activate_palette_selection(self) -> None:
        items = self._current_palette_items()
        index = self._palette_selection
        if index < 0 or index >= len(items) or not items[index].enabled:
            return
        item = items[index]
        if item.action == "scope":
            try:
                self._scope_items = list(self.scope_palette_items())
            except Exception:
                logger.debug("Task-memory scope palette provider failed")
                self._scope_items = []
            self._palette_mode = "scope"
            self._palette_offset = 0
            self._sync_palette_selection(reset=True)
            self.app.invalidate()
            return
        self._send_palette_command(item.command)

    def _send_palette_command(self, command: str) -> None:
        self._palette_mode = None
        self._palette_dismissed_text = None
        self._scope_items = []
        self.events.put_nowait(InputEvent("submit", command))
        self.editor.buffer.history.append_string(command)
        self.editor.buffer.reset()
        self.app.invalidate()

    def _dismiss_palette(self) -> None:
        self._palette_dismissed_text = self.draft
        self._close_palette()
        self.app.invalidate()

    def _close_palette(self) -> None:
        self._palette_mode = None
        self._palette_selection = -1
        self._palette_offset = 0
        self._scope_items = []

    def _palette_page_size(self) -> int:
        return max(1, min(6, self.app.output.get_size().rows - 5))

    def _palette_height(self) -> int:
        if not self._palette_visible():
            return 0
        return 1 + min(max(1, len(self._current_palette_items())), self._palette_page_size())

    def _palette_fragments(self) -> list[tuple[str, str]]:
        mode = self._palette_mode
        items = self._current_palette_items()
        header = "Task Memory commands" if mode == "base" else "Select Task Memory scope"
        fragments: list[tuple[str, str]] = [("class:palette.header", f"{header}\n")]
        if mode == "scope" and not items:
            fragments.append(("class:palette.disabled", "  没有可用的 ready scope（Esc 关闭）"))
            return fragments
        page = self._palette_page_size()
        start = min(self._palette_offset, max(0, len(items) - page))
        for index, item in enumerate(items[start:start + page], start=start):
            selected = index == self._palette_selection and item.enabled
            marker = "> " if selected else "  "
            detail = item.description
            if not item.enabled and item.disabled_reason:
                detail = item.disabled_reason
            command = _CONTROL.sub("", item.command).replace("\x1b", "").replace("\n", " ")
            detail = _CONTROL.sub("", detail).replace("\x1b", "").replace("\n", " ")
            style = (
                "class:palette.selected" if selected
                else "class:palette.item" if item.enabled
                else "class:palette.disabled"
            )
            separator = "  " if detail else ""
            suffix = "\n" if index < min(len(items), start + page) - 1 else ""
            fragments.append((style, f"{marker}{command}{separator}{detail}{suffix}"))
        return fragments

    def _editor_height(self) -> int:
        size = self.app.output.get_size()
        width = max(1, size.columns - 2)
        rows = sum(max(1, (get_cwidth(line.expandtabs(4)) + width) // width)
                   for line in self.draft.split("\n"))
        return min(rows, max(1, min(6, size.rows - 4 - self._palette_height())))

    def _pending_height(self) -> int:
        return min(2, len(self.pending().splitlines()), max(0, self.app.output.get_size().rows - 4))

    def _history_height(self) -> int:
        return max(
            1,
            self.app.output.get_size().rows
            - self._editor_height()
            - self._pending_height()
            - self._palette_height()
            - 2,
        )

    def _return_to_live(self) -> None:
        self.reviewing = False
        self.transcript.position = None
        self._unseen_outputs = 0
        self.app.invalidate()

    def _partial_output(self) -> str:
        return self._native_pending.rsplit("\n", 1)[-1][-8192:]

    def _footer(self) -> str:
        if self.thinking_expanded:
            return (
                "所有 Thinking 已展开 · Ctrl+T 全部折叠 · "
                f"+{self._unseen_outputs} 段新输出 · PgUp/PgDn 滚动 · Ctrl+End 到底"
            )
        if self.reviewing:
            return f"历史回看 · +{self._unseen_outputs} 段新输出 · PgUp/PgDn 翻页 · Ctrl+End 返回最新"
        status = self.status()
        if status.startswith("运行中"):
            hint = "Enter 引导 · Ctrl+C 停止"
        elif status.startswith(("收尾中", "停止中")):
            hint = "Enter 排队 · Ctrl+C 停止"
        else:
            hint = "Enter 发送 · /help"
        if self._thinking_blocks:
            hint += " · Ctrl+T 展开所有 Thinking"
        return f"{status}  ·  {hint}"

    @property
    def draft(self) -> str:
        return "" if self._secret_input else self.editor.text

    async def ask_input(self, label: str, *, secret: bool = False) -> str:
        """Read one wizard answer through the persistent editor; secrets never enter history."""
        if self._prompt_future is not None:
            raise RuntimeError("another terminal question is active")
        self._prompt_future = asyncio.get_running_loop().create_future()
        self._secret_input = secret
        self._input_label = label
        self._close_palette()
        self.editor.buffer.reset()
        self.app.invalidate()
        try:
            return await self._prompt_future
        finally:
            self.editor.buffer.reset()
            self._prompt_future = None
            self._secret_input = False
            self._input_label = "› "
            self.app.invalidate()

    def restore_draft(self, text: str) -> None:
        self.editor.text = "\n\n".join(part for part in (text, self.draft) if part)
        self.editor.buffer.cursor_position = len(self.editor.text)
        self.app.invalidate()

    def add_thinking(self, step: int, preview: str, text: str) -> None:
        """Insert one expandable thinking block at its transcript position."""
        if not text.strip():
            return

        self._collect_output()
        self._thinking_serial += 1
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        has_more = len(lines) > 1 or (lines and preview != lines[0])
        suffix = " (折叠，Ctrl+T 展开)" if has_more else ""
        label = f"Thinking #{self._thinking_serial} · step {step}"
        collapsed = f"│ {label} · {preview}{suffix}"
        expanded = "\n".join(
            [f"│ {label} (已展开，Ctrl+T 折叠)"]
            + [f"│ {line}" if line else "│" for line in text.split("\n")]
        )
        if collapsed not in self._thinking_blocks and len(self._thinking_blocks) >= _MAX_THINKING_BLOCKS:
            self._thinking_blocks.pop(next(iter(self._thinking_blocks)))
        self._thinking_blocks[collapsed] = expanded
        self.transcript.append(("\n" if self.transcript.partial else "") + collapsed + "\n")
        if self._native_pending and not self._native_pending.endswith("\n"):
            self._native_pending += "\n"
        self._native_pending += collapsed + "\n"
        if self.thinking_expanded:
            self.expanded_transcript.append(
                ("\n" if self.expanded_transcript.partial else "") + expanded + "\n"
            )
            if self.expanded_transcript.position is not None:
                self._unseen_outputs += 1
        self.app.invalidate()

    def _rebuild_expanded_transcript(self) -> None:
        lines = [self._thinking_blocks.get(line, line) for line in self.transcript.lines]
        partial = self._thinking_blocks.get(self.transcript.partial, self.transcript.partial)
        text = "\n".join(lines)
        if partial:
            text += ("\n" if text else "") + partial
        self.expanded_transcript.replace(text)

    def submit(self, kind: InputKind = "submit") -> None:
        text = self.editor.text
        if self._prompt_future is not None:
            if not self._prompt_future.done():
                self._prompt_future.set_result(text.strip())
            self.editor.buffer.reset()
            return
        if not text.strip():
            return
        # Enqueue synchronously, before clearing the editor or yielding to a task.
        self.events.put_nowait(InputEvent(kind, text))
        self.editor.buffer.append_to_history()
        self.editor.buffer.reset()

    def _collect_output(self) -> bool:
        text = self.stream.drain().replace("\r\n", "\n").replace("\r", "\n")
        if not text:
            return False
        self.transcript.append(text)
        if self.thinking_expanded:
            self.expanded_transcript.append(text)
        self._native_pending += text
        if len(self._native_pending) > _MAX_PENDING_OUTPUT:
            self._native_pending = (
                "\n[输出过快，部分终端预览已省略；完整工具记录见 transcript]\n"
                + self._native_pending[-_MAX_PENDING_OUTPUT:]
            )
        if self.reviewing or (
            self.thinking_expanded and self.expanded_transcript.position is not None
        ):
            self._unseen_outputs += 1
        return True

    def _print_native(self, text: str, consumed: int | None = None) -> None:
        # Only styling survives ANSI parsing; terminal control sequences never
        # reach the real output. Use Application's Output, not redirected stdout.
        # The shortcuts helper schedules run_in_terminal even with an explicit
        # Output. Call the synchronous renderer to keep raw input attached.
        print_formatted_text(self.app.output, ANSI(_CONTROL.sub("", text)), self.app.style)
        self._native_pending = self._native_pending[len(text) if consumed is None else consumed:]

    def _print_above_editor(self, text: str, consumed: int) -> None:
        # A synchronous repaint transaction on Application's own event loop.
        # run_in_terminal switches to cooked mode, which can turn an Enter into
        # Ctrl+J (or echo pasted input) during output. Never detach or change stdin.
        self.app.renderer.erase()
        try:
            self._print_native(text, consumed)
        finally:
            self.app.renderer.request_absolute_cursor_position()
            self.app._redraw()

    async def _flush_output(self, *, final: bool = False) -> None:
        async with self._output_lock:
            self._collect_output()
            # Keep incomplete writes in the small live-preview row. Committed
            # lines go into the terminal's own scrollback, above the same editor.
            while self._native_pending:
                end = self._native_pending.rfind("\n", 0, _OUTPUT_BATCH) + 1
                if not end:
                    if len(self._native_pending) < 8192 and not final:
                        break
                    end = min(8192, len(self._native_pending))
                text = self._native_pending[:end]
                if not text.endswith("\n"):
                    text += "\n"
                self._print_above_editor(text, end)
                if not final:
                    break
                await asyncio.sleep(0)

    async def _refresh(self) -> None:
        previous = None
        while True:
            size = self.app.output.get_size()
            self.console.width = max(1, size.columns)
            await self._flush_output()
            current = (size, self.status(), self.pending(), self._partial_output(), self._unseen_outputs)
            if current != previous:
                self.app.invalidate()
                previous = current
            await asyncio.sleep(0.1)

    def _cancel_worker(self) -> None:
        if self._worker is not None and not self._worker.cancelling():
            self._worker.cancel()

    async def run(self, worker: Callable[[], Awaitable[int]]) -> int:
        global _STDERR_SINK

        async def drive() -> None:
            result, error = 130, None
            try:
                result = await worker()
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                error = exc
            try:
                await self._flush_output(final=True)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                error = error or exc
            finally:
                if self.app.is_running and not self.app.is_done:
                    if error is not None:
                        self.app.exit(exception=error)
                    else:
                        self.app.exit(result=result)

        def start() -> None:
            self.app.create_background_task(self._refresh())
            self._worker = self.app.create_background_task(drive())

        # Construct Application before redirecting: its Output keeps the real tty.
        # Only replace our stderr handler; leave user-added/file sinks untouched.
        with contextlib.suppress(ValueError):
            logger.remove(_STDERR_SINK)
        sink = logger.add(self.stream, level="INFO")
        loop = asyncio.get_running_loop()
        installed_signals = []
        for name in ("SIGTERM", "SIGHUP"):
            signum = getattr(signal, name, None)
            if signum is not None and signal.getsignal(signum) == signal.SIG_DFL:
                try:
                    loop.add_signal_handler(signum, self._cancel_worker)
                except (NotImplementedError, RuntimeError, ValueError):
                    continue
                installed_signals.append(signum)
        try:
            with contextlib.redirect_stdout(self.stream), contextlib.redirect_stderr(self.stream):
                return await self.app.run_async(pre_run=start, set_exception_handler=False)
        finally:
            for signum in installed_signals:
                loop.remove_signal_handler(signum)
                signal.signal(signum, signal.SIG_DFL)
            logger.remove(sink)
            _STDERR_SINK = logger.add(sys.stderr, level="INFO")
            self._collect_output()
            if self._native_pending:
                self._print_native(self._native_pending + ("" if self._native_pending.endswith("\n") else "\n"))


def interactive_terminal_available() -> bool:
    """Use the persistent editor only with an interactive, capable terminal."""
    import os

    return sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
