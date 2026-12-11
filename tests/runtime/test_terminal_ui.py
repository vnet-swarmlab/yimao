"""Exercise actual prompt_toolkit parsing/rendering without a model or network."""

import asyncio
import sys
from contextlib import asynccontextmanager

import pytest
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput

from sn_agent.console import ConsoleHook
from sn_agent.runtime.hook import AgentHookContext
from sn_agent.terminal_ui import (
    CommandPaletteItem,
    InputEvent,
    OutputBuffer,
    TerminalUI,
    TranscriptControl,
)


async def until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.005)


class SizedOutput(DummyOutput):
    def __init__(self):
        self.size = Size(rows=24, columns=80)
        self.entered = self.left = False
        self.mouse_enabled = False
        self.writes = []

    def write(self, text):
        self.writes.append(text)

    def write_raw(self, text):
        self.writes.append(text)

    def enable_mouse_support(self):
        self.mouse_enabled = True

    def get_size(self):
        return self.size

    def enter_alternate_screen(self):
        self.entered = True

    def quit_alternate_screen(self):
        self.left = True


@asynccontextmanager
async def terminal():
    with create_pipe_input() as pipe:
        output = SizedOutput()
        ui = TerminalUI(input=pipe, output=output)
        received = []

        async def worker():
            while True:
                event = await ui.events.get()
                if event.kind == "exit":
                    return 0
                received.append(event)

        running = asyncio.create_task(ui.run(worker))
        await until(lambda: ui.app.is_running)
        try:
            yield ui, pipe, received, output
        finally:
            ui.events.put_nowait(InputEvent("exit"))
            await asyncio.wait_for(running, 3)
            assert not output.entered and not output.left
            assert not output.mouse_enabled


@pytest.mark.asyncio
async def test_utf8_and_three_chunk_cpr_never_leak_into_editor():
    async with terminal() as (ui, pipe, received, _):
        for chunk in (b"\x1b", b"[47", b";10R"):
            pipe.send_bytes(chunk)
            await asyncio.sleep(0.01)
        for byte in "继续工作".encode():
            pipe.send_bytes(bytes([byte]))
            await asyncio.sleep(0.005)
        await until(lambda: ui.draft == "继续工作")
        pipe.send_text("\r")
        await until(lambda: len(received) == 1)
        assert received == [InputEvent("submit", "继续工作")]


@pytest.mark.asyncio
async def test_secret_wizard_input_is_masked_and_never_enters_command_history():
    async with terminal() as (ui, pipe, received, output):
        question = asyncio.create_task(ui.ask_input("API key › ", secret=True))
        await until(lambda: ui._prompt_future is not None)  # noqa: SLF001
        pipe.send_text("private-key-123")
        await until(lambda: ui.editor.text == "private-key-123")
        assert ui.draft == ""
        ui.app.invalidate()
        await asyncio.sleep(0.05)
        assert "private-key-123" not in "".join(output.writes)
        pipe.send_text("\r")
        assert await asyncio.wait_for(question, 3) == "private-key-123"
        assert received == []
        assert "private-key-123" not in list(ui.editor.buffer.history.get_strings())


@pytest.mark.asyncio
async def test_split_bracketed_paste_is_editable_not_auto_submitted():
    async with terminal() as (ui, pipe, received, _):
        for chunk in ("\x1b[20", "0~第一行\n第二行\n第三行\x1b[20", "1~"):
            pipe.send_text(chunk)
            await asyncio.sleep(0.01)
        await until(lambda: ui.draft == "第一行\n第二行\n第三行")
        assert received == []
        pipe.send_text("\r")
        await until(lambda: bool(received))
        assert received == [InputEvent("submit", "第一行\n第二行\n第三行")]


@pytest.mark.asyncio
async def test_editor_stays_compact_through_native_output_and_resize():
    async with terminal() as (ui, pipe, received, output):
        pipe.send_text("输入到一半")
        await until(lambda: ui.draft == "输入到一半")
        cursor = ui.editor.buffer.cursor_position
        for phase in ("运行中", "收尾中", "空闲"):
            ui.status = lambda phase=phase: phase
            for index in range(150):
                ui.console.print(f"{phase} output {index}")
            print("background stdout")
            print("background stderr", file=sys.stderr)
            await until(lambda: "background stderr" in ui.transcript.lines)
            output.size = Size(rows=30, columns=100)
            ui.app.invalidate()
            await until(lambda: ui.app.renderer._last_screen.height == 30)
            screen = ui.app.renderer._last_screen
            position = screen.get_cursor_position(ui.editor.window)
            assert position.y == 1  # Separator + one-line editor, no full-screen spacer.
            assert ui.draft == "输入到一半" and ui.editor.buffer.cursor_position == cursor
        assert "background stdout" in "".join(output.writes)
        assert "background stderr" in "".join(output.writes)
        assert received == []


@pytest.mark.asyncio
async def test_follow_up_newline_and_stop_do_not_reset_editor():
    async with terminal() as (ui, pipe, received, _):
        pipe.send_text("第一行\x0a第二行")  # Ctrl+J
        await until(lambda: ui.draft == "第一行\n第二行")
        pipe.send_text("\x1b\r")  # Alt+Enter
        await until(lambda: bool(received))
        assert received == [InputEvent("follow_up", "第一行\n第二行")]
        pipe.send_text("保留草稿\x03")
        await until(lambda: len(received) == 2)
        assert received[-1] == InputEvent("stop")
        assert ui.draft == "保留草稿"


@pytest.mark.asyncio
async def test_slash_palette_sends_selected_base_command_directly():
    async with terminal() as (ui, pipe, received, _):
        ui.command_palette_items = lambda: [
            CommandPaletteItem("/task-memory open", "open"),
            CommandPaletteItem(
                "/task-memory <scope_id>", "scope", action="scope"
            ),
            CommandPaletteItem("/task-memory status", "status"),
            CommandPaletteItem("/task-memory close", "close"),
        ]

        pipe.send_text("/")
        await until(lambda: ui._palette_mode == "base")
        assert len(ui._current_palette_items()) == 4
        assert received == []

        pipe.send_text("\r")
        await until(lambda: bool(received))
        assert received == [InputEvent("submit", "/task-memory open")]
        assert ui.draft == ""
        assert ui._palette_mode is None


@pytest.mark.asyncio
async def test_scope_palette_is_second_level_and_enter_sends_concrete_scope():
    async with terminal() as (ui, pipe, received, _):
        ui.command_palette_items = lambda: [
            CommandPaletteItem("/task-memory open", "open"),
            CommandPaletteItem(
                "/task-memory <scope_id>", "scope", action="scope"
            ),
            CommandPaletteItem("/task-memory status", "status"),
            CommandPaletteItem("/task-memory close", "close"),
        ]
        ui.scope_palette_items = lambda: [
            CommandPaletteItem("/task-memory scope-one", "领域一"),
            CommandPaletteItem("/task-memory scope-two", "领域二"),
        ]

        pipe.send_text("/")
        await until(lambda: ui._palette_mode == "base")
        pipe.send_text("\x1b[B\r")  # Down to <scope_id>, then enter.
        await until(lambda: ui._palette_mode == "scope")
        assert received == []
        assert ui.draft == "/"
        assert "领域一" in "".join(text for _, text in ui._palette_fragments())

        pipe.send_text("\x1b[B\r")
        await until(lambda: bool(received))
        assert received == [InputEvent("submit", "/task-memory scope-two")]
        assert ui.draft == ""


@pytest.mark.asyncio
async def test_palette_escape_closes_without_inserting_or_sending_selection():
    async with terminal() as (ui, pipe, received, _):
        ui.command_palette_items = lambda: [
            CommandPaletteItem("/task-memory open", "open"),
        ]

        pipe.send_text("/")
        await until(lambda: ui._palette_mode == "base")
        pipe.send_text("\x1b")
        await until(lambda: ui._palette_mode is None)
        assert received == []
        assert ui.draft == "/"

        await asyncio.sleep(0.05)
        assert ui._palette_mode is None
        pipe.send_text("h")
        await until(lambda: ui.draft == "/h")
        pipe.send_text("elp\r")
        await until(lambda: bool(received))
        assert received == [InputEvent("submit", "/help")]


@pytest.mark.asyncio
async def test_palette_skips_disabled_items_and_empty_scope_list_never_submits():
    async with terminal() as (ui, pipe, received, _):
        ui.command_palette_items = lambda: [
            CommandPaletteItem(
                "/task-memory open", "open", False, "disabled"
            ),
            CommandPaletteItem(
                "/task-memory <scope_id>", "scope", action="scope"
            ),
            CommandPaletteItem("/task-memory status", "status"),
            CommandPaletteItem(
                "/task-memory close", "close", False, "disabled"
            ),
        ]
        ui.scope_palette_items = lambda: []

        pipe.send_text("/")
        await until(lambda: ui._palette_mode == "base")
        assert ui._palette_selection == 1  # Disabled open was skipped.
        pipe.send_text("\r")
        await until(lambda: ui._palette_mode == "scope")
        assert "没有可用" in "".join(
            text for _, text in ui._palette_fragments()
        )

        pipe.send_text("\r")
        await asyncio.sleep(0.05)
        assert received == []
        assert ui._palette_mode == "scope"

        pipe.send_text("\x1b")
        await until(lambda: ui._palette_mode is None)
        assert received == []
        assert ui.draft == "/"


@pytest.mark.asyncio
async def test_ctrl_t_expands_all_thinking_in_transcript_order():
    async with terminal() as (ui, pipe, received, _):
        pipe.send_text("未发送草稿")
        await until(lambda: ui.draft == "未发送草稿")
        cursor = ui.editor.buffer.cursor_position
        ui.stream.write("step 1 前")  # 未换行输出也不能与 Thinking 粘成同一行。
        ui.add_thinking(1, "第一步摘要", "第一步摘要\n第一步完整内容")
        ui.console.print("step 1 后 / step 2 前")
        ui.add_thinking(2, "第二步摘要", "第二步摘要\n第二步完整内容")
        ui.console.print("step 2 后")

        pipe.send_bytes(b"\x14")  # Ctrl+T
        await until(
            lambda: ui.thinking_expanded and bool(ui.expanded_transcript.visible_rows)
        )
        rendered = "\n".join(
            "".join(text for _, text in row)
            for row in ui.expanded_transcript.visible_rows
        )
        assert "Thinking #1 · step 1" in rendered
        assert "Thinking #2 · step 2" in rendered
        assert "第一步完整内容" in rendered and "第二步完整内容" in rendered
        assert rendered.index("step 1 前") < rendered.index("第一步完整内容")
        assert rendered.index("第一步完整内容") < rendered.index("step 1 后 / step 2 前")
        assert rendered.index("step 1 后 / step 2 前") < rendered.index("第二步完整内容")
        assert rendered.index("第二步完整内容") < rendered.index("step 2 后")
        assert ui.draft == "未发送草稿"
        assert ui.editor.buffer.cursor_position == cursor

        pipe.send_bytes(b"\x14")
        await until(lambda: not ui.thinking_expanded)
        assert ui.draft == "未发送草稿"
        assert ui.editor.buffer.cursor_position == cursor
        assert received == []


@pytest.mark.asyncio
async def test_managed_console_never_reads_stdin_or_starts_live(monkeypatch):
    with create_pipe_input() as pipe:
        ui = TerminalUI(input=pipe, output=SizedOutput())
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

        def forbidden(*args, **kwargs):
            raise AssertionError("second terminal owner")

        monkeypatch.setattr("sn_agent.console.drain_pending_stdin_lines", forbidden)
        monkeypatch.setattr(ui.console, "status", forbidden)
        hook = ConsoleHook(ui.console, managed_terminal=True)
        context = AgentHookContext(iteration=0, messages=[])
        await hook.before_iteration(context)
        assert context.messages == []
        assert hook._status is None


def test_output_preview_is_bounded_and_reports_overflow():
    output = OutputBuffer(capacity=2)
    for text in ("one\n", "two\n", "three\n"):
        output.write(text)
    retained = output.drain()
    assert "省略 1 块预览" in retained and "two\nthree\n" in retained
    transcript = TranscriptControl(max_lines=2)
    transcript.append("one\ntwo\nthree\nfour")
    assert transcript.lines == ["two", "three"] and transcript.partial == "four"


@pytest.mark.parametrize("ending", ["", "\n"])
def test_giant_output_lines_are_split_without_losing_retained_order(ending):
    text = "输出" * 500_000
    transcript = TranscriptControl(max_lines=200)
    transcript.append(text + ending)
    assert max(map(len, [*transcript.lines, transcript.partial])) <= 8192
    assert "".join(transcript.lines) + transcript.partial == text


def test_transcript_cannot_emit_raw_terminal_control_sequences():
    transcript = TranscriptControl()
    transcript.append("before\x1b[31mred\x1b[0m\x01\x1b[2J\x02after\x07\n")
    fragments = transcript.create_content(80, 24).get_line(0)
    assert all("ZeroWidthEscape" not in style for style, *_ in fragments)
    rendered = "".join(text for _, text, *_ in fragments)
    assert rendered == "beforeredafter"


def visible_text(ui):
    return ["".join(text for _, text in row) for row in ui.transcript.visible_rows]


@pytest.mark.asyncio
async def test_idle_editor_has_one_line_and_expands_only_for_draft():
    async with terminal() as (ui, pipe, _, _):
        ui.status = lambda: "空闲"
        ui.console.print("Welcome")
        await until(lambda: "Welcome" in ui.transcript.lines)
        await until(lambda: ui.editor.window.render_info is not None)
        assert ui.editor.window.render_info.window_height == 1
        pipe.send_text("第一行\x0a第二行\x0a第三行")
        await until(lambda: ui.editor.window.render_info.window_height == 3)
        assert ui.draft == "第一行\n第二行\n第三行"
        ui.editor.text = "短输入"
        await until(lambda: ui.editor.window.render_info.window_height == 1)


@pytest.mark.asyncio
async def test_page_keys_scroll_history_without_moving_editor_or_following_new_output():
    async with terminal() as (ui, pipe, _, output):
        ui.console.print("\n".join(f"row {n:03d}" for n in range(100)))
        pipe.send_text("未发送草稿")
        await until(lambda: len(ui.transcript.lines) == 100 and ui.draft == "未发送草稿")
        cursor = ui.editor.buffer.cursor_position
        pipe.send_text("\x1b[5~")  # PgUp
        await until(lambda: ui.reviewing and bool(ui.transcript.visible_rows))
        first_page = visible_text(ui)
        first_position = ui.transcript.position
        assert first_page[0] != "row 099"
        pipe.send_text("\x1b[5~")
        await until(lambda: ui.transcript.position < first_position)
        await until(lambda: visible_text(ui) != first_page)
        frozen = visible_text(ui)
        ui.console.print("new output while reviewing")
        await until(lambda: ui._unseen_outputs > 0)
        await until(lambda: "new output while reviewing" in "".join(output.writes))
        assert visible_text(ui) == frozen
        assert ui.draft == "未发送草稿" and ui.editor.buffer.cursor_position == cursor
        pipe.send_text("\x1b[1;5F")  # Ctrl+End
        await until(lambda: not ui.reviewing)
        assert ui.transcript.position is None


def test_history_pages_by_wrapped_screen_rows_and_preserves_cjk_text():
    transcript = TranscriptControl()
    transcript.append("abcdefghij" * 20 + "\n" + "中文" * 20)
    transcript.scroll(-4, width=10, height=4)
    content = transcript.create_content(10, 4)
    assert ["".join(text for _, text in content.get_line(i)) for i in range(4)] == [
        "中文中文中", "文中文中文", "中文中文中", "文中文中文",
    ]
    transcript.scroll(-4, width=10, height=4)
    content = transcript.create_content(10, 4)
    assert ["".join(text for _, text in content.get_line(i)) for i in range(4)] == ["abcdefghij"] * 4


def test_new_output_and_retention_do_not_shift_history_anchor():
    transcript = TranscriptControl(max_lines=10)
    transcript.append("\n".join(f"row {n}" for n in range(10)) + "\n")
    transcript.scroll(-2, width=80, height=3)
    before = transcript.create_content(80, 3)
    expected = [before.get_line(i) for i in range(3)]
    transcript.append("row 10\nrow 11\n")
    after = transcript.create_content(80, 3)
    assert [after.get_line(i) for i in range(3)] == expected


@pytest.mark.asyncio
async def test_native_scrollback_keeps_output_beyond_history_preview_limit():
    async with terminal() as (ui, _, _, output):
        ui.transcript.max_lines = 5
        ui.console.print("\n".join(f"native-{n:03d}" for n in range(40)))
        await until(lambda: "native-039" in "".join(output.writes))
        printed = "".join(output.writes)
        assert "native-000" in printed and "native-039" in printed
        assert len(ui.transcript.lines) == 5


@pytest.mark.asyncio
async def test_printing_never_switches_input_to_cooked_mode(monkeypatch):
    async with terminal() as (ui, pipe, received, output):
        cooked_calls = []
        original = pipe.cooked_mode

        def cooked():
            cooked_calls.append(True)
            return original()

        monkeypatch.setattr(pipe, "cooked_mode", cooked)
        for index in range(8):
            ui.console.print(f"printing-{index}")
            await ui._flush_output()
            pipe.send_text(f"task-{index}\r")
            await until(lambda: len(received) == index + 1)
        await until(lambda: "printing-7" in "".join(output.writes))
        assert received == [InputEvent("submit", f"task-{index}") for index in range(8)]
        assert not cooked_calls


@pytest.mark.asyncio
async def test_partial_output_commits_once_on_newline_or_exit():
    async with terminal() as (ui, _, _, output):
        committed = []
        original = ui._print_native

        def record(text, consumed=None):
            committed.append(text)
            original(text, consumed)

        ui._print_native = record
        ui.stream.write("half")
        await until(lambda: ui._partial_output() == "half")
        assert not committed
        ui.stream.write(" line\n")
        await until(lambda: bool(committed))
        assert committed == ["half line\n"] and not ui._partial_output()
        ui.stream.write("last unterminated line")
    assert committed == ["half line\n", "last unterminated line\n"]
    assert "last unterminated line" in "".join(output.writes)


@pytest.mark.asyncio
async def test_history_resize_and_page_down_preserve_draft_then_return_live():
    async with terminal() as (ui, pipe, _, output):
        ui.console.print("\n".join(f"第{n:03d}行中文" * 10 for n in range(60)))
        pipe.send_text("编辑中的草稿")
        await until(lambda: len(ui.transcript.lines) >= 60 and bool(ui.draft))
        pipe.send_text("\x1b[5~")
        await until(lambda: ui.reviewing and ui.transcript.position is not None)
        anchor = ui.transcript.position
        output.size = Size(rows=12, columns=24)
        ui.app.invalidate()
        await until(lambda: ui.editor.window.render_info.window_width == 24)
        assert ui.reviewing and ui.transcript.position == anchor
        assert ui.draft == "编辑中的草稿"
        for _ in range(100):
            if not ui.reviewing:
                break
            previous = ui.transcript.position
            pipe.send_text("\x1b[6~")
            await until(lambda: not ui.reviewing or ui.transcript.position != previous)
        assert not ui.reviewing and ui.transcript.position is None
        assert ui.draft == "编辑中的草稿"
