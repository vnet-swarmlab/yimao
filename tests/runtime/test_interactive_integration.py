"""Real session/runner integration using a faux provider and an in-memory terminal."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output import DummyOutput

from sn_agent.config.schema import Config
from sn_agent.interactive import InteractiveController
from sn_agent.repl import _interactive_async, _off_loop
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.terminal_ui import InputEvent, TerminalUI


async def until(predicate):
    async with asyncio.timeout(4):
        while not predicate():
            await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_persistent_ui_steers_real_session_and_keeps_draft_through_finish(tmp_path, monkeypatch):
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    ready, respond, post = asyncio.Event(), asyncio.Event(), asyncio.Event()
    requests, goal_calls, results = [], [], []
    provider = MagicMock()

    async def chat_with_retry(*, messages, **kwargs):
        requests.append(messages)
        if len(requests) == 1:
            ready.set()
            await respond.wait()
            return LLMResponse(
                content='```json\n{"working_memory":"检查目录","reasoning":"检查"}\n```',
                tool_calls=[ToolCallRequest(id="one", name="list_dir", arguments={"path": "."})],
            )
        return LLMResponse(content="", tool_calls=[ToolCallRequest(
            id="report", name="handoff_to_goal", arguments={"report": "检查完毕，已读取目录内容"},
        )])

    async def chat_stream_with_retry(messages, **kwargs):
        caller = kwargs.get("caller")
        goal_calls.append(caller)
        if caller == "goal_initial_planner":
            payload = {"planning_summary": "核验目录", "subgoals": ["读取当前目录"]}
        elif caller == "goal_progress_reply":
            payload = {"mode": "silent", "message": ""}
        else:
            assert caller == "goal_reflection"
            payload = {"mode": "reflect", "outcome": "root_completed",
                       "current_goal_status": "satisfied", "reflection": "检查完毕"}
        return LLMResponse(content=json.dumps(payload, ensure_ascii=False))

    provider.chat_with_retry = chat_with_retry
    provider.chat_stream_with_retry = chat_stream_with_retry
    provider.aclose = AsyncMock()
    monkeypatch.setattr("sn_agent.runtime.providers.factory.make_provider", lambda config: provider)
    monkeypatch.setattr("sn_agent.runtime.goal_dashboard.GoalDashboard.start", lambda self: "disabled")

    async def after_turn(result, *args):
        results.append(result)
        post.set()

    monkeypatch.setattr("sn_agent.repl._finish_turn", after_turn)
    with create_pipe_input() as pipe:
        ui = TerminalUI(input=pipe, output=DummyOutput())
        running = asyncio.create_task(_interactive_async(
            config, session_id="terminal-integration", initial="检查当前目录", ui=ui,
        ))
        try:
            await asyncio.wait_for(ready.wait(), 4)
            pipe.send_text("完成后简短汇报\r继续编辑的草稿")
            await until(lambda: "完成后简短汇报" in ui.pending())
            respond.set()
            await asyncio.wait_for(post.wait(), 4)
            await until(lambda: ui.status().startswith("空闲"))
            assert ui.draft == "继续编辑的草稿"
            assert not ui.pending()
            assert any("完成后简短汇报" in str(message.get("content")) for message in requests[-1])
        finally:
            ui.events.put_nowait(InputEvent("exit"))
            await asyncio.wait_for(running, 4)
        saved = tmp_path / "data" / "runs" / "terminal-integration" / "terminal-input.json"
        assert json.loads(saved.read_text())["draft"] == "继续编辑的草稿"
        assert any("已纳入第" in line for line in ui.transcript.lines)
        assert results[0].stop_reason == "goal_completed"
        assert goal_calls[0] == "goal_initial_planner"
        assert "goal_reflection" in goal_calls
        assert json.loads((saved.parent / "session.json").read_text())["goal_handoff"] is True


@pytest.mark.asyncio
async def test_stop_during_disk_postprocess_waits_for_writer_without_freezing_input(tmp_path):
    from sn_agent.console import ConsoleHook

    started, finish = threading.Event(), threading.Event()

    def disk_work():
        started.set()
        assert finish.wait(3)

    async def after_turn(*args):
        await _off_loop(disk_work)

    class Session:
        run_dir = tmp_path

        async def send(self, *args, **kwargs):
            return SimpleNamespace(stop_reason="completed", error=None)

    with create_pipe_input() as pipe:
        ui = TerminalUI(input=pipe, output=DummyOutput())
        controller = InteractiveController(
            ui, Session(), ConsoleHook(ui.console, managed_terminal=True), after_turn=after_turn,
        )
        running = asyncio.create_task(ui.run(lambda: controller.run("task")))
        try:
            await until(started.is_set)
            pipe.send_text("\x03仍可编辑")
            await until(lambda: ui.draft == "仍可编辑" and controller.phase == "停止中")
            assert controller.phase == "停止中"
            assert controller.active is not None and not controller.active.done()
            finish.set()
            await until(lambda: controller.active is None)
            assert controller.queue_paused and ui.draft == "仍可编辑"
        finally:
            finish.set()
            ui.events.put_nowait(InputEvent("exit"))
            await asyncio.wait_for(running, 4)


@pytest.mark.asyncio
async def test_ui_restores_stdio_after_worker_exception():
    import sys

    stdout, stderr = sys.stdout, sys.stderr

    async def failure():
        raise ValueError("fake startup failure")

    with create_pipe_input() as pipe:
        ui = TerminalUI(input=pipe, output=DummyOutput())
        with pytest.raises(ValueError, match="fake startup failure"):
            await ui.run(failure)
    assert sys.stdout is stdout and sys.stderr is stderr


@pytest.mark.asyncio
async def test_input_during_session_close_is_saved(tmp_path, monkeypatch):
    closing, release = asyncio.Event(), asyncio.Event()

    async def close():
        closing.set()
        await release.wait()

    async def create(**kwargs):
        return SimpleNamespace(
            config=Config(), session_id="closing", run_dir=tmp_path,
            close=close, contract_status_line=lambda: "",
        )

    monkeypatch.setattr("sn_agent.repl.AgentSession.create", create)
    with create_pipe_input() as pipe:
        ui = TerminalUI(input=pipe, output=DummyOutput())
        running = asyncio.create_task(_interactive_async(Config(), ui=ui))
        try:
            await until(lambda: ui.status().startswith("空闲"))
            ui.events.put_nowait(InputEvent("exit"))
            await asyncio.wait_for(closing.wait(), 2)
            pipe.send_text("退出时递交的消息\r退出时编辑的草稿")
            await until(lambda: ui.draft == "退出时编辑的草稿")
        finally:
            release.set()
            await asyncio.wait_for(running, 2)
    saved = json.loads((tmp_path / "terminal-input.json").read_text())
    assert saved["draft"] == "退出时编辑的草稿"
    assert saved["pending"] == [{"text": "退出时递交的消息", "mode": "follow_up"}]


