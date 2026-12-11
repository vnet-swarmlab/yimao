"""REPL 斜杠命令测试（handle_slash 纯分发，session 用轻量替身）。"""

from __future__ import annotations

import asyncio
import threading
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from sn_agent.config.schema import Config
from sn_agent.repl import _run_auto_cycle_cancellable, handle_slash
from sn_agent.tools.implementations.task_plan import TaskPlanTool


def _console() -> tuple[Console, StringIO]:
    buf = StringIO()
    return Console(file=buf, width=200, force_terminal=False), buf


def _fake_session(*, plan_tool=None, wm="当前记忆内容") -> SimpleNamespace:
    closed = {"v": False}
    async def close():
        closed["v"] = True

    return SimpleNamespace(
        session_id="fake-1",
        run_dir=Path("/tmp/fake"),
        working_memory=wm,
        config=SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(model="m/x"))),
        find_tool=lambda name: plan_tool if name == "task_plan" else None,
        close=close,
        _closed=closed,
    )


@pytest.mark.asyncio
async def test_slash_exit_and_quit():
    console, _ = _console()
    session = _fake_session()
    for cmd in ("/exit", "/quit", "/EXIT"):
        should_exit, same = await handle_slash(cmd, session, console)
        assert should_exit and same is session


@pytest.mark.asyncio
async def test_slash_help_mentions_thinking_shortcut():
    console, buf = _console()
    await handle_slash("/help", _fake_session(), console)
    assert "Ctrl+T" in buf.getvalue() and "所有 Thinking" in buf.getvalue()


@pytest.mark.asyncio
async def test_slash_memory():
    console, buf = _console()
    should_exit, _ = await handle_slash("/memory", _fake_session(), console)
    assert not should_exit
    out = buf.getvalue()
    assert "Working Memory" in out and "当前记忆内容" in out


@pytest.mark.asyncio
async def test_slash_plan_empty_and_filled():
    console, buf = _console()
    await handle_slash("/plan", _fake_session(plan_tool=TaskPlanTool()), console)
    assert "暂无计划" in buf.getvalue()

    tool = TaskPlanTool()
    await tool.execute(steps=[
        {"step": "第一步", "status": "completed", "evidence": "已看到结果"},
        {"step": "第二步", "status": "in_progress"},
    ])
    console2, buf2 = _console()
    await handle_slash("/plan", _fake_session(plan_tool=tool), console2)
    out = buf2.getvalue()
    assert "[completed] 第一步" in out and "[in_progress] 第二步" in out


@pytest.mark.asyncio
async def test_slash_session_info():
    console, buf = _console()
    await handle_slash("/session", _fake_session(), console)
    out = buf.getvalue()
    assert "fake-1" in out and "m/x" in out


@pytest.mark.asyncio
async def test_slash_new_replaces_session():
    console, buf = _console()
    old = _fake_session()
    new = _fake_session()
    new.session_id = "fake-2"

    async def make_session():
        return new

    should_exit, current = await handle_slash("/new", old, console, make_session=make_session)
    assert not should_exit
    assert current is new
    assert old._closed["v"] is True
    assert "fake-2" in buf.getvalue()


@pytest.mark.asyncio
async def test_slash_unknown():
    console, buf = _console()
    should_exit, _ = await handle_slash("/nope", _fake_session(), console)
    assert not should_exit
    assert "未知命令" in buf.getvalue()


def test_toolbar_shows_run_status_and_elapsed():
    """P3⑩ 固定底栏：运行中展示 step/动作/已用时；空闲为静态提示。"""
    import time
    from types import SimpleNamespace

    from prompt_toolkit.formatted_text import to_formatted_text

    from sn_agent.repl import _toolbar

    hook = SimpleNamespace(status_summary=lambda: "step 3 · Ran echo hi")
    started = time.monotonic() - 65  # 1 分 5 秒前
    text = "".join(t for _, t in to_formatted_text(_toolbar(True, hook, started)))
    assert "运行中" in text
    assert "step 3 · Ran echo hi" in text
    assert "01:05" in text or "01:06" in text
    assert "/stop" in text

    idle = "".join(t for _, t in to_formatted_text(_toolbar(False)))
    assert "Enter 发送任务" in idle


@pytest.mark.asyncio
async def test_auto_cycle_worker_receives_cancellation(monkeypatch):
    started = threading.Event()
    stopped = threading.Event()

    def fake_auto_cycle(data_dir, config, *, cancel_event):
        started.set()
        cancel_event.wait(2)
        if cancel_event.is_set():
            stopped.set()

    monkeypatch.setattr("sn_agent.repl.auto_cycle_if_due", fake_auto_cycle)
    task = asyncio.create_task(_run_auto_cycle_cancellable("data", Config()))
    while not started.is_set():
        await asyncio.sleep(0.01)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(stopped.wait, 1)
