"""Lifecycle regressions: a task cannot own, cancel or discard the input editor."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from prompt_toolkit.input import DummyInput
from prompt_toolkit.output import DummyOutput

from sn_agent.console import ConsoleHook
from sn_agent.interactive import GuidanceInbox, InteractiveController
from sn_agent.terminal_ui import InputEvent, TerminalUI


async def until(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0.001)


def result(reason="completed", error=None):
    return SimpleNamespace(
        final_content="done", stop_reason=reason, error=error, steps=1, task_outcome="unverified",
    )


def build(session, **kwargs):
    ui = TerminalUI(input=DummyInput(), output=DummyOutput())
    hook = ConsoleHook(ui.console, managed_terminal=True)
    return ui, InteractiveController(ui, session, hook, **kwargs)


def test_idle_status_is_truthful_and_still_shows_contract_observations():
    ui, controller = build(SimpleNamespace(contract_status_line=lambda: "exp 未测"))
    assert ui.status() == "空闲 · exp 未测"
    assert "思考中" not in ui._footer() and "00:00" not in ui._footer()
    controller.queue_paused = True
    assert ui.status() == "已暂停（/continue 处理队列） · exp 未测"


@pytest.mark.asyncio
async def test_guidance_inbox_respects_runner_drain_limit_and_requires_request_receipt():
    inbox = GuidanceInbox()
    inbox.submit("first")
    inbox.submit("second")
    assert await inbox.drain(limit=1) == [{"role": "user", "content": "first"}]
    assert await inbox.drain(limit=1) == [{"role": "user", "content": "second"}]
    assert await inbox.drain() == []
    assert len(inbox.items) == 2
    inbox.acknowledge([{"role": "user", "content": "first"}], 1)
    assert [item.text for item in inbox.items] == ["second"]
    inbox.release()
    assert await inbox.drain() == [{"role": "user", "content": "second"}]


@pytest.mark.asyncio
async def test_submission_survives_simultaneous_turn_completion():
    calls = []

    class Session:
        async def send(self, text, **kwargs):
            calls.append(text)
            if len(calls) == 1:
                ui.events.put_nowait(InputEvent("submit", "收尾时提交的消息"))
            return result()

    ui, controller = build(Session(), exit_when_idle=True)
    assert await asyncio.wait_for(controller.run("执行任务"), 2) == 0
    assert calls == ["执行任务", "收尾时提交的消息"]


@pytest.mark.asyncio
async def test_draft_survives_active_to_idle_and_postprocessing():
    finished = asyncio.Event()
    postprocess = asyncio.Event()

    class Session:
        async def send(self, text, **kwargs):
            await finished.wait()
            return result()

    async def after_turn(*args):
        await postprocess.wait()

    ui, controller = build(Session(), after_turn=after_turn, exit_when_idle=True)
    running = asyncio.create_task(controller.run("执行任务"))
    await until(lambda: controller.active is not None)
    ui.editor.text = "未发送的中文草稿"
    ui.editor.buffer.cursor_position = 3
    finished.set()
    await until(lambda: controller.phase.startswith("收尾中"))
    assert ui.draft == "未发送的中文草稿"
    postprocess.set()
    await until(lambda: controller.active is None)
    assert ui.draft == "未发送的中文草稿"
    assert ui.editor.buffer.cursor_position == 3
    assert not running.done()  # A one-shot command must not discard a draft on exit.
    ui.events.put_nowait(InputEvent("exit"))
    await asyncio.wait_for(running, 2)


@pytest.mark.asyncio
async def test_running_turn_accepts_guidance_once_and_distinguishes_delivery():
    ready = asyncio.Event()
    received = []

    class Session:
        async def send(self, text, *, injection_callback, steering_callback, model_input_callback):
            assert injection_callback == steering_callback
            await ready.wait()
            received.extend(await steering_callback(limit=4))
            assert len(controller.inbox.items) == 1
            model_input_callback(received, 2)
            assert not controller.inbox.items
            assert await injection_callback() == []
            return result()

    ui, controller = build(Session(), exit_when_idle=True)
    running = asyncio.create_task(controller.run("执行任务"))
    ui.events.put_nowait(InputEvent("submit", "改走稳定路线"))
    await until(lambda: len(controller.inbox.items) == 1)
    ready.set()
    await asyncio.wait_for(running, 2)
    assert received == [{"role": "user", "content": "改走稳定路线"}]
    assert "已纳入第 2 轮请求" in ui.stream.drain()


@pytest.mark.asyncio
async def test_follow_up_waits_until_task_and_postprocessing_finish():
    finish = asyncio.Event()
    finish_post = asyncio.Event()
    calls = []

    class Session:
        async def send(self, text, *, injection_callback, **kwargs):
            calls.append(text)
            if len(calls) == 1:
                await finish.wait()
                assert await injection_callback() == []
            return result()

    async def after_turn(*args):
        await finish_post.wait()

    ui, controller = build(Session(), after_turn=after_turn, exit_when_idle=True)
    running = asyncio.create_task(controller.run("第一项"))
    ui.events.put_nowait(InputEvent("follow_up", "第二项"))
    await until(lambda: bool(controller.inbox.items))
    finish.set()
    await until(lambda: controller.phase.startswith("收尾中"))
    assert calls == ["第一项"]
    finish_post.set()
    await asyncio.wait_for(running, 2)
    assert calls == ["第一项", "第二项"]


@pytest.mark.asyncio
async def test_stop_releases_claimed_but_unsent_guidance_and_keeps_draft(tmp_path):
    claimed = asyncio.Event()
    read = asyncio.Event()

    class Session:
        run_dir = tmp_path

        async def send(self, text, *, steering_callback, **kwargs):
            await read.wait()
            assert await steering_callback()
            claimed.set()
            await asyncio.Event().wait()

    ui, controller = build(Session())
    running = asyncio.create_task(controller.run("执行任务"))
    ui.events.put_nowait(InputEvent("submit", "尚未纳入模型请求"))
    await until(lambda: bool(controller.inbox.items))
    ui.editor.text = "继续编辑的草稿"
    read.set()
    await claimed.wait()
    ui.events.put_nowait(InputEvent("stop"))
    await until(lambda: controller.active is None)
    assert controller.queue_paused
    assert not controller.inbox.items[0].claimed
    assert ui.draft == "继续编辑的草稿"
    ui.events.put_nowait(InputEvent("exit"))
    await asyncio.wait_for(running, 2)
    saved = tmp_path / "terminal-input.json"
    payload = json.loads(saved.read_text())
    assert payload["draft"] == ui.draft
    assert payload["pending"][0]["text"] == "尚未纳入模型请求"
    assert saved.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("reason", ["max_iterations", "token_budget_exhausted", "provider_quota_exhausted"])
@pytest.mark.asyncio
async def test_queue_cannot_restart_a_budget_or_quota_stop(reason):
    finish = asyncio.Event()
    calls = []

    class Session:
        async def send(self, text, **kwargs):
            calls.append(text)
            await finish.wait()
            return result(reason)

    ui, controller = build(Session(), exit_when_idle=True, continuation=lambda _: "自动续跑")
    running = asyncio.create_task(controller.run("执行任务"))
    ui.events.put_nowait(InputEvent("follow_up", "后续任务"))
    await until(lambda: bool(controller.inbox.items))
    finish.set()
    await until(lambda: controller.active is None)
    assert calls == ["执行任务"] and controller.queue_paused
    assert not running.done()
    ui.events.put_nowait(InputEvent("exit"))
    await asyncio.wait_for(running, 2)


@pytest.mark.asyncio
async def test_read_only_command_works_during_execution_and_new_rebinds_status():
    finish = asyncio.Event()
    commands = []
    new = SimpleNamespace(contract_status_line=lambda: "new-status")

    class Session:
        def contract_status_line(self):
            return "old-status"

        async def send(self, text, **kwargs):
            await finish.wait()
            return result()

    async def command(text, session):
        commands.append(text)
        return False, new if text == "/new" else session

    ui, controller = build(Session(), command=command)
    running = asyncio.create_task(controller.run("执行任务"))
    ui.events.put_nowait(InputEvent("submit", "/plan"))
    await until(lambda: commands == ["/plan"])
    assert "old-status" in controller.status()
    finish.set()
    await until(lambda: controller.active is None)
    ui.events.put_nowait(InputEvent("submit", "/new"))
    await until(lambda: controller.session is new)
    assert "new-status" in controller.status() and "old-status" not in controller.status()
    ui.events.put_nowait(InputEvent("exit"))
    await asyncio.wait_for(running, 2)


def test_restored_inputs_are_paused_and_can_be_edited(tmp_path):
    (tmp_path / "terminal-input.json").write_text(json.dumps({
        "draft": "草稿", "pending": [{"text": "排队", "mode": "steer"}],
    }))
    ui, controller = build(SimpleNamespace(run_dir=tmp_path))
    controller.restore_inputs()
    assert controller.queue_paused and ui.draft == "草稿"
    ui.restore_draft(controller.inbox.restore())
    assert ui.draft == "排队\n\n草稿" and not controller.inbox.items


@pytest.mark.asyncio
async def test_new_task_does_not_consume_guidance_paused_by_previous_stop():
    calls, received = [], []

    class Session:
        async def send(self, text, *, steering_callback, **kwargs):
            calls.append(text)
            if len(calls) == 1:
                await asyncio.Event().wait()
            received.extend(await steering_callback())
            return result()

    ui, controller = build(Session())
    running = asyncio.create_task(controller.run("旧任务"))
    try:
        await until(lambda: len(calls) == 1)
        ui.events.put_nowait(InputEvent("submit", "仅针对旧任务的引导"))
        await until(lambda: bool(controller.inbox.items))
        ui.events.put_nowait(InputEvent("stop"))
        await until(lambda: controller.active is None)
        ui.events.put_nowait(InputEvent("submit", "独立的新任务"))
        await until(lambda: len(calls) == 2 and controller.active is None)
        assert received == []
        assert [item.text for item in controller.inbox.items] == ["仅针对旧任务的引导"]
        assert controller.queue_paused
    finally:
        ui.events.put_nowait(InputEvent("exit"))
        await asyncio.wait_for(running, 2)


@pytest.mark.asyncio
async def test_unconsumed_guidance_becomes_ordered_follow_ups_not_new_task_guidance():
    finish = asyncio.Event()
    calls, received = [], []

    class Session:
        async def send(self, text, *, steering_callback, **kwargs):
            calls.append(text)
            if len(calls) == 1:
                await finish.wait()
            else:
                received.extend(await steering_callback())
            return result()

    ui, controller = build(Session(), exit_when_idle=True)
    running = asyncio.create_task(controller.run("第一项"))
    ui.events.put_nowait(InputEvent("submit", "第二项"))
    ui.events.put_nowait(InputEvent("submit", "第三项"))
    await until(lambda: len(controller.inbox.items) == 2)
    finish.set()
    await asyncio.wait_for(running, 2)
    assert calls == ["第一项", "第二项", "第三项"]
    assert received == []
