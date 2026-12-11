"""Persistent interactive shell; task execution never owns the input editor."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
import time
from html import escape as _html_escape
from typing import Any, Awaitable, Callable

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from sn_agent.console import ConsoleHook
from sn_agent.eval.judge_runs import auto_judge_run
from sn_agent.evolver.auto_cycle import AutoCycleCancelled, auto_cycle_if_due
from sn_agent.evolver.sentinel import run_end_sentinel
from sn_agent.interactive import InteractiveController
from sn_agent.runtime.agent import AgentSession
from sn_agent.terminal_ui import (
    TerminalUI,
    interactive_terminal_available,
)

HELP_TEXT = """\
[bold]命令[/bold]
  /help          帮助（执行中可用）
  /memory        Working memory（执行中可用）
  /plan          当前计划（执行中可用）
  /session       会话信息（执行中可用）
  /new           空闲时开启新会话
  /stop          停止当前执行，保留未处理输入
  /dequeue       将未取用的排队消息取回编辑
  /continue      恢复暂停的消息队列
  /exit, /quit   保存未发送输入并退出

[bold]快捷键[/bold]
  Enter          空闲时发送任务；执行中引导当前任务
  Alt+Enter      当前任务结束后再执行
  Ctrl+J         插入换行；多行粘贴后按 Enter 才发送
  Ctrl+T         展开 / 折叠所有 Thinking
  Alt+↑          取回排队消息
  滚轮 / 触控板  原生终端滚动与选择复制
  PgUp / PgDn    键盘回看 / 向后翻页（输入草稿保留）
  Ctrl+End       退出回看，返回最新输出
  Ctrl+C         停止执行，保留草稿
  Ctrl+D         输入为空时退出

[dim]输入栏属于智能体，不直接写入工具子进程。预算/配额/错误停止后，队列不会自动续跑。[/dim]"""


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("sn-agent")
    except Exception:
        return "dev"


async def handle_slash(
    command: str,
    session: AgentSession,
    console: Console,
    *,
    make_session: Callable[[], Awaitable[AgentSession]] | None = None,
) -> tuple[bool, AgentSession]:
    """处理斜杠命令，返回 (是否退出, 当前会话)。"""
    cmd = command.strip().split()[0].lower()
    if cmd in ("/exit", "/quit"):
        return True, session
    if cmd == "/help":
        console.print(HELP_TEXT)
    elif cmd == "/memory":
        console.print(Panel(Text(session.working_memory), title="Working Memory", title_align="left"))
    elif cmd == "/plan":
        tool: Any = session.find_tool("task_plan")
        if tool is None or not getattr(tool, "steps", None):
            console.print("[dim]（暂无计划：模型尚未调用 task_plan）[/dim]")
        else:
            console.print(Panel(Text(tool._format_plan()), title="计划", title_align="left"))
    elif cmd == "/session":
        mode_hint = (
            "\nmode      action_only"
            if getattr(session, "execution_mode", "goal_action") == "action_only" else ""
        )
        console.print(Text(
            f"session   {session.session_id}\nrun_dir   {session.run_dir}\n"
            f"model     {session.config.agents.defaults.model}{mode_hint}"
        ))
    elif cmd == "/new":
        if make_session is None:
            console.print("[yellow]/new 在当前模式不可用[/yellow]")
        else:
            replacement = await make_session()
            await session.close()
            session = replacement
            console.print(f"[green]已开启新会话 {session.session_id}[/green]")
    else:
        console.print(Text(f"未知命令 {cmd}（/help 查看命令）", style="yellow"))
    return False, session


def _print_banner(console: Console, session: AgentSession) -> None:
    mode_hint = (
        " · action_only"
        if getattr(session, "execution_mode", "goal_action") == "action_only" else ""
    )
    console.print(Text(
        f"sn-agent v{_version()} · {session.config.agents.defaults.model}{mode_hint}\n"
        f"session {session.session_id} · /help 查看命令 · Ctrl+T 展开/折叠所有 Thinking"
    ))


def _toolbar(active: bool, hook: ConsoleHook | None = None, started: float | None = None) -> HTML:
    """Compact toolbar for the plain-terminal fallback."""
    if not active:
        return HTML(" Enter 发送任务  /help 命令  Ctrl+D 退出 ")
    elapsed = int(time.monotonic() - started) if started is not None else 0
    status = _html_escape(hook.status_summary() if hook else "")
    return HTML(f" 运行中 {status} {elapsed // 60:02d}:{elapsed % 60:02d} /stop 中断 ")


async def _off_loop(function: Callable, *args: Any) -> Any:
    """Keep the editor responsive, but join disk writers before reusing a session."""
    worker = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await worker
        raise


async def _run_auto_cycle_cancellable(data_dir: str, config: Any) -> str | None:
    cancel_event = threading.Event()
    worker = asyncio.create_task(asyncio.to_thread(
        auto_cycle_if_due, data_dir, config, cancel_event=cancel_event,
    ))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancel_event.set()
        with contextlib.suppress(Exception, AutoCycleCancelled):
            await worker
        raise


async def _finish_turn(result: Any, session: AgentSession, console: Console, data_dir: str | None) -> None:
    if result is None or result.steps <= 0:
        return
    evolution_cfg = getattr(session.config, "evolution", None)
    if not getattr(evolution_cfg, "enable", False):
        return
    resolved_dir = data_dir or session.config.agents.defaults.data_dir
    for function, args in (
        (auto_judge_run, (session.session_id, resolved_dir, session.config)),
        (run_end_sentinel, (session.session_id, resolved_dir, session.config)),
    ):
        note = await _off_loop(function, *args)
        if note:
            console.print(Text(str(note), style="dim"))
    if evolution_cfg.auto_cycle.enable:
        console.print("[dim]自动进化已启用：正在处理候选；Ctrl+C 请求停止。[/dim]")
        note = await _run_auto_cycle_cancellable(resolved_dir, session.config)
        if note:
            console.print(Text(note, style="dim"))


async def _interactive_async(
    config: Any,
    *,
    session_id: str | None = None,
    resume: bool = False,
    data_dir: str | None = None,
    max_steps: int | None = None,
    initial: str | None = None,
    initial_is_task: bool = False,
    exit_when_idle: bool = False,
    continuation: Callable[[Any], str | None] | None = None,
    ui: TerminalUI | None = None,
    execution_mode: str | None = None,
) -> int:
    ui = ui or TerminalUI()
    ui.initializing = True
    hook = ConsoleHook(
        ui.console, managed_terminal=True, thinking_sink=ui.add_thinking,
    )
    controller: InteractiveController | None = None

    async def create_session(*, fresh: bool = False) -> AgentSession:
        selected_mode = execution_mode or (
            getattr(controller.session, "execution_mode", None)
            if controller is not None else None
        )
        return await AgentSession.create(
            config=config, session_id=None if fresh else session_id,
            resume=False if fresh else resume, data_dir=data_dir, max_steps=max_steps,
            hook=hook, enable_goal_dashboard=True,
            execution_mode=selected_mode,
        )

    async def worker() -> int:
        nonlocal controller
        session = await create_session()
        try:
            hook.reset_status(int(getattr(session, "_session_meta", {}).get("steps", 0)))
            _print_banner(ui.console, session)

            async def command(text, current):
                return await handle_slash(
                    text, current, ui.console,
                    make_session=lambda: create_session(fresh=True),
                )

            async def after_turn(result, current):
                # Some budget/error stops bypass the final iteration hook.
                # Native scrollback retains rendered answers, so print only a
                # missing answer here, never replay it again when the UI exits.
                if result.final_content and result.final_content != hook.rendered_final_content:
                    ui.console.print(Text(result.final_content))
                ui.console.print(Text(
                    f"[session {current.session_id} | steps {result.steps} | {result.stop_reason}"
                    f" | task {result.task_outcome} | run_dir {current.run_dir}]", style="dim"
                ))
                await _finish_turn(result, current, ui.console, data_dir)

            controller = InteractiveController(
                ui, session, hook, command=command, after_turn=after_turn,
                continuation=continuation, exit_when_idle=exit_when_idle,
                initial_is_task=initial_is_task,
            )
            if resume:
                controller.restore_inputs()
            return await controller.run(initial)
        finally:
            try:
                await (controller.session if controller is not None else session).close()
            finally:
                if controller is not None:
                    controller.checkpoint_inputs()

    try:
        return await ui.run(worker)
    finally:
        # Output already lives in native scrollback; only leave the session handoff.
        if controller is not None:
            controller.checkpoint_inputs()  # Include typing during the last output flush.
            result = controller.last_result
            if result is not None:
                print(f"[session {controller.session.session_id} | {result.stop_reason}"
                      f" | task {result.task_outcome} | run_dir {controller.session.run_dir}]", file=sys.stderr)
            else:
                print(f"[session {controller.session.session_id} | run_dir {controller.session.run_dir}]", file=sys.stderr)
            if controller.saved_input_path:
                print(f"[未发送输入已保存：{controller.saved_input_path}]", file=sys.stderr)
            if controller.input_save_error:
                print(f"[输入保存失败：{controller.input_save_error}；请复制以下未发送内容]", file=sys.stderr)
                print(ui.draft, file=sys.stderr)
                for item in controller.inbox.items:
                    print(item.text, file=sys.stderr)


async def _repl_async(
    config: Any, *, session_id: str | None, resume: bool, data_dir: str | None,
    max_steps: int | None, execution_mode: str | None = None,
) -> int:
    if interactive_terminal_available():
        return await _interactive_async(
            config, session_id=session_id, resume=resume, data_dir=data_dir,
            max_steps=max_steps,
            execution_mode=execution_mode,
        )
    # No alternate screen, raw stdin reader, or spinner for pipes/dumb terminals.
    console = Console()
    hook = ConsoleHook(console, managed_terminal=True)
    prompt = PromptSession() if sys.stdin.isatty() else None

    async def make_session():
        return await AgentSession.create(
            config=config, data_dir=data_dir, max_steps=max_steps, hook=hook,
            execution_mode=execution_mode or getattr(session, "execution_mode", "goal_action"),
        )

    session = await AgentSession.create(
        config=config, session_id=session_id, resume=resume, data_dir=data_dir,
        max_steps=max_steps, hook=hook,
        execution_mode=execution_mode,
    )
    _print_banner(console, session)
    try:
        while True:
            try:
                if prompt:
                    line = await prompt.prompt_async("› ", bottom_toolbar=_toolbar(False))
                else:
                    line = await asyncio.to_thread(sys.stdin.readline)
                    if not line:
                        break
                line = line.strip()
                if not line:
                    continue
                if line.startswith("/"):
                    exiting, session = await handle_slash(
                        line, session, console, make_session=make_session,
                    )
                    if exiting:
                        break
                else:
                    result = await session.send(line)
                    await _finish_turn(result, session, console, data_dir)
            except EOFError:
                break
            except KeyboardInterrupt:
                console.print("[dim]/exit 或 Ctrl+D 退出[/dim]")
            except Exception as exc:
                hook.stop()
                console.print(Text(f"执行出错：{exc}", style="red"))
    finally:
        hook.stop()
        await session.close()
    return 0


def repl_main(
    config: Any, *, session_id: str | None = None, resume: bool = False,
    data_dir: str | None = None, max_steps: int | None = None,
    execution_mode: str | None = None,
) -> int:
    return asyncio.run(_repl_async(
        config, session_id=session_id, resume=resume, data_dir=data_dir, max_steps=max_steps,
        execution_mode=execution_mode,
    ))
