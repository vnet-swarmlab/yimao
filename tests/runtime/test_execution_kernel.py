from __future__ import annotations

import asyncio
import sys

import pytest

from sn_agent.runtime.execution_kernel import ExecutionKernel
from sn_agent.tools.implementations.shell import WriteStdinTool


async def _spawn_python(source: str):
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "-c",
        source,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


async def test_polling_reuses_one_exit_waiter():
    kernel = ExecutionKernel()
    started = await kernel.start(
        "wait", lambda: _spawn_python("import time; time.sleep(5)"), yield_time=0.01,
    )
    try:
        record = kernel._processes[started["process_id"]]
        waiter = record.exit_waiter
        for _ in range(10):
            await kernel.poll(started["process_id"], wait=0.001)
        assert record.exit_waiter is waiter
        assert not waiter.done()
        waiters = [task for task in asyncio.all_tasks() if task.get_coro().__qualname__ == "Process.wait"]
        assert waiters == [waiter]
    finally:
        await kernel.aclose()


@pytest.mark.asyncio
async def test_long_process_has_stable_id_and_incremental_cursor():
    kernel = ExecutionKernel()
    started = await kernel.start(
        "progress",
        lambda: _spawn_python(
            "import time; print('first', flush=True); time.sleep(.3); print('second', flush=True)"
        ),
        yield_time=0.1,
    )
    try:
        assert started["status"] == "running"
        assert started["process_id"].startswith("proc-")
        assert "first" in started["output"]
        finished = await kernel.poll(
            started["process_id"], cursor=started["next_cursor"], wait=1.0
        )
        assert finished["status"] == "exited"
        assert finished["exit_code"] == 0
        assert "second" in finished["output"]
        assert "first" not in finished["output"]
    finally:
        await kernel.aclose()


@pytest.mark.asyncio
async def test_default_cursor_advances_without_model_bookkeeping():
    kernel = ExecutionKernel()
    started = await kernel.start(
        "progress",
        lambda: _spawn_python(
            "import time; print('first', flush=True); time.sleep(.2); print('second', flush=True)"
        ),
        yield_time=0.05,
    )
    try:
        finished = await kernel.poll(started["process_id"], wait=1.0)
        assert "second" in finished["output"]
        assert "first" not in finished["output"]
        assert (await kernel.poll(started["process_id"]))["output"] == "(no new output)"
    finally:
        await kernel.aclose()


@pytest.mark.asyncio
async def test_write_stdin_uses_exact_chars_and_implicit_cursor():
    kernel = ExecutionKernel()
    started = await kernel.start(
        "echo",
        lambda: _spawn_python(
            "import sys; line=sys.stdin.readline(); print('got:'+line.strip(), flush=True)"
        ),
        yield_time=0.05,
    )
    try:
        result = await WriteStdinTool(kernel).execute(
            process_id=started["process_id"], chars="hello\n", wait_ms=1000,
        )
        assert result["status"] == "exited"
        assert result["output"].strip() == "got:hello"
    finally:
        await kernel.aclose()


@pytest.mark.asyncio
async def test_kernel_writes_stdin_and_attributes_response_to_same_process():
    kernel = ExecutionKernel()
    started = await kernel.start(
        "echo",
        lambda: _spawn_python(
            "import sys; line=sys.stdin.readline(); print('got:'+line.strip(), flush=True)"
        ),
        yield_time=0.05,
    )
    try:
        result = await kernel.write(
            started["process_id"], "hello\n", cursor=started["next_cursor"], wait=1.0
        )
        assert result["status"] == "exited"
        assert result["output"].strip() == "got:hello"
    finally:
        await kernel.aclose()


@pytest.mark.asyncio
async def test_kernel_timeout_is_explicit_process_state():
    kernel = ExecutionKernel()
    started = await kernel.start(
        "sleep",
        lambda: _spawn_python("import time; time.sleep(10)"),
        yield_time=0.01,
        timeout=0.05,
    )
    try:
        result = await kernel.poll(started["process_id"], wait=1.0)
        assert result["status"] == "exited"
        assert result["timed_out"] is True
        assert result["exit_code"] is not None
    finally:
        await kernel.aclose()


@pytest.mark.asyncio
async def test_interactive_activity_renews_timeout_lease():
    kernel = ExecutionKernel()
    started = await kernel.start(
        "interactive",
        lambda: _spawn_python(
            "import sys\nfor line in sys.stdin:\n print('got:'+line.strip(), flush=True)"
        ),
        yield_time=0.01,
        timeout=0.15,
    )
    try:
        await asyncio.sleep(0.09)
        first = await kernel.write(started["process_id"], "one\n", wait=0.01)
        assert first["status"] == "running"
        await asyncio.sleep(0.09)
        second = await kernel.write(started["process_id"], "two\n", wait=0.01)
        # Total wall time is now greater than the timeout, but recent I/O keeps
        # the interactive process alive.
        assert second["status"] == "running"
        assert second["timed_out"] is False

        idle = await kernel.poll(started["process_id"], wait=0.5)
        assert idle["status"] == "exited"
        assert idle["timed_out"] is True
    finally:
        await kernel.aclose()


@pytest.mark.asyncio
async def test_cursor_remains_absolute_after_hard_buffer_cap():
    kernel = ExecutionKernel(max_buffer_bytes=64)
    started = await kernel.start(
        "large",
        lambda: _spawn_python("print('x' * 200, flush=True)"),
        yield_time=1.0,
        max_output=200,
    )
    try:
        assert started["status"] == "exited"
        assert started["next_cursor"] >= 200
        assert "no longer buffered" in started["output"]
        again = await kernel.poll(
            started["process_id"], cursor=started["next_cursor"]
        )
        assert again["output"] == "(no new output)"
    finally:
        await kernel.aclose()


@pytest.mark.asyncio
async def test_terminate_returns_output_after_supplied_cursor():
    kernel = ExecutionKernel()
    started = await kernel.start(
        "waiting",
        lambda: _spawn_python(
            "import time; print('ready', flush=True); time.sleep(10)"
        ),
        yield_time=0.1,
    )
    try:
        stopped = await kernel.terminate(started["process_id"], cursor=0)
        assert stopped["status"] == "exited"
        assert "ready" in stopped["output"]
    finally:
        await kernel.aclose()


async def test_paged_output_can_be_read_without_loss_or_duplicate_bytes():
    kernel = ExecutionKernel()
    expected = "abc汉字😀" * 40 + "\n"
    try:
        result = await kernel.start(
            "large utf8", lambda: _spawn_python(f"print({expected[:-1]!r})"),
            yield_time=1, max_output=17,
        )
        pages = [result["output"]]
        while result["has_more_output"]:
            result = await kernel.poll(result["process_id"], max_output=17)
            pages.append(result["output"])
        assert "".join(pages) == expected
        assert result["next_cursor"] == len(expected.encode())
    finally:
        await kernel.aclose()


async def test_wall_deadline_is_not_renewed_by_output():
    kernel = ExecutionKernel()
    try:
        result = await kernel.start(
            "heartbeat", lambda: _spawn_python("import time\nwhile True:\n print('tick'); time.sleep(.02)"),
            yield_time=1, timeout=1, wall_timeout=.15,
        )
        assert result["timed_out"]
        assert result["timeout_kind"] == "wall"
        assert "tick" in result["output"]
    finally:
        await kernel.aclose()


async def test_completed_process_retention_is_bounded():
    kernel = ExecutionKernel(max_completed=2)
    try:
        ids = []
        for _ in range(4):
            result = await kernel.start("short", lambda: _spawn_python("print('ok')"))
            ids.append(result["process_id"])
        assert len(kernel.list()["processes"]) == 2
        assert (await kernel.poll(ids[0]))["status"] == "error"
        assert (await kernel.poll(ids[-1]))["status"] == "exited"
    finally:
        await kernel.aclose()


def test_strip_ansi_removes_control_sequences_and_keeps_text():
    """终端控制序列占实测回执文本的 25%，剥离后正文必须完整保留。"""
    from sn_agent.runtime.execution_kernel import strip_ansi

    assert strip_ansi("\x1b[256D\x1b[K你好\x1b[0m") == "你好"
    assert strip_ansi("\x1b[1;34m(你听见)\x1b[2;37;0m 声音") == "(你听见) 声音"
    assert strip_ansi("\x1b]0;窗口标题\x07正文") == "正文"
    assert strip_ansi("\x1b[1A\x1b[2K> ") == "> "
    # 无转义的正文原样返回，不得误伤方括号等普通字符
    assert strip_ansi("列表[1] 结果 100% ok") == "列表[1] 结果 100% ok"
    assert strip_ansi("") == ""


async def test_snapshot_strips_ansi_without_breaking_cursor():
    """剥离发生在解码之后，增量游标仍按原始字节推进，不得漏读或重读。"""
    kernel = ExecutionKernel()
    started = await kernel.start(
        "ansi",
        lambda: _spawn_python(
            r"print('\x1b[1;33m第一段\x1b[0m'); "
            r"import time; time.sleep(0.2); "
            r"print('\x1b[256D第二段\x1b[K')"
        ),
        yield_time=0.05,
    )
    try:
        first = started["output"]
        assert "第一段" in first
        assert "\x1b" not in first
        for _ in range(40):
            await asyncio.sleep(0.05)
            nxt = kernel.snapshot(started["process_id"])
            if "第二段" in nxt["output"]:
                # 第二段只能读到一次，说明游标没有被剥离影响
                assert "第一段" not in nxt["output"]
                assert "\x1b" not in nxt["output"]
                break
        else:
            pytest.fail("未读到第二段输出")
    finally:
        await kernel.terminate(started["process_id"])


async def test_wait_returns_early_once_output_settles():
    """交互式进程永不退出；回应到达并静默后必须提前返回，不等满 wait。"""
    kernel = ExecutionKernel()
    started = await kernel.start(
        "settle",
        lambda: _spawn_python(
            # 真实交互形态：收到一行就回一行，进程本身长期不退出
            "import sys\n"
            "for line in sys.stdin:\n"
            "    sys.stdout.write('回应:' + line); sys.stdout.flush()\n"
        ),
        yield_time=0.05,
    )
    try:
        began = asyncio.get_running_loop().time()
        result = await kernel.write(started["process_id"], "ping\n", wait=8.0)
        elapsed = asyncio.get_running_loop().time() - began
        # 进程还活着，但输出已静默：远早于 8 秒返回
        assert result["status"] == "running"
        assert elapsed < 4.0, f"仍然等满了 {elapsed:.1f}s"
    finally:
        await kernel.terminate(started["process_id"])


async def test_poll_returns_at_once_when_replies_arrived_while_the_model_thought():
    """回执在模型思考期间已全部到达：轮询不能因为「等待期间没有新输出」而等满。"""
    kernel = ExecutionKernel()
    started = await kernel.start(
        "buffered",
        lambda: _spawn_python(
            "import sys\n"
            "for line in sys.stdin:\n"
            "    sys.stdout.write('回应:' + line); sys.stdout.flush()\n"
        ),
        yield_time=0.05,
    )
    try:
        await kernel.write(started["process_id"], "ping\n", wait=0.0)
        await asyncio.sleep(0.5)  # the reply lands unread
        began = asyncio.get_running_loop().time()
        result = await kernel.poll(started["process_id"], wait=8.0)
        elapsed = asyncio.get_running_loop().time() - began
        assert "回应:ping" in result["output"]
        assert elapsed < 2.0, f"已有未读回执仍等了 {elapsed:.1f}s"
    finally:
        await kernel.terminate(started["process_id"])


async def test_wait_still_waits_when_no_output_arrives():
    """从未产出输出时不得提前返回，否则会牺牲「响应慢」的场景。"""
    kernel = ExecutionKernel()
    started = await kernel.start(
        "silent", lambda: _spawn_python("import time; time.sleep(30)"), yield_time=0.05,
    )
    try:
        began = asyncio.get_running_loop().time()
        await kernel.write(started["process_id"], "ping\n", wait=1.0)
        elapsed = asyncio.get_running_loop().time() - began
        assert elapsed >= 0.9, f"无输出却只等了 {elapsed:.2f}s"
    finally:
        await kernel.terminate(started["process_id"])


async def test_settle_shortcut_never_preempts_explicit_timeout():
    """静默提前返回不得越过进程自身的显式超时，否则 timed_out 永远读不到。"""
    kernel = ExecutionKernel()
    started = await kernel.start(
        "deadline",
        lambda: _spawn_python(
            "import sys,time\n"
            "sys.stdout.write('立刻输出\\n'); sys.stdout.flush()\n"
            "time.sleep(10)\n"
        ),
        yield_time=0.05,
        timeout=1.0,
    )
    try:
        # 输出立刻到达并静默，但 1 秒的显式超时落在等待窗口内：必须等到它触发
        result = await kernel.poll(started["process_id"], wait=3.0)
        assert result["timed_out"] is True
        assert result["status"] == "exited"
    finally:
        await kernel.terminate(started["process_id"])


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pty sessions")
async def test_terminating_a_tty_process_kills_its_shell_even_when_sighup_is_ignored():
    import os
    import signal
    import subprocess

    from sn_agent.tools.implementations.shell import ExecTool

    mark = "tty_orphan_probe_kernel_test"
    command = f"python3 -c 'import time; time.sleep(60)' {mark}"
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)  # what nohup does to the agent
    kernel = ExecutionKernel()
    try:
        await kernel.start(command, lambda: ExecTool._spawn(command, "/tmp", dict(os.environ), tty=True),
                           yield_time=1.0, process_group=True)
        await kernel.aclose()
    finally:
        signal.signal(signal.SIGHUP, previous)
    await asyncio.sleep(0.5)
    left = subprocess.run(["pgrep", "-f", mark], capture_output=True, text=True).stdout.split()
    for pid in left:
        os.kill(int(pid), signal.SIGKILL)
    assert not left
