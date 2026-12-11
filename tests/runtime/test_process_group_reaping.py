"""run 结束时必须收掉整组，包括父 shell 先退的后台孙进程。

实证背景（2026-09-16）：`exec` 执行 `nohup script.sh &` 后 shell 立刻退出，
杀组条件因「直接子进程已不在」而不触发，孙进程被 init 收养（PPID 1）并存活
10 天，仍占着外部游戏连接；同期本机有 5 条连往同一服务器的活连接来自 5 个不同
进程。对资源租约而言这意味着「锁释放了但资源没释放」。
"""

from __future__ import annotations

import asyncio
import os
import sys

import pytest

from sn_agent.runtime.execution_kernel import ExecutionKernel

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="进程组语义仅在 POSIX 上适用"
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


async def _spawn_backgrounding_shell(pid_file):
    """父 shell 派生一个后台孙进程后立刻退出——正是 `nohup cmd &` 的形态。

    孙进程的 stdio **必须重定向到 /dev/null**，与实证里的
    ``nohup python3 mud_grind.py > /tmp/mud_grind.log 2>&1 &`` 一致。若让它继承
    父进程的管道，reader 任务不会结束，旧守卫的第二个条件照样成立、误以为已覆盖。
    """
    source = (
        f"import subprocess, sys;"
        f"devnull = subprocess.DEVNULL;"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time\\nwhile True: time.sleep(0.2)'],"
        f" stdin=devnull, stdout=devnull, stderr=devnull);"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))"
    )
    return await asyncio.create_subprocess_exec(
        sys.executable, "-u", "-c", source,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )


@pytest.mark.asyncio
async def test_background_grandchild_is_reaped_after_the_shell_exits(tmp_path):
    pid_file = tmp_path / "child.pid"
    kernel = ExecutionKernel()
    started = await kernel.start(
        "spawn-and-exit",
        lambda: _spawn_backgrounding_shell(pid_file),
        yield_time=0.05,
        process_group=True,
    )
    record = kernel._processes[started["process_id"]]
    for _ in range(100):
        if pid_file.exists() and not record.alive:
            break
        await asyncio.sleep(0.05)
    grandchild = int(pid_file.read_text())

    assert not record.alive, "前置条件：父 shell 必须已经退出"
    assert _alive(grandchild), "前置条件：孙进程仍在跑"

    await kernel.aclose()

    for _ in range(40):
        if not _alive(grandchild):
            break
        await asyncio.sleep(0.05)
    assert not _alive(grandchild), "孙进程必须随 run 一起收走，不得被 init 收养后长存"


def test_group_probe_reports_empty_for_an_unused_group():
    """探测本身不得误报：不存在的组返回 False，否则每次终止都会盲发 SIGKILL。"""
    assert ExecutionKernel._group_has_members(999_999) is False
