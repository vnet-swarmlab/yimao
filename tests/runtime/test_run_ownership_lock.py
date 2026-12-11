"""run 独占锁：同一 run 不能被两个进程同时打开。

实证背景（2026-09-16）：本机同时有 3 个 sn-agent 进程执行同一任务，其中一个
从共享工作区读到另一个的活凭据并登录同一外部对象，双方反复互踢。run 锁是
「同一 run 不被并发续跑」这一层，资源租约另行处理外部对象的争用。
"""

from pathlib import Path

import pytest

from sn_agent.runtime.resource import FileLock


def _run_lock(data_root: Path, session_id: str) -> FileLock:
    """与 AgentSession.create 中的构造保持一致。"""
    return FileLock(
        data_root / "runs" / ".locks" / f"{session_id}.lock",
        subject=f"run {session_id}",
    )


def test_second_holder_of_the_same_run_is_refused(tmp_path):
    first = _run_lock(tmp_path, "20260917-100000-abc123")
    first.acquire()
    second = _run_lock(tmp_path, "20260917-100000-abc123")

    with pytest.raises(RuntimeError, match="run 20260917-100000-abc123 is already active"):
        second.acquire()

    first.release()


def test_release_lets_the_next_holder_resume_the_same_run(tmp_path):
    first = _run_lock(tmp_path, "run-a")
    first.acquire()
    first.release()

    second = _run_lock(tmp_path, "run-a")
    second.acquire()  # 不抛出即为通过：崩溃或正常退出后可以续跑

    second.release()


def test_different_runs_do_not_contend(tmp_path):
    """子代理有独立 session_id（``{parent}.sub{depth}-...``），不得被父 run 挡住。"""
    parent = _run_lock(tmp_path, "run-a")
    child = _run_lock(tmp_path, "run-a.sub1-xyz")
    parent.acquire()

    child.acquire()

    child.release()
    parent.release()


def test_lock_file_inode_is_stable_across_holders(tmp_path):
    """锁文件不删不重建：删掉再建会让两个进程锁在不同 inode 上而互不可见。"""
    first = _run_lock(tmp_path, "run-a")
    first.acquire()
    inode = first.path.stat().st_ino
    first.release()

    second = _run_lock(tmp_path, "run-a")
    second.acquire()

    assert second.path.stat().st_ino == inode
    second.release()
