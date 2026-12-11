"""外部任务租约（S3.3）。

背景：``completion_guard_message`` 对任何 running 条目硬性禁止收尾，且状态跨重启
持久化加载。一个进程已死、生命周期再也不会回报 completed 的任务会永久锁死会话。
"""

from __future__ import annotations

from sn_agent.runtime.external_task_state import ExternalTaskTracker


def _running(task_id: str = "job-1") -> dict:
    return {"task_lifecycle": {"id": task_id, "status": "running", "summary": "长任务"}}


def test_fresh_running_task_still_blocks():
    tracker = ExternalTaskTracker(ttl_ticks=3)
    tracker.observe(_running(), persist=False)
    assert tracker.completion_guard_message() is not None


def test_task_refreshed_within_ttl_keeps_blocking():
    """正常长跑：工具持续回报 ⇒ 租约不断续期，永远不过期。"""
    tracker = ExternalTaskTracker(ttl_ticks=3)
    for _ in range(20):
        tracker.observe(_running(), persist=False)
        tracker.tick()
    assert tracker.completion_guard_message() is not None
    assert tracker.expired() == []


def test_stale_task_stops_blocking_after_ttl():
    """核心用例：不再刷新的 running 条目超期后放行收尾。"""
    tracker = ExternalTaskTracker(ttl_ticks=3)
    tracker.observe(_running(), persist=False)
    for _ in range(4):
        tracker.tick()
    assert tracker.completion_guard_message() is None
    assert [task.task_id for task in tracker.expired()] == ["job-1"]


def test_expired_task_is_kept_in_state_for_diagnosis():
    """过期只是不再阻断，条目本身保留，排查时还看得到。"""
    tracker = ExternalTaskTracker(ttl_ticks=1)
    tracker.observe(_running(), persist=False)
    tracker.tick()
    tracker.tick()
    assert tracker.completion_guard_message() is None
    assert [item["id"] for item in tracker.snapshot()] == ["job-1"]


def test_completed_task_never_blocks_regardless_of_ttl():
    tracker = ExternalTaskTracker(ttl_ticks=3)
    tracker.observe(
        {"task_lifecycle": {"id": "job-1", "status": "completed"}}, persist=False
    )
    assert tracker.completion_guard_message() is None
    assert tracker.expired() == []


def test_a_second_live_task_still_blocks_when_another_expired():
    tracker = ExternalTaskTracker(ttl_ticks=2)
    tracker.observe(_running("dead"), persist=False)
    for _ in range(3):
        tracker.tick()
    tracker.observe(_running("alive"), persist=False)

    message = tracker.completion_guard_message()
    assert message is not None
    assert "alive" in message
    assert "dead" not in message


def test_reload_gives_a_fresh_lease_window(tmp_path):
    """跨重启：重新加载的条目拿到新的租约窗口，但仍会过期。"""
    path = tmp_path / "external_tasks.json"
    first = ExternalTaskTracker(path, ttl_ticks=2)
    first.observe(_running(), persist=True)

    reloaded = ExternalTaskTracker(path, ttl_ticks=2)
    assert reloaded.completion_guard_message() is not None
    for _ in range(3):
        reloaded.tick()
    assert reloaded.completion_guard_message() is None
