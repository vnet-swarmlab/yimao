"""外部资源租约：同一对象同时只允许一个持有者，冲突暂停跨重启生效。

实证背景（2026-09-16）：两个 run 各自连上同一个外部对象，服务端按「后来者取代
先到者」把对方顶下线，双方反复互踢；日志里 14 次掉线集中在同一段轨迹。run 锁
挡不住这种争用——它们是两条不同的 run，争的是同一个**外部**对象。
"""

from __future__ import annotations

import pytest

from sn_agent.runtime.resource import (
    STATE_PAUSED_CONFLICT,
    ResourceLease,
    list_leases,
    normalize_resource_key,
    read_lease,
    resume_lease,
)

# 测试用占位服务器地址与账号（RFC 5737 文档保留 IP，非真实服务或账号）
_KEY = "mud://198.51.100.10:6666/demo_user_a"


def _lease(root, owner_run: str, **kwargs) -> ResourceLease:
    return ResourceLease(root, _KEY, kind="stateful-session", owner_run=owner_run, **kwargs)


def test_second_run_cannot_take_the_same_exclusive_resource(tmp_path):
    first = _lease(tmp_path, "run-a")
    first.acquire()
    second = _lease(tmp_path, "run-b")

    with pytest.raises(RuntimeError, match=f"resource {_KEY} is already active"):
        second.acquire()

    first.release()


def test_generation_increments_across_holders(tmp_path):
    first = _lease(tmp_path, "run-a")
    assert first.acquire().generation == 1
    first.release()

    second = _lease(tmp_path, "run-b")
    record = second.acquire()

    assert record.generation == 2
    assert record.owner_run == "run-b"
    second.release()


def test_shared_access_allows_concurrent_readers(tmp_path):
    first = _lease(tmp_path, "run-a", access_mode="shared")
    second = _lease(tmp_path, "run-b", access_mode="shared")
    first.acquire()

    second.acquire()  # 共享资源不互斥

    second.release()
    first.release()


def test_different_resources_do_not_contend(tmp_path):
    first = ResourceLease(tmp_path, _KEY, owner_run="run-a")
    other = ResourceLease(tmp_path, "mud://198.51.100.10:6666/demo_user_b", owner_run="run-b")
    first.acquire()

    other.acquire()  # 同一服务器的不同对象是两个资源

    other.release()
    first.release()


def test_conflict_pause_survives_release_and_blocks_reacquire(tmp_path):
    """持久化的冲突暂停：拿到 OS 锁不等于解除裁决，普通重启不放行。"""
    holder = _lease(tmp_path, "run-a")
    holder.acquire()
    holder.pause_conflict("外部对象被另一方取代")
    holder.release()

    assert read_lease(tmp_path, _KEY).state == STATE_PAUSED_CONFLICT
    with pytest.raises(RuntimeError, match="paused after an ownership conflict"):
        _lease(tmp_path, "run-b").acquire()


def test_explicit_adjudication_resumes_a_paused_resource(tmp_path):
    holder = _lease(tmp_path, "run-a")
    holder.acquire()
    holder.pause_conflict("顶号")
    holder.release()

    resume_lease(tmp_path, _KEY)

    later = _lease(tmp_path, "run-b")
    assert later.acquire().generation == 2
    later.release()


def test_status_listing_reports_every_known_resource(tmp_path):
    first = _lease(tmp_path, "run-a")
    first.acquire()
    first.release()
    other = ResourceLease(tmp_path, "browser://profile-1", owner_run="run-b")
    other.acquire()
    other.release()

    keys = {item.resource_key for item in list_leases(tmp_path)}

    assert keys == {_KEY, "browser://profile-1"}


def test_key_normalization_rejects_unusable_shapes():
    assert normalize_resource_key("  mud://host:6666/role  ") == "mud://host:6666/role"
    for bad in ("", "   ", "has space", "tab\tinside"):
        with pytest.raises(ValueError, match="resource key"):
            normalize_resource_key(bad)
