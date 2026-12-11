"""事件流分支树：从任意历史点分叉，两条枝共享分叉点之前的全部事件。

存在的理由：进化闭环的配对检验要求 baseline 与 candidate **起点完全相同**。
只有线性事件流时，两侧只能各自重跑整个任务——起点不可控，差异里混着起点噪声。
有了分支就能在同一历史点分两条枝，差异只来自被测改动本身。

兼容边界：升级前写的事件没有 ``parent_event_id``，必须自动退化为线性读取。
"""

from __future__ import annotations

import json

import pytest

from sn_agent.runtime.events import EventStore


def _legacy_log(path, run_id: str, count: int) -> None:
    """写一份升级前格式的日志（无 parent_event_id 字段）。"""
    with path.open("w", encoding="utf-8") as stream:
        for i in range(count):
            stream.write(json.dumps({
                "event_id": f"evt_old{i}",
                "sequence": i + 1,
                "run_id": run_id,
                "event_type": "step",
                "payload": {"i": i},
                "timestamp": "2026-01-01T00:00:00Z",
            }) + "\n")


class TestLinearBehaviourUnchanged:
    def test_branch_matches_read_all_without_forks(self, tmp_path):
        store = EventStore(tmp_path / "e.jsonl", "run1")
        for i in range(4):
            store.append("step", {"i": i})
        assert [e.event_id for e in store.read_branch()] == [
            e.event_id for e in store.read_all()
        ]

    def test_empty_store(self, tmp_path):
        store = EventStore(tmp_path / "e.jsonl", "run1")
        assert store.read_branch() == []
        assert store.branch_leaves() == []
        assert store.head_event_id() is None

    def test_reopened_store_continues_same_branch(self, tmp_path):
        """重开 store 必须续在原分支末端，否则新事件成孤立根节点。"""
        path = tmp_path / "e.jsonl"
        first = EventStore(path, "run1")
        first.append("a", {"i": 0})
        first.append("b", {"i": 1})

        second = EventStore(path, "run1")
        second.append("c", {"i": 2})
        assert [e.payload["i"] for e in second.read_branch()] == [0, 1, 2]


class TestForking:
    def test_fork_creates_independent_branch(self, tmp_path):
        store = EventStore(tmp_path / "e.jsonl", "run1")
        root = store.append("start", {"i": 0})
        store.append("step", {"i": 1})
        main_leaf = store.append("step", {"i": 2})

        store.fork_at(root.event_id)
        store.append("step", {"i": 99})

        assert [e.payload["i"] for e in store.read_branch()] == [0, 99]
        # 原分支不受影响——追加式日志，两条枝共享分叉点之前的事件
        assert [e.payload["i"] for e in store.read_branch(main_leaf.event_id)] == [0, 1, 2]

    def test_paired_branches_share_prefix(self, tmp_path):
        """配对检验的目标形态：同一起点分出 baseline 与 candidate。"""
        store = EventStore(tmp_path / "e.jsonl", "run1")
        store.append("setup", {"i": 0})
        fork_point = store.append("setup", {"i": 1})

        store.fork_at(fork_point.event_id)
        baseline = store.append("baseline", {"i": 10})
        store.fork_at(fork_point.event_id)
        candidate = store.append("candidate", {"i": 20})

        base_chain = [e.payload["i"] for e in store.read_branch(baseline.event_id)]
        cand_chain = [e.payload["i"] for e in store.read_branch(candidate.event_id)]
        assert base_chain == [0, 1, 10]
        assert cand_chain == [0, 1, 20]
        assert base_chain[:2] == cand_chain[:2], "两侧必须共享完全相同的起点"

    def test_branch_leaves_lists_parallel_tips(self, tmp_path):
        store = EventStore(tmp_path / "e.jsonl", "run1")
        root = store.append("start", {"i": 0})
        store.append("step", {"i": 1})
        store.fork_at(root.event_id)
        store.append("step", {"i": 2})
        assert len(store.branch_leaves()) == 2

    def test_read_all_still_returns_every_event(self, tmp_path):
        """分支只影响读取视角，不删除任何事件。"""
        store = EventStore(tmp_path / "e.jsonl", "run1")
        root = store.append("start", {})
        store.append("step", {})
        store.fork_at(root.event_id)
        store.append("step", {})
        assert len(store.read_all()) == 3

    def test_unknown_fork_point_rejected(self, tmp_path):
        store = EventStore(tmp_path / "e.jsonl", "run1")
        store.append("start", {})
        with pytest.raises(ValueError, match="分叉点不存在"):
            store.fork_at("evt_nonexistent")

    def test_replay_branch_only_applies_that_branch(self, tmp_path):
        class _Sum:
            @staticmethod
            def apply(state, event):
                return state + event.payload.get("i", 0)

        store = EventStore(tmp_path / "e.jsonl", "run1")
        root = store.append("start", {"i": 1})
        store.append("step", {"i": 2})
        store.fork_at(root.event_id)
        store.append("step", {"i": 100})
        assert store.replay_branch(_Sum, 0) == 101      # 1 + 100，不含另一枝的 2
        assert store.replay(_Sum, 0) == 103             # 全量仍是 1+2+100


class TestLegacyLogCompatibility:
    def test_legacy_log_reads_linearly(self, tmp_path):
        path = tmp_path / "legacy.jsonl"
        _legacy_log(path, "run2", 3)
        store = EventStore(path, "run2")
        assert [e.payload["i"] for e in store.read_branch()] == [0, 1, 2]

    def test_append_after_upgrade_connects_to_legacy_tail(self, tmp_path):
        """升级后续写必须接在老历史末尾，不能丢掉之前的事件。"""
        path = tmp_path / "legacy.jsonl"
        _legacy_log(path, "run2", 3)
        store = EventStore(path, "run2")
        store.append("new", {"i": 3})
        assert [e.payload["i"] for e in store.read_branch()] == [0, 1, 2, 3]

    def test_fork_from_inside_legacy_history(self, tmp_path):
        """从老日志中间分叉：断点之前的线性前缀要补齐。"""
        path = tmp_path / "legacy.jsonl"
        _legacy_log(path, "run2", 3)
        store = EventStore(path, "run2")
        store.fork_at("evt_old1")
        store.append("alt", {"i": 88})
        assert [e.payload["i"] for e in store.read_branch()] == [0, 1, 88]

    def test_legacy_events_keep_null_parent(self, tmp_path):
        path = tmp_path / "legacy.jsonl"
        _legacy_log(path, "run2", 2)
        store = EventStore(path, "run2")
        assert all(e.parent_event_id is None for e in store.read_all())
