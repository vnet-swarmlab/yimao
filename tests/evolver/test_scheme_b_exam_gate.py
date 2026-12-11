"""方案B：考卷治理（exam_set）+ 两级 gate（replay L1）+ promote frozen 闸门测试。"""

import pytest

from sn_agent.evolver.closed_loop import build_exam_tasks
from sn_agent.evolver.exam_set import (
    ExamItem,
    build_exam_set,
    exam_train_path,
    gateable_tasks,
    load_exam_items,
)
from sn_agent.evolver.gate_runner import run_replay_gate, run_two_level_gate
from sn_agent.evolver.replay_library import ReplayLibrary, SegmentReplay
from sn_agent.runtime.trace import AgentStep, RunTrace, SegmentTrace, TraceRecorder


def _write_run(data_dir, run_id, task, status="completed", judge_verdict=None,
               task_type=""):
    TraceRecorder(data_dir / "runs" / run_id).write_run(RunTrace(
        session_id=run_id, task=task, status=status, judge_verdict=judge_verdict,
        task_type=task_type,
    ))


class TestExamSet:
    def test_build_prefers_failed_and_splits(self, tmp_path):
        _write_run(tmp_path, "r1", "任务甲", status="error")           # fail
        _write_run(tmp_path, "r2", "任务乙", judge_verdict="fail")     # judge fail 优先
        _write_run(tmp_path, "r3", "任务丙", judge_verdict="pass")    # pass
        _write_run(tmp_path, "r4", "任务丁", judge_verdict="pass")    # pass
        train, frozen = build_exam_set(tmp_path, train_size=2, frozen_size=2)
        # 失败任务排前
        all_items = train + frozen
        assert {i.task for i in all_items} == {"任务甲", "任务乙", "任务丙", "任务丁"}
        assert all_items[0].outcome == "fail"
        # train/frozen 不重叠
        assert not ({i.task for i in train} & {i.task for i in frozen})
        # 落盘可读回
        assert len(load_exam_items(exam_train_path(tmp_path))) == 2

    def test_dedup_tasks_and_deterministic(self, tmp_path):
        _write_run(tmp_path, "r1", "同一个任务", judge_verdict="pass")
        _write_run(tmp_path, "r2", "同一个任务", judge_verdict="pass")
        t1, f1 = build_exam_set(tmp_path, 5, 3)
        t2, f2 = build_exam_set(tmp_path, 5, 3)
        assert len(t1) + len(f1) == 1  # 去重
        assert (t1, f1) == (t2, f2)    # 确定性可重建

    def test_gateable_excludes_stateful(self):
        items = [ExamItem("a"), ExamItem("b", stateful=True)]
        assert gateable_tasks(items) == ["a"]


class TestGateableFloor:
    """可 gate 任务下限。

    实测教训：历史 run 以 interactive_env（stateful，不可真跑配对）为主，纯按
    顺序取前 N 条时 train 5 条里只剩 1 条可配对、frozen 3 条里 0 条——配对检验
    拿 1 个任务做没有统计意义，那道门形同虚设。
    """

    def _pool(self, data_dir, stateful_count=8, plain_count=6):
        """构造以 stateful 任务为主的历史池，复现真实分布。"""
        for i in range(stateful_count):
            _write_run(data_dir, f"s{i:02d}", f"有状态任务{i}",
                       judge_verdict="fail", task_type="interactive_env")
        for i in range(plain_count):
            _write_run(data_dir, f"z{i:02d}", f"普通任务{i}",
                       judge_verdict="fail", task_type="general")

    def test_without_floor_gateable_can_starve(self, tmp_path):
        """不设下限时可 gate 任务会被 stateful 挤掉——这是修复前的真实状态。"""
        self._pool(tmp_path)
        train, _ = build_exam_set(
            tmp_path, train_size=5, frozen_size=3,
            stateful_task_types=["interactive_env"],
        )
        assert len(gateable_tasks(train)) < 3, "本用例的构造前提是可 gate 会被饿死"

    def test_floor_guarantees_train_and_frozen(self, tmp_path):
        self._pool(tmp_path)
        train, frozen = build_exam_set(
            tmp_path, train_size=12, frozen_size=6,
            stateful_task_types=["interactive_env"], min_gateable=4,
        )
        assert len(gateable_tasks(train)) >= 4
        # frozen 是 promote 前的门，也必须有可配对任务
        assert len(gateable_tasks(frozen)) >= 1

    def test_floor_capped_by_available_pool(self, tmp_path):
        """池子里非 stateful 任务不够时取尽即可，不能死循环或报错。"""
        self._pool(tmp_path, stateful_count=8, plain_count=2)
        train, _ = build_exam_set(
            tmp_path, train_size=12, frozen_size=6,
            stateful_task_types=["interactive_env"], min_gateable=6,
        )
        assert len(gateable_tasks(train)) == 2

    def test_floor_preserves_determinism_and_disjointness(self, tmp_path):
        self._pool(tmp_path)
        kw = dict(train_size=12, frozen_size=6,
                  stateful_task_types=["interactive_env"], min_gateable=4)
        first = build_exam_set(tmp_path, **kw)
        second = build_exam_set(tmp_path, **kw)
        assert first == second, "同参数重建必须完全一致"
        train, frozen = first
        assert not ({i.task for i in train} & {i.task for i in frozen})

    def test_zero_floor_keeps_legacy_behaviour(self, tmp_path):
        self._pool(tmp_path)
        kw = dict(train_size=5, frozen_size=3,
                  stateful_task_types=["interactive_env"])
        assert build_exam_set(tmp_path, **kw) == build_exam_set(
            tmp_path, min_gateable=0, **kw
        )


class TestBuildExamTasksPriority:
    def test_explicit_wins(self, tmp_path):
        assert build_exam_tasks("t", exam_tasks=["x"], seeds=3, data_dir=tmp_path) == ["x"]

    def test_train_file_used(self, tmp_path):
        _write_run(tmp_path, "r1", "历史任务", status="error")
        build_exam_set(tmp_path, 3, 0)
        assert build_exam_tasks("当前任务", seeds=3, data_dir=tmp_path) == ["历史任务"]

    def test_fallback_repeats_current(self, tmp_path):
        assert build_exam_tasks("t", seeds=3, data_dir=tmp_path) == ["t", "t", "t"]


def _library():
    lib = ReplayLibrary()
    for sid, actions in (("s1", ["go", "attack"]), ("s2", ["look", "go"])):
        lib.add(SegmentReplay(
            SegmentTrace(sid, "combat", 1, 2),
            [AgentStep(i + 1, "t", a, "r", "wm", "env", decision_context=[{"content": a}]) for i, a in enumerate(actions)],
        ))
    return lib


def _factory_good_candidate(content):
    """baseline 全错、candidate 全对的决策工厂。"""
    def factory(candidate):
        if candidate is None:
            return lambda step: "wrong"
        return lambda step: step.decision_context[0]["content"]
    return factory


class TestReplayGate:
    def test_candidate_better_accepted(self):
        lib = _library()
        res = run_replay_gate("规则", lib, ["s1", "s2"], _factory_good_candidate("规则"))
        # match_rate 是连续量，replay gate 用符号秩检验（进化③）
        assert res.method == "paired_wilcoxon_replay"
        assert res.wins == 2 and res.losses == 0
        assert res.reversed_p_value is not None  # 反向 p 由检验带出，不事后重算

    def test_empty_segments_raises(self):
        with pytest.raises(ValueError):
            run_replay_gate("规则", _library(), [], lambda c: lambda s: "")


class TestTwoLevelGate:
    def test_l1_significant_regression_rejects_without_l2(self, tmp_path):
        # candidate 全错 & baseline 全对 → L1 显著退化 → 拒绝且不跑 L2（config=None 不会被用到）
        lib = ReplayLibrary()
        for i in range(6):  # 6 个 segment 保证反向显著（p=1/64<0.05）
            lib.add(SegmentReplay(
                SegmentTrace(f"s{i}", "x", 1, 1),
                [AgentStep(1, "t", "right", "r", "wm", "env")],
            ))

        def factory(candidate):
            return (lambda s: "right") if candidate is None else (lambda s: "wrong")

        final, l1 = run_two_level_gate(
            "坏补丁", ["exam"], config=None, data_dir=tmp_path, scorer=lambda r: 0.0,
            replay_library=lib, replay_segment_ids=[f"s{i}" for i in range(6)],
            decider_factory=factory,
        )
        assert final.accepted is False
        assert final.method == "two_level_rejected_at_replay"
        assert l1 is not None and l1.losses == 6


class TestPromoteFrozenGate:
    def test_promote_without_frozen_keeps_old_behavior(self, tmp_path):
        from sn_agent.evolver.deployer import promote

        assert promote(tmp_path, "canary") is None  # 无部署历史

    def test_promote_frozen_requires_config_and_scorer(self, tmp_path):
        from sn_agent.evolver.deployer import apply_candidate, promote
        from sn_agent.evolver.patch_generator import PatchCandidate
        from sn_agent.evolver.validation_gate import ValidationResult

        cand = PatchCandidate("c1", "prompt_rule", "hint", "add", "规则内容", "why", "w1")
        gate = ValidationResult(True, "m", 3, 0.2, 3, 0, 0, 0.01)
        apply_candidate(tmp_path, cand, gate)
        with pytest.raises(ValueError, match="config 与 scorer"):
            promote(tmp_path, "canary", frozen_exam_tasks=["考题"])
