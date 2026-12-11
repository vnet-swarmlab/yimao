"""方案③：通用有状态任务 gate 策略（replay 终审 / 弃权）——非任务专属。"""

from sn_agent.evolver.exam_set import build_exam_set
from sn_agent.evolver.gate_runner import run_two_level_gate
from sn_agent.evolver.replay_library import ReplayLibrary, SegmentReplay
from sn_agent.runtime.trace import AgentStep, RunTrace, SegmentTrace, TraceRecorder


def _write_run(data_dir, run_id, task, task_type):
    TraceRecorder(data_dir / "runs" / run_id).write_run(RunTrace(
        session_id=run_id, task=task, task_type=task_type, status="error",
    ))


class TestStatefulDeclaration:
    def test_declared_task_type_marked_stateful_generic(self, tmp_path):
        # 任意 task_type 都能被声明为有状态。
        _write_run(tmp_path, "r1", "部署服务并验证", "automation")
        _write_run(tmp_path, "r2", "写个纯函数", "coding")
        train, _ = build_exam_set(tmp_path, 5, 0, stateful_task_types=["automation"])
        by_task = {i.task: i for i in train}
        assert by_task["部署服务并验证"].stateful is True
        assert by_task["写个纯函数"].stateful is False

    def test_no_declaration_nothing_stateful(self, tmp_path):
        _write_run(tmp_path, "r1", "任务", "interactive_env")
        train, _ = build_exam_set(tmp_path, 5, 0)
        assert all(not i.stateful for i in train)  # 核心默认不假设任何任务有状态


def _library(better_candidate=True):
    lib = ReplayLibrary()
    for i in range(6):
        lib.add(SegmentReplay(
            SegmentTrace(f"s{i}", "x", 1, 1),
            [AgentStep(1, "t", "right", "r", "wm", "env")],
        ))
    return lib


def _factory_candidate_better():
    """baseline 全错、candidate 全对 → 候选更优。"""
    def factory(candidate):
        return (lambda s: "wrong") if candidate is None else (lambda s: "right")
    return factory


def _factory_candidate_worse():
    """baseline 全对、candidate 全错 → 候选退化。"""
    def factory(candidate):
        return (lambda s: "right") if candidate is None else (lambda s: "wrong")
    return factory


class TestStatefulGateStrategy:
    def test_stateful_uses_replay_as_final(self, tmp_path):
        # 有状态任务：不跑真跑（config=None 不会被用到），以 replay 终审
        final, l1 = run_two_level_gate(
            "好补丁", ["exam"], config=None, data_dir=tmp_path, scorer=lambda r: 0.0,
            replay_library=_library(), replay_segment_ids=[f"s{i}" for i in range(6)],
            decider_factory=_factory_candidate_better(), stateful=True,
        )
        assert final.method == "abstain_stateful_diagnostic_only"
        assert final.accepted is False and l1 is not None
        assert l1.accepted and not final.permits_promotion

    def test_stateful_without_replay_abstains(self, tmp_path):
        final, l1 = run_two_level_gate(
            "补丁", ["exam"], config=None, data_dir=tmp_path, scorer=lambda r: 0.0,
            stateful=True,  # 无 replay 三件套
        )
        assert final.accepted is False
        assert final.method == "abstain_stateful_no_replay"
        assert l1 is None

    def test_stateful_replay_regression_rejected(self, tmp_path):
        # 有状态 + 候选在 replay 上显著更差 → 走通用的反向拒绝
        final, _ = run_two_level_gate(
            "坏补丁", ["exam"], config=None, data_dir=tmp_path, scorer=lambda r: 0.0,
            replay_library=_library(), replay_segment_ids=[f"s{i}" for i in range(6)],
            decider_factory=_factory_candidate_worse(), stateful=True,
        )
        assert final.accepted is False
        assert final.method == "two_level_rejected_at_replay"
