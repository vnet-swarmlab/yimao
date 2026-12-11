"""P1.E1-E3 进化层挖掘链测试：observation → weakness → attribution。"""

from sn_agent.evolver.attribution_engine import attribute
from sn_agent.evolver.observation_builder import (
    Observation,
    ObservationBatch,
    build_batch_from_runs,
    derive_outcome,
)
from sn_agent.evolver.weakness_miner import mine
from sn_agent.runtime.trace import RunTrace, TraceRecorder


def _obs(task_id, task_type, outcome, sig=""):
    return Observation(task_id, task_type, "completed", outcome, sig)


class TestObservationBuilder:
    def test_derive_outcome(self):
        assert derive_outcome("completed", None) == "unknown"
        assert derive_outcome("error", None) == "fail"
        assert derive_outcome("max_iterations", "pass") == "pass"  # verdict 优先

    def test_build_from_runs_reads_run_trace(self, tmp_path):
        for i, (tt, status) in enumerate([("coding", "completed"), ("coding", "error")]):
            d = tmp_path / f"run{i}"
            TraceRecorder(d).write_run(RunTrace(
                session_id=f"s{i}", task_type=tt, status=status,
            ))
        batch = build_batch_from_runs([tmp_path / "run0", tmp_path / "run1"])
        assert len(batch.observations) == 2
        # 正常结束但未评测的 run 不进入成功率分母。
        assert batch.failure_rate("coding") == 1.0

    def test_verdict_overrides_status(self, tmp_path):
        d = tmp_path / "run"
        TraceRecorder(d).write_run(RunTrace(session_id="s", task_type="qa", status="completed"))
        # judge 判 fail，即使 run 状态是 completed
        batch = build_batch_from_runs([d], verdicts={"s": "fail"})
        assert batch.observations[0].outcome == "fail"

    def test_missing_run_skipped(self, tmp_path):
        batch = build_batch_from_runs([tmp_path / "nonexistent"])
        assert batch.observations == []


class TestWeaknessMiner:
    def test_high_failure_task_type(self):
        batch = ObservationBatch([
            _obs("a", "coding", "fail"), _obs("b", "coding", "fail"),
            _obs("c", "coding", "pass"),
        ])
        wks = mine(batch, min_samples=3, failure_threshold=0.5)
        tt = [w for w in wks if w.category == "high_failure_task_type"]
        assert len(tt) == 1
        assert tt[0].task_type == "coding"
        assert abs(tt[0].failure_rate - 2 / 3) < 1e-9

    def test_below_min_samples_ignored(self):
        batch = ObservationBatch([_obs("a", "qa", "fail"), _obs("b", "qa", "fail")])
        assert mine(batch, min_samples=3) == []

    def test_recurring_error_signature(self):
        batch = ObservationBatch([
            _obs("a", "x", "fail", "timeout"), _obs("b", "y", "fail", "timeout"),
            _obs("c", "z", "fail", "timeout"),
        ])
        wks = mine(batch, min_samples=3)
        errs = [w for w in wks if w.category == "recurring_error"]
        assert errs and errs[0].signature == "timeout" and errs[0].sample_count == 3


class TestAttribution:
    def test_maps_signature_to_asset(self):
        batch = ObservationBatch([_obs(f"t{i}", "x", "fail", "tool_error") for i in range(3)])
        attrs = attribute(mine(batch, min_samples=3))
        assert any(a.asset_type == "tool" for a in attrs)

    def test_default_fallback_to_prompt_rule(self):
        batch = ObservationBatch([_obs(f"t{i}", "research", "fail", "weird_sig") for i in range(3)])
        attrs = attribute(mine(batch, min_samples=3))
        assert all(a.asset_type in ("prompt_rule", "tool", "skill", "goal_policy") for a in attrs)
        assert any(a.asset_type == "prompt_rule" for a in attrs)

    def test_end_to_end_chain(self):
        batch = ObservationBatch([_obs(f"t{i}", "coding", "fail", "tool_error") for i in range(4)])
        attrs = attribute(mine(batch, min_samples=3))
        assert attrs  # 链路贯通产出归因
        assert all(a.weakness_id for a in attrs)
