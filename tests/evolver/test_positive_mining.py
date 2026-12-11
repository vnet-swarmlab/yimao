"""正向经验挖掘（进化②）：从高效成功轨迹学习，而非只从失败学习。"""

from __future__ import annotations

from sn_agent.evolver.attribution_engine import attribute
from sn_agent.evolver.evidence import _weakness_header
from sn_agent.evolver.observation_builder import Observation, ObservationBatch
from sn_agent.evolver.weakness_miner import Weakness, mine_successes


def _obs(task_id, *, outcome="pass", steps=100, completed=5,
         task_type="interactive_env", stalled=False):
    return Observation(
        task_id=task_id, task_type=task_type, status="completed",
        outcome=outcome, n_steps=steps, plan_completed=completed, stalled=stalled,
    )


class TestMineSuccesses:
    def test_extracts_pattern_from_efficient_runs(self):
        batch = ObservationBatch(observations=[
            _obs("r1", steps=20, completed=8),
            _obs("r2", steps=30, completed=9),
            _obs("r3", steps=400, completed=2),
        ])
        out = mine_successes(batch)
        assert len(out) == 1
        w = out[0]
        assert w.signature == "strength:efficient_completion:interactive_env"
        assert w.failure_rate == 0.0
        assert "r1" in w.evidence and "r3" not in w.evidence  # 低效样本不入选

    def test_failures_and_stalls_excluded(self):
        batch = ObservationBatch(observations=[
            _obs("f1", outcome="fail", steps=20, completed=8),
            _obs("s1", stalled=True, steps=20, completed=8),
            _obs("u1", outcome="unknown", steps=20, completed=8),
        ])
        assert mine_successes(batch) == []

    def test_low_output_runs_excluded(self):
        """pass 但几乎没完成子目标的 run 不值得固化。"""
        batch = ObservationBatch(observations=[
            _obs("r1", steps=50, completed=1),
            _obs("r2", steps=60, completed=0),
        ])
        assert mine_successes(batch) == []

    def test_requires_min_samples(self):
        batch = ObservationBatch(observations=[_obs("r1", steps=20, completed=8)])
        assert mine_successes(batch) == []  # 单个样本不足以成"模式"

    def test_grouped_by_task_type(self):
        batch = ObservationBatch(observations=[
            _obs("a1", task_type="coding", steps=20, completed=8),
            _obs("a2", task_type="coding", steps=25, completed=7),
            _obs("b1", task_type="interactive_env", steps=20, completed=8),
            _obs("b2", task_type="interactive_env", steps=25, completed=7),
        ])
        sigs = {w.task_type for w in mine_successes(batch)}
        assert sigs == {"coding", "interactive_env"}


class TestPositivePipeline:
    """正向候选必须走对管线：归因到 skill、证据包用成功框架。"""

    def _strength(self):
        return Weakness(
            weakness_id="wk-strength-interactive_env",
            category="strength_efficient_completion",
            task_type="interactive_env",
            signature="strength:efficient_completion:interactive_env",
            failure_rate=0.0, sample_count=3, evidence=["r1", "r2"],
        )

    def test_attributed_to_skill_not_goal_policy(self):
        """签名里含 task_type，规则顺序不对会被误归到 goal_policy。"""
        assert attribute([self._strength()])[0].asset_type == "skill"

    def test_evidence_header_uses_success_framing(self):
        header = _weakness_header(self._strength())
        assert "成功模式" in header and "弱点" not in header
        assert "可复用的做法" in header  # 引导提炼而非"修复"

    def test_negative_framing_unchanged(self):
        w = Weakness(weakness_id="w", category="intra_run_stall", task_type="x",
                     signature="stall:plan_no_progress:x", failure_rate=1.0,
                     sample_count=2, evidence=[])
        assert "弱点" in _weakness_header(w)


class TestMalformedPlanSteps:
    """协议外形态（steps 是字符串数组）不得让挖掘链路崩溃。"""

    def test_offline_extraction_survives_string_steps(self):
        import json

        from sn_agent.evolver.stall_detector import _completed_plan_texts
        action = json.dumps([{"tool": "task_plan", "arguments": {
            "steps": ["探路", {"step": "打铁", "status": "completed"}]}}],
            ensure_ascii=False)
        assert _completed_plan_texts(action) == {"打铁"}

    def test_online_extraction_rejects_malformed_plan(self):
        """在线版更严格：非法 task_plan 整体忽略（视为未初始化计划），不崩溃。"""
        from types import SimpleNamespace

        from sn_agent.runtime.progress_monitor import _completed_plan_steps
        call = SimpleNamespace(name="task_plan", arguments={
            "steps": ["探路", {"step": "打铁", "status": "completed"}]})
        assert _completed_plan_steps([call]) is None
