"""Phase 5 Optional Adapter：成熟度 / 轨迹筛选 / SFT 数据集 / 同 gate 测试。"""

import json

from sn_agent.evolver.adapter import (
    MaturityPolicy,
    Trajectory,
    build_adapter_dataset,
    gate_adapter,
    is_harness_mature,
    select_high_quality,
)
from sn_agent.runtime.trace import AgentStep


def _step(n, wm, env):
    return AgentStep(n, "t", f"action-{n}", f"reason-{n}", wm, env)


def _traj(task_id, outcome="pass", n=2, errors=False):
    steps = [_step(i, f"wm{i}", f"env{i}") for i in range(1, n + 1)]
    return Trajectory(task_id, "coding", outcome, steps, had_tool_errors=errors)


class TestMaturity:
    def test_mature(self):
        ok, reasons = is_harness_mature(200, 0.8, MaturityPolicy(100, 0.7))
        assert ok is True and reasons == []

    def test_immature_reasons(self):
        ok, reasons = is_harness_mature(50, 0.5, MaturityPolicy(100, 0.7))
        assert ok is False and len(reasons) == 2


class TestSelectHighQuality:
    def test_keeps_only_clean_passes(self):
        trajs = [
            _traj("a", outcome="pass"),
            _traj("b", outcome="fail"),          # 失败排除
            _traj("c", outcome="pass", errors=True),  # 有工具错误排除
        ]
        kept = select_high_quality(trajs)
        assert [t.task_id for t in kept] == ["a"]

    def test_length_bounds(self):
        trajs = [_traj("short", n=1), _traj("long", n=10)]
        kept = select_high_quality(trajs, min_steps=2, max_steps=5)
        assert kept == []


class TestDataset:
    def test_sft_windowing(self):
        traj = _traj("a", n=2)
        examples = build_adapter_dataset([traj])
        assert len(examples) == 2
        # 第一步输入的上一步上下文为空
        assert "[working_memory]\n\n[environment]\n" in examples[0].prompt
        # 第二步输入含上一步的 env/wm
        assert "env1" in examples[1].prompt and "wm1" in examples[1].prompt
        # 输出是本步决策 JSON
        payload = json.loads(examples[0].completion)
        assert payload["action"] == "action-1" and payload["working_memory"] == "wm1"

    def test_task_type_and_source_carried(self):
        ex = build_adapter_dataset([_traj("a", n=1)])[0]
        assert ex.task_type == "coding" and ex.source_task_id == "a"


class TestGate:
    def test_adapter_passes_same_gate_when_better(self):
        res = gate_adapter([0.5] * 6, [0.7] * 6, min_effect=0.05)
        assert res.accepted is True
        assert res.method == "paired_sign_test_adapter"

    def test_adapter_rejected_when_no_gain(self):
        res = gate_adapter([0.6] * 6, [0.6] * 6)
        assert res.accepted is False
