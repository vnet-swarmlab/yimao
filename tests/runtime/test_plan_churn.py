"""支柱A:计划占比监测(A1) + 子目标数字归一防刷分(A2)。"""

from __future__ import annotations

from types import SimpleNamespace

from sn_agent.runtime.progress_monitor import (
    PlanChurnMonitor,
    _completed_plan_steps,
)
from sn_agent.utils.runtime import build_plan_churn_message


def _call(name, **args):
    return SimpleNamespace(name=name, arguments=args)


class TestPlanChurn:
    def test_fires_on_high_plan_ratio_then_cools(self):
        mon = PlanChurnMonitor(window=10, threshold=0.3)
        sig = None
        # 4 次改计划 + 6 次执行 → 40% ≥ 30%
        seq = [_call("task_plan", steps=[])] * 4 + [_call("exec", command="ls")] * 6
        for c in seq:
            got = mon.observe([c])
            sig = got or sig
        assert sig is not None and sig.ratio == 0.4 and sig.plan_calls == 4
        assert mon.observe([_call("task_plan", steps=[])]) is None  # 冷却

    def test_quiet_when_executing(self):
        mon = PlanChurnMonitor(window=10, threshold=0.3)
        sig = None
        seq = [_call("task_plan", steps=[])] * 2 + [_call("exec", command="x")] * 10
        for c in seq:
            got = mon.observe([c])
            sig = got or sig
        assert sig is None  # 20% < 30%

    def test_message_execution_oriented(self):
        from sn_agent.runtime.progress_monitor import PlanChurnSignal
        msg = build_plan_churn_message(PlanChurnSignal(ratio=0.42, window=60, plan_calls=25))
        assert msg["role"] == "user"
        assert "42%" in msg["content"] and "环境证据" in msg["content"]


class TestSubgoalDigitNormalization:
    """A2:编号式重复子目标不算不同完成(堵 fitness 刷分)。"""

    def test_numbered_farm_counts_as_one(self):
        calls = [_call("task_plan", steps=[
            {"step": "挖矿第1轮", "status": "completed"},
            {"step": "挖矿第2轮", "status": "completed"},
            {"step": "挖矿第37轮", "status": "completed"},
        ])]
        assert _completed_plan_steps(calls) == {"挖矿第#轮"}

    def test_distinct_goals_still_distinct(self):
        calls = [_call("task_plan", steps=[
            {"step": "拜师学艺", "status": "completed"},
            {"step": "探索扬州城", "status": "completed"},
        ])]
        assert len(_completed_plan_steps(calls)) == 2

    def test_fitness_extractor_uses_same_semantics(self, tmp_path):
        # 端到端:编号刷分的 run 判 completed=1 而非 3
        import json
        from sn_agent.evolver.stall_detector import analyze_plan_progress
        from sn_agent.runtime.trace import AgentStep
        action = json.dumps([{"tool": "task_plan", "arguments": {"steps": [
            {"step": f"挖矿第{i}轮", "status": "completed"} for i in (1, 2, 3)
        ]}}], ensure_ascii=False)
        steps = [AgentStep(1, "t", action, "r", "wm", "env")]
        assert analyze_plan_progress(steps).distinct_completed == 1


def test_max_fires_caps_total_nudges():
    """全程最多 3 次:持续超阈也不刷屏(真实回放曾 34 次)。"""
    mon = PlanChurnMonitor(window=4, threshold=0.5, max_fires=3)
    fires = 0
    for _ in range(40):  # 持续 100% task_plan
        if mon.observe([_call("task_plan", steps=[])]):
            fires += 1
    assert fires == 3
