"""数值成长停滞：检测器 → Observation → 弱点（Rule 5）→ 归因 链路测试。"""

import json

from sn_agent.evolver.attribution_engine import attribute
from sn_agent.evolver.observation_builder import build_batch_from_runs
from sn_agent.evolver.stall_detector import analyze_metric_growth, analyze_steps
from sn_agent.evolver.weakness_miner import mine
from sn_agent.runtime.trace import AgentStep, RunTrace, TraceRecorder


def _act(tool, **args):
    return json.dumps([{"tool": tool, "arguments": args}], ensure_ascii=False)


def _steps(env_texts):
    """动作各异（不触发动作级停滞）的轨迹，environment_response 按给定序列填充。"""
    names = [f"{a}{b}.md" for a in "abcdefgh" for b in "abcdefgh"]
    return [
        AgentStep(i, "t", _act("read_file", path=names[i - 1]), "", "wm", env)
        for i, env in enumerate(env_texts, 1)
    ]


class TestAnalyzeMetricGrowth:
    def test_flat_metrics_stalled(self):
        steps = _steps(["实战经验 100000，等级 30"] * 35)
        report = analyze_metric_growth(steps)
        assert report.tracked_keys >= 2
        assert report.is_stalled() is True
        assert any("实战经验" in key for key in report.flat_keys)

    def test_growing_metric_not_stalled(self):
        steps = _steps([f"实战经验 {100000 + i * 500}" for i in range(35)])
        assert analyze_metric_growth(steps).is_stalled() is False

    def test_money_drop_with_exp_growth_not_stalled(self):
        # 钱合法下降、经验在涨 → "无一增长"不成立，不算停滞
        steps = _steps([
            f"实战经验 {1000 + i * 100}，存款 {50000 - i * 100}" for i in range(35)
        ])
        report = analyze_metric_growth(steps)
        assert report.is_stalled() is False
        assert any("存款" in key for key in report.flat_keys)

    def test_early_growth_then_long_flat_is_stalled(self):
        # 开局涨过、后半段平坦 → 尾部窗口判定不被前期增长掩盖
        env = [f"实战经验 {1000 + i * 500}" for i in range(5)] + ["实战经验 3000"] * 30
        assert analyze_metric_growth(_steps(env)).is_stalled() is True

    def test_short_run_not_stalled(self):
        steps = _steps(["实战经验 100000"] * 10)
        assert analyze_metric_growth(steps).is_stalled() is False

    def test_no_metrics_not_stalled(self):
        steps = _steps(["你在扬州城中心。"] * 35)
        report = analyze_metric_growth(steps)
        assert report.tracked_keys == 0
        assert report.is_stalled() is False

    def test_sporadic_numbers_ignored(self):
        # 偶发数字（出现 < min_series 步）不被跟踪
        env = ["无数值反馈"] * 33 + ["错误码 404", "错误码 404"]
        assert analyze_metric_growth(_steps(env)).tracked_keys == 0


def _flat_growth_run(data_dir, run_id="r1", n=35, status="completed"):
    """动作各异、数值全程平坦的 run。"""
    rec = TraceRecorder(data_dir / "runs" / run_id)
    rec.write_run(RunTrace(session_id=run_id, task="登录成长为顶级高手",
                           task_type="interactive_env", status=status))
    for step in _steps(["实战经验 100000，等级 30"] * n):
        rec.append_step(step)
    return rec


class TestGrowthStallWeakness:
    def test_observation_carries_growth_fields(self, tmp_path):
        _flat_growth_run(tmp_path)
        obs = build_batch_from_runs([tmp_path / "runs" / "r1"]).observations[0]
        assert obs.growth_stalled is True
        assert "实战经验" in obs.growth_flat_keys

    def test_single_run_produces_weakness_despite_min_samples(self, tmp_path):
        _flat_growth_run(tmp_path)
        batch = build_batch_from_runs([tmp_path / "runs" / "r1"])
        # 动作各异 → 动作级停滞不触发，growth 信号正交存在
        steps = TraceRecorder(tmp_path / "runs" / "r1").read_steps()
        assert analyze_steps(steps).is_stalled() is False
        weaknesses = mine(batch, min_samples=3)
        growth = [w for w in weaknesses if "metric_no_growth" in w.signature]
        assert len(growth) == 1
        wk = growth[0]
        assert wk.weakness_id == "wk-growth-stall-interactive_env"
        assert wk.category == "intra_run_stall"
        assert "r1" in wk.evidence
        assert any("实战经验" in e for e in wk.evidence)  # 平坦 key 进证据

    def test_growing_run_produces_no_weakness(self, tmp_path):
        rec = TraceRecorder(tmp_path / "runs" / "r1")
        rec.write_run(RunTrace(session_id="r1", task="t",
                               task_type="interactive_env", status="completed"))
        for step in _steps([f"实战经验 {1000 + i * 500}" for i in range(35)]):
            rec.append_step(step)
        weaknesses = mine(build_batch_from_runs([tmp_path / "runs" / "r1"]))
        assert not [w for w in weaknesses if "metric_no_growth" in w.signature]

    def test_coexists_with_plan_stall(self, tmp_path):
        # 同一 run 计划级 + 数值级双停滞 → 两条签名不同的弱点
        rec = TraceRecorder(tmp_path / "runs" / "r1")
        rec.write_run(RunTrace(session_id="r1", task="t",
                               task_type="interactive_env", status="error"))
        rec.append_step(AgentStep(1, "t", _act("task_plan", steps=[
            {"step": "读文档", "status": "completed"},
            {"step": "练级", "status": "in_progress"}]), "", "", "实战经验 100000"))
        for step in _steps(["实战经验 100000"] * 60):
            step.step += 1
            rec.append_step(step)
        weaknesses = mine(build_batch_from_runs([tmp_path / "runs" / "r1"]))
        sigs = {w.signature for w in weaknesses}
        assert "stall:plan_no_progress:interactive_env" in sigs
        assert "stall:metric_no_growth:interactive_env" in sigs

    def test_attributed_to_skill(self, tmp_path):
        _flat_growth_run(tmp_path)
        weaknesses = mine(build_batch_from_runs([tmp_path / "runs" / "r1"]))
        growth = next(w for w in weaknesses if "metric_no_growth" in w.signature)
        # 签名含 "stall" → 归因引擎自动归 skill，坐标取 task_type
        attr = attribute([growth])[0]
        assert attr.asset_type == "skill"
