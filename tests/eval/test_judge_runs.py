"""方案A：离线批量 judge（judge_runs）测试。"""

import json

from sn_agent.eval.judge import Judge, JudgeVerdict
from sn_agent.eval.judge_runs import judge_runs
from sn_agent.runtime.trace import AgentStep, RunTrace, TraceRecorder


class _CannedJudge(Judge):
    def __init__(self, verdict="pass", version="j-v1"):
        self._verdict = verdict
        self._version = version
        self.calls = 0

    @property
    def version(self):
        return self._version

    async def evaluate(self, sample):
        self.calls += 1
        return JudgeVerdict(
            sample.task_id, sample.task_type, self._verdict, 1.0, "", self._version,
        )


def _make_run(data_dir, run_id, final_content="答案", **extra):
    rec = TraceRecorder(data_dir / "runs" / run_id)
    rec.write_run(RunTrace(
        session_id=run_id, task="做点事", task_type="qa",
        status="completed", final_content=final_content, **extra,
    ))
    return rec


class TestJudgeRuns:
    async def test_judges_and_writes_back(self, tmp_path):
        _make_run(tmp_path, "r1")
        judge = _CannedJudge("pass")
        verdicts = await judge_runs(["r1"], tmp_path, judge)
        assert verdicts == {"r1": "pass"}
        # 写回 session.json
        raw = json.loads((tmp_path / "runs" / "r1" / "session.json").read_text())
        assert raw["judge_verdict"] == "pass" and raw["judge_version"] == "j-v1"

    async def test_idempotent_same_version(self, tmp_path):
        _make_run(tmp_path, "r1", judge_verdict="fail", judge_version="j-v1")
        judge = _CannedJudge("pass")
        verdicts = await judge_runs(["r1"], tmp_path, judge)
        assert verdicts == {"r1": "fail"}  # 复用已有判定
        assert judge.calls == 0            # 没有重复花钱

    async def test_force_rejudges(self, tmp_path):
        _make_run(tmp_path, "r1", judge_verdict="fail", judge_version="j-v1")
        judge = _CannedJudge("pass")
        verdicts = await judge_runs(["r1"], tmp_path, judge, force=True)
        assert verdicts == {"r1": "pass"} and judge.calls == 1

    async def test_falls_back_to_tail_trajectory(self, tmp_path):
        rec = _make_run(tmp_path, "r1", final_content=None)
        rec.append_step(AgentStep(1, "t", "look", "r", "wm", "你在广场上"))
        judge = _CannedJudge("pass")
        verdicts = await judge_runs(["r1"], tmp_path, judge)
        assert verdicts == {"r1": "pass"}  # 用末尾轨迹判分

    async def test_skips_missing_or_empty_runs(self, tmp_path):
        # 无 session.json 与 无任何内容 的 run 都跳过
        (tmp_path / "runs" / "empty").mkdir(parents=True)
        _make_run(tmp_path, "no-content", final_content=None)
        judge = _CannedJudge("pass")
        verdicts = await judge_runs(["missing", "empty", "no-content"], tmp_path, judge)
        assert verdicts == {}

    async def test_skip_error_verdicts_not_written(self, tmp_path):
        # skip_error_verdicts=True：error 判定不写回（自动判分宁缺毋滥）
        _make_run(tmp_path, "r1")
        judge = _CannedJudge("error")
        verdicts = await judge_runs(["r1"], tmp_path, judge, skip_error_verdicts=True)
        assert verdicts == {}
        raw = json.loads((tmp_path / "runs" / "r1" / "session.json").read_text())
        assert raw.get("judge_verdict") is None


class TestAutoJudgeRun:
    """run 收尾自动客观判分（零 LLM fitness）。"""

    def _step(self, n, progress):
        return AgentStep(n, "t", f"act{n}", "r", "wm", "env",
                         objective_progress=progress, objective_progress_source="verified_goal_completion",
                         objective_event_ids=(f"g{n}",) if progress >= 0.3 else (),
                         objective_evidence_refs=("step:1",) if progress >= 0.3 else (),
                         reward_signal_confidence=1.0)

    def test_writes_verdict_when_signal_present(self, tmp_path):
        from sn_agent.config.schema import Config
        from sn_agent.eval.judge_runs import auto_judge_run
        rec = _make_run(tmp_path, "r1")
        # 进度 0→0.6，reference=1.0 归一 0.6 ≥ 阈值 0.3 → pass
        rec.append_step(self._step(1, 0.0))
        rec.append_step(self._step(2, 0.6))
        note = auto_judge_run("r1", tmp_path, Config())
        assert note == "进度评测：pass（不代表任务完成）"
        raw = json.loads((tmp_path / "runs" / "r1" / "session.json").read_text())
        assert raw["progress_verdict"] == "pass"
        assert raw["progress_version"].startswith("progress-judge")
        assert raw["progress_score"] == 0.5
        assert raw.get("judge_verdict") is None

    def test_no_signal_writes_nothing(self, tmp_path):
        from sn_agent.config.schema import Config
        from sn_agent.eval.judge_runs import auto_judge_run
        rec = _make_run(tmp_path, "r1")
        rec.append_step(AgentStep(1, "t", "look", "r", "wm", "env"))  # 无 objective_progress
        note = auto_judge_run("r1", tmp_path, Config())
        assert note is None
        raw = json.loads((tmp_path / "runs" / "r1" / "session.json").read_text())
        assert raw.get("judge_verdict") is None  # 宁缺毋滥

    def test_below_threshold_fails(self, tmp_path):
        from sn_agent.config.schema import Config
        from sn_agent.eval.judge_runs import auto_judge_run
        rec = _make_run(tmp_path, "r1")
        rec.append_step(self._step(1, 0.0))
        rec.append_step(self._step(2, 0.1))  # 归一 0.1 < 0.3 → fail
        note = auto_judge_run("r1", tmp_path, Config())
        assert note == "进度评测：fail（不代表任务完成）"

    def test_swallows_exceptions(self, tmp_path):
        from sn_agent.eval.judge_runs import auto_judge_run
        # config 为 None → 内部 AttributeError → 吞掉返回 None，不抛
        assert auto_judge_run("r1", tmp_path, None) is None

    def _plan_action(self, *steps_status):
        return json.dumps([{"tool": "task_plan", "arguments": {"steps": [
            {"step": text, "status": status} for text, status in steps_status
        ]}}], ensure_ascii=False)

    def test_subgoal_extractor_backstop(self, tmp_path):
        """objective_progress 缺失时，task_plan 完成子目标兜底产出 fitness。"""
        from sn_agent.config.schema import Config
        from sn_agent.eval.judge_runs import auto_judge_run
        rec = _make_run(tmp_path, "r1")
        rec.append_step(AgentStep(1, "t", self._plan_action(
            ("探路", "completed"), ("练级", "in_progress")), "r", "wm", "env"))
        note = auto_judge_run("r1", tmp_path, Config())
        assert note is None

    def test_plan_used_but_zero_completed_fails(self, tmp_path):
        """用了 task_plan 但零完成 → 有效的 fail 信号（忙而不达）。"""
        from sn_agent.config.schema import Config
        from sn_agent.eval.judge_runs import auto_judge_run
        rec = _make_run(tmp_path, "r1")
        rec.append_step(AgentStep(1, "t", self._plan_action(
            ("探路", "in_progress")), "r", "wm", "env"))
        note = auto_judge_run("r1", tmp_path, Config())
        assert note is None

    def test_multi_turn_refreshes_own_verdict(self, tmp_path):
        """多轮同 run:自家判定按最新轨迹刷新(第1轮 fail → 第2轮完成子目标 → pass)。"""
        from sn_agent.config.schema import Config
        from sn_agent.eval.judge_runs import auto_judge_run
        rec = _make_run(tmp_path, "r1")
        rec.append_step(AgentStep(1, "t", self._plan_action(("探路", "in_progress")),
                                  "r", "wm", "env"))
        assert auto_judge_run("r1", tmp_path, Config()) is None
        rec.append_step(AgentStep(2, "t", self._plan_action(("探路", "completed")),
                                  "r", "wm", "env"))
        assert auto_judge_run("r1", tmp_path, Config()) is None

    def test_does_not_overwrite_stronger_judge(self, tmp_path):
        """别家判定(llm-judge)不被自动客观判分覆盖。"""
        from sn_agent.config.schema import Config
        from sn_agent.eval.judge_runs import auto_judge_run
        rec = _make_run(tmp_path, "r1", judge_verdict="fail", judge_version="llm-judge-v0")
        rec.append_step(AgentStep(1, "t", self._plan_action(("探路", "completed")),
                                  "r", "wm", "env"))
        auto_judge_run("r1", tmp_path, Config())
        raw = json.loads((tmp_path / "runs" / "r1" / "session.json").read_text())
        assert raw["judge_verdict"] == "fail"           # llm 判定保留
        assert raw["judge_version"] == "llm-judge-v0"
