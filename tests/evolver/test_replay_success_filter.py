"""replay 基准只取成功轨迹。

gate 比的是「候选决策与录制动作的匹配率」。若录制里含着正在修的毛病,一条真正
管用的规则会偏离录制、反而被判更差——gate 对它要修的失败模式是反向的。
"""

from __future__ import annotations

from sn_agent.evolver.replay_library import collect_replays
from sn_agent.runtime.trace import (
    AgentStep,
    RunTrace,
    SegmentTrace,
    TraceRecorder,
    utc_now_iso,
)


def _write_run(data_dir, run_id, *, status="completed", judge_verdict=None,
               task_type="interactive_env", task_outcome=None, judge_version=None):
    recorder = TraceRecorder(data_dir / "runs" / run_id)
    recorder.write_run(RunTrace(
        session_id=run_id, task="任务", task_type=task_type, status=status,
        judge_verdict=judge_verdict,
        task_outcome=task_outcome, judge_version=judge_version,
    ))
    for n in (1, 2):
        recorder.append_step(AgentStep(
            step=n, timestamp=utc_now_iso(), action=f"act-{n}", reasoning="",
            working_memory=f"wm-{n}", environment_response=f"env-{n}",
            segment_id="seg-1",
        ))
    recorder.upsert_segment(SegmentTrace("seg-1", "goal", 1, end_step=2))
    return recorder


def _runs_of(library):
    return {sid.split("/")[0] for sid in library.segment_ids()}


class TestSuccessFilter:
    def test_interrupted_run_excluded(self, tmp_path):
        """卡死/中断的轨迹正是弱点来源,不能当「正确做法」的标尺。"""
        _write_run(tmp_path, "r-ok", status="completed", task_outcome="succeeded")
        _write_run(tmp_path, "r-bad", status="interrupted")
        assert _runs_of(collect_replays(tmp_path)) == {"r-ok"}

    def test_max_iterations_run_excluded(self, tmp_path):
        _write_run(tmp_path, "r-ok", status="completed", task_outcome="succeeded")
        _write_run(tmp_path, "r-loop", status="max_iterations")
        assert _runs_of(collect_replays(tmp_path)) == {"r-ok"}

    def test_judge_fail_overrides_completed_status(self, tmp_path):
        """跑完了但 judge 判没做成——正是要排除的那类。"""
        _write_run(tmp_path, "r-pass", status="completed", judge_verdict="pass")
        _write_run(tmp_path, "r-fail", status="completed", judge_verdict="fail")
        assert _runs_of(collect_replays(tmp_path)) == {"r-pass"}

    def test_judge_pass_on_interrupted_still_counts(self, tmp_path):
        """judge 判过就以 judge 为准,比 status 更权威。"""
        _write_run(tmp_path, "r", status="interrupted", judge_verdict="pass")
        assert _runs_of(collect_replays(tmp_path)) == {"r"}

    def test_opt_out_restores_all_runs(self, tmp_path):
        _write_run(tmp_path, "r-ok", status="completed")
        _write_run(tmp_path, "r-bad", status="interrupted")
        lib = collect_replays(tmp_path, require_success=False)
        assert _runs_of(lib) == {"r-ok", "r-bad"}

    def test_no_successful_run_yields_empty_library(self, tmp_path):
        """筛不出成功轨迹时返回空库,调用方按「无 replay 数据」弃权——
        这比拿失败轨迹当标尺去否决正确修复要安全。"""
        _write_run(tmp_path, "r-bad", status="interrupted")
        assert collect_replays(tmp_path).segment_ids() == []

    def test_progress_pass_never_makes_failed_or_unverified_run_a_baseline(self, tmp_path):
        for status in ("llm_error", "completed"):
            _write_run(tmp_path, status, status=status, judge_verdict="pass",
                       judge_version="progress-judge-v2")
        assert collect_replays(tmp_path).segment_ids() == []

    def test_clean_stop_without_evidence_is_not_success(self, tmp_path):
        _write_run(tmp_path, "r", status="completed")
        assert collect_replays(tmp_path).segment_ids() == []

    def test_stored_task_failure_cannot_be_overridden_by_pass(self, tmp_path):
        _write_run(tmp_path, "r", judge_verdict="pass", task_outcome="failed")
        assert collect_replays(tmp_path).segment_ids() == []
