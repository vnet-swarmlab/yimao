"""Progress/fitness must not leak into completion consumers, including old runs."""

import json

import pytest

from sn_agent.eval.judge import ProgressJudge
from sn_agent.eval.judge_runs import judge_runs
from sn_agent.eval.outcomes import completion_verdict
from sn_agent.eval.records import EvaluationRecord, read_evaluation_records
from sn_agent.evolver.observation_builder import build_batch_from_runs
from sn_agent.evolver.replay_library import _is_successful_run
from sn_agent.runtime.trace import AgentStep, RunTrace, TraceRecorder


@pytest.mark.parametrize("status", ["llm_error", "completed"])
def test_legacy_progress_pass_is_not_completion_evidence(tmp_path, status):
    run = RunTrace(session_id="r", status=status, judge_verdict="pass",
                   judge_version="progress-judge-v2")
    TraceRecorder(tmp_path).write_run(run)
    assert completion_verdict(run) != "pass"
    assert not _is_successful_run(run)
    assert build_batch_from_runs([tmp_path]).observations[0].outcome != "pass"


def test_legacy_progress_evaluation_record_is_not_scored_completion():
    record = EvaluationRecord("e", "r", "task", "coding", "pass", 1.0,
                              "progress_objective", "progress-judge-v2")
    assert record.scope == "progress"
    assert not record.is_scored


async def test_progress_persistence_does_not_overwrite_completion_or_return_success(tmp_path):
    path = tmp_path / "runs" / "r"
    recorder = TraceRecorder(path)
    recorder.write_run(RunTrace(session_id="r", task="grow", status="llm_error",
                                task_outcome="failed", final_content="unfinished",
                                judge_verdict="fail", judge_version="completion-test"))
    for n, progress in enumerate((0.0, 1.0), 1):
        recorder.append_step(AgentStep(n, "t", "[]", "", "", "",
                                       objective_progress=progress, objective_progress_source="artifact_count"))
    judge = ProgressJudge(None, "", extractors=["objective_progress_delta"],
                           process_llm=False, reference=1)
    assert await judge_runs(["r"], tmp_path, judge) == {}
    raw = json.loads((path / "session.json").read_text())
    assert raw["judge_verdict"] == "fail"
    assert raw["task_outcome"] == "failed"
    assert raw["progress_verdict"] == "pass" and raw["progress_score"] == 1.0
    assert read_evaluation_records(path)[-1].scope == "progress"
    # Idempotent reads cannot leak the fitness verdict either.
    assert await judge_runs(["r"], tmp_path, judge) == {}
    assert await judge_runs(["r"], tmp_path, judge, include_progress=True) == {"r": "pass"}


async def test_reassessment_moves_legacy_progress_to_its_own_fields(tmp_path):
    path = tmp_path / "runs" / "r"
    recorder = TraceRecorder(path)
    recorder.write_run(RunTrace(session_id="r", task="grow", status="completed",
                                final_content="unfinished", judge_verdict="pass",
                                judge_version="progress-judge-v2"))
    for n, progress in enumerate((0.0, 1.0), 1):
        recorder.append_step(AgentStep(n, "t", "[]", "", "", "",
                                       objective_progress=progress, objective_progress_source="artifact_count"))
    judge = ProgressJudge(None, "", extractors=["objective_progress_delta"],
                           process_llm=False, reference=1)
    await judge_runs(["r"], tmp_path, judge)
    raw = json.loads((path / "session.json").read_text())
    assert "judge_verdict" not in raw
    assert raw["progress_verdict"] == "pass"
    assert not _is_successful_run(recorder.read_run())


def test_provider_quota_pause_is_unscored_not_success_or_capability_failure():
    from sn_agent.eval.records import build_evaluation_record

    run = {"status": "provider_quota_exhausted", "task_outcome": "incomplete",
           "progress_verdict": "pass", "progress_score": 1.0}
    assert completion_verdict(run) == "unknown"
    record = build_evaluation_record(run_id="r", task="t", task_type="coding",
                                     stop_reason=run["status"], error="quota exhausted")
    assert record.verdict == "unscored"
    assert not record.is_scored


def test_sentinel_separates_normal_exit_and_task_success():
    from sn_agent.evolver.sentinel import _side_metrics

    metrics = _side_metrics([{
        "status": "completed", "judge_verdict": "pass", "judge_version": "progress-judge-v2",
    }])
    assert "success_rate" not in metrics
    assert metrics["outcome_coverage"] == 0
    assert metrics["normal_exit_rate"] == 1
    assert "pass_rate" not in metrics


def test_legacy_metrics_recover_verdict_scope_without_rewriting_history(tmp_path):
    from sn_agent.evolver.sentinel import _read_ledger, _side_metrics, run_metrics_path

    recorder = TraceRecorder(tmp_path / "runs" / "r")
    recorder.write_run(RunTrace(session_id="r", status="llm_error", turns=1,
                                task_outcome="failed", judge_verdict="pass",
                                judge_version="progress-judge-v2"))
    path = run_metrics_path(tmp_path)
    path.parent.mkdir(parents=True)
    content = json.dumps({"run_id": "r", "turns": 1, "status": "llm_error", "judge_verdict": "pass"}) + "\n"
    path.write_text(content)
    rows = _read_ledger(tmp_path)
    assert rows[0]["judge_verdict"] == "fail"
    assert _side_metrics(rows)["success_rate"] == 0
    assert path.read_text() == content


def test_untraceable_legacy_metric_pass_is_not_completion(tmp_path):
    from sn_agent.evolver.sentinel import _read_ledger, _side_metrics, run_metrics_path

    path = run_metrics_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"run_id": "missing", "status": "completed", "judge_verdict": "pass"}))
    metrics = _side_metrics(_read_ledger(tmp_path))
    assert "success_rate" not in metrics
    assert metrics["outcome_coverage"] == 0
    assert "pass_rate" not in metrics
