"""P2⑤：label 数据收集 + 校准状态落盘 + judge verdict 闸门。"""

from __future__ import annotations

import json

from sn_agent.eval.calibration import (
    AgreementReport,
    AgreementStat,
    judge_verdicts_usable,
    save_status,
    status_path,
)
from sn_agent.eval.dataset import append_sample, collect_unlabeled_runs, load_labeled_samples


def _write_run(data_dir, run_id: str, *, finished: bool = True, task: str = "去扬州打铁") -> None:
    run_dir = data_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    session = {
        "session_id": run_id, "task": task, "task_type": "interactive_env",
        "status": "completed", "final_content": "已完成打铁",
    }
    if finished:
        session["finished_at"] = "2026-07-13T00:00:00"
    (run_dir / "session.json").write_text(json.dumps(session), encoding="utf-8")


def _report(rate_agree: int, n: int) -> AgreementReport:
    stat = AgreementStat("interactive_env", n=n, agree=rate_agree)
    return AgreementReport(
        by_task_type={"interactive_env": stat},
        overall=AgreementStat("__overall__", n=n, agree=rate_agree),
    )


def test_collect_unlabeled_runs_skips_labeled_and_unfinished(tmp_path):
    data_dir = tmp_path / "data"
    _write_run(data_dir, "r1")
    _write_run(data_dir, "r2")
    _write_run(data_dir, "r3", finished=False)
    dataset = tmp_path / "calibration.jsonl"
    append_sample(dataset, {"task_id": "r1", "task": "t", "candidate": "c",
                            "task_type": "interactive_env", "human_verdict": "pass"})

    pending = collect_unlabeled_runs(data_dir, dataset, limit=10)
    assert [p["task_id"] for p in pending] == ["r2"]
    assert pending[0]["candidate"] == "已完成打铁" and pending[0]["_status"] == "completed"


def test_collect_respects_limit_newest_first(tmp_path):
    data_dir = tmp_path / "data"
    for i in range(4):
        _write_run(data_dir, f"r{i}")
    pending = collect_unlabeled_runs(data_dir, tmp_path / "none.jsonl", limit=2)
    assert [p["task_id"] for p in pending] == ["r3", "r2"]


def test_append_sample_roundtrips_with_loader(tmp_path):
    dataset = tmp_path / "calibration.jsonl"
    append_sample(dataset, {"task_id": "r1", "task": "任务", "candidate": "输出",
                            "task_type": "interactive_env", "reference": None, "human_verdict": "fail"})
    samples, labels = load_labeled_samples(dataset)
    assert samples[0].task_id == "r1" and labels == {"r1": "fail"}


def test_judge_gate_no_status_file(tmp_path):
    usable, reason = judge_verdicts_usable(tmp_path)
    assert usable is False and "无校准记录" in reason


def test_judge_gate_below_threshold(tmp_path):
    save_status(tmp_path, _report(rate_agree=3, n=6), threshold=0.85)  # 50%
    usable, reason = judge_verdicts_usable(tmp_path)
    assert usable is False and "未达阈值" in reason


def test_judge_gate_passes_when_calibrated(tmp_path):
    save_status(tmp_path, _report(rate_agree=9, n=10), threshold=0.85)  # 90%
    usable, reason = judge_verdicts_usable(tmp_path)
    assert usable is True and "达标" in reason
    status = json.loads(status_path(tmp_path).read_text(encoding="utf-8"))
    assert status["ok"] is True and status["by_task_type"]["interactive_env"]["n"] == 10
