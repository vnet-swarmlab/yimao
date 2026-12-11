"""中断 run 元信息修复测试（进化闭环鲁棒性）。"""

from __future__ import annotations

import json

from sn_agent.eval.run_recovery import recover_run_meta
from sn_agent.runtime.trace import RunTrace, TraceRecorder, TranscriptWriter


def _stub_interrupted_run(data_dir, run_id="r1"):
    """写一个中断残桩：session.json 无 task/task_type、status=running。"""
    rec = TraceRecorder(data_dir / "runs" / run_id)
    rec.write_session_meta({
        "session_id": run_id, "model": "m", "status": "running", "resumed": True,
    })
    return rec


def test_recovers_task_and_type_from_transcript(tmp_path):
    _stub_interrupted_run(tmp_path)
    # transcript 首个 user 消息 = 真实任务
    tw = TranscriptWriter(tmp_path / "transcripts", "r1")
    tw.write("user", "在远程游戏里导航并完成下一个关卡")
    tw.write("assistant", "开始")

    run = recover_run_meta(tmp_path / "runs" / "r1", tmp_path)
    assert "完成下一个关卡" in run.task
    assert run.task_type == "interactive_env"
    assert run.status == "interrupted"     # running → interrupted
    # 写回 session.json（下游 judge/mining 直接读到）
    saved = json.loads((tmp_path / "runs" / "r1" / "session.json").read_text())
    assert saved["task_type"] == "interactive_env" and saved["status"] == "interrupted"


def test_idempotent_and_no_write_when_complete(tmp_path):
    rec = TraceRecorder(tmp_path / "runs" / "r2")
    rec.write_run(RunTrace(session_id="r2", task="写个函数", task_type="coding",
                           status="completed"))
    before = (tmp_path / "runs" / "r2" / "session.json").read_text()
    run = recover_run_meta(tmp_path / "runs" / "r2", tmp_path)
    # 已完整：task/type/status 不动，且不覆盖
    assert run.task == "写个函数" and run.task_type == "coding" and run.status == "completed"
    assert (tmp_path / "runs" / "r2" / "session.json").read_text() == before


def test_redacts_recovered_task(tmp_path):
    _stub_interrupted_run(tmp_path, "r3")
    tw = TranscriptWriter(tmp_path / "transcripts", "r3")
    # transcript 已脱敏，但再验证 recover 侧的双保险
    tw.write("user", "登录 api_key=sk-abcdef1234567890abcdef1234 后开始")
    run = recover_run_meta(tmp_path / "runs" / "r3", tmp_path)
    assert "sk-abcdef1234567890" not in run.task


def test_missing_run_returns_none(tmp_path):
    assert recover_run_meta(tmp_path / "runs" / "nope", tmp_path) is None
