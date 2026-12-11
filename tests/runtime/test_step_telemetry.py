"""step 级遥测：AgentStep 新字段 / 失败分类 / hook 落盘 / checkpoint 去重 / run 目录合法性 / schema 版本。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from sn_agent.runtime.agent import WorkingMemoryHook
from sn_agent.runtime.checkpoint import CheckpointStore
from sn_agent.runtime.evidence_verifier import verify_step_references
from sn_agent.runtime.hook import AgentHookContext
from sn_agent.runtime.objective_progress import ObjectiveProgressSignal
from sn_agent.runtime.trace import (
    AgentStep,
    RunTrace,
    TraceRecorder,
    classify_failure_detail,
    is_valid_run_dir,
)
from sn_agent.runtime.working_memory import WorkingMemoryStore


class TestAgentStepTelemetryFields:
    def test_roundtrip_new_fields(self):
        step = AgentStep(
            1, "t", "act", "r", "wm", "env",
            tool_events=[{"name": "exec", "status": "ok", "detail": ""}],
            model="gpt-x", duration_ms=1234,
            usage={"input_tokens": 10, "output_tokens": 2},
        )
        loaded = AgentStep.from_json(step.to_json())
        assert loaded.tool_events == [{"name": "exec", "status": "ok", "detail": ""}]
        assert loaded.model == "gpt-x"
        assert loaded.duration_ms == 1234
        assert loaded.usage == {"input_tokens": 10, "output_tokens": 2}

    def test_old_format_line_reads_as_none(self):
        line = json.dumps({"step": 1, "timestamp": "t", "action": "a",
                           "reasoning": "", "working_memory": "", "environment_response": ""})
        loaded = AgentStep.from_json(line)
        assert loaded.tool_events is None and loaded.model is None
        assert loaded.duration_ms is None and loaded.usage is None


class TestClassifyFailureDetail:
    @pytest.mark.parametrize("detail,expected", [
        ("cancelled by watchdog", "cancelled"),
        ("command timed out after 30s", "timeout"),
        ("请求超时", "timeout"),
        ("(dangerous pattern: rm -rf)", "blocked_by_guard"),
        ("path outside working dir", "blocked_by_guard"),
        ("process exited with code -9", "nonzero_exit"),
        ("httpx.ConnectError: [SSL: CERTIFICATE_VERIFY_FAILED]", "network"),
        ("connection reset by peer", "network"),
        ("something strange happened", "other"),
    ])
    def test_categories(self, detail, expected):
        assert classify_failure_detail(detail) == expected


@pytest.mark.asyncio
async def test_hook_persists_telemetry_and_derives_failure(tmp_path):
    hook = WorkingMemoryHook(WorkingMemoryStore(tmp_path), TraceRecorder(tmp_path))
    ctx = AgentHookContext(iteration=0, messages=[])
    ctx.tool_calls = [SimpleNamespace(name="exec", arguments={"command": "ls"})]
    ctx.tool_results = ["boom"]
    ctx.tool_events = [{"name": "exec", "status": "error",
                        "detail": "process exited with code -9"}]
    ctx.model = "m1"
    ctx.llm_duration_ms = 88
    ctx.usage = {"input_tokens": 5}
    await hook.after_iteration(ctx)

    steps = TraceRecorder(tmp_path).read_steps()
    assert len(steps) == 1
    step = steps[0]
    assert step.action_status == "error"
    assert step.failure_category == "nonzero_exit"
    assert step.tool_events[0]["name"] == "exec"
    assert step.model == "m1" and step.duration_ms == 88
    assert step.usage == {"input_tokens": 5}


@pytest.mark.asyncio
async def test_hook_derives_ok_status_from_events(tmp_path):
    hook = WorkingMemoryHook(WorkingMemoryStore(tmp_path), TraceRecorder(tmp_path))
    ctx = AgentHookContext(iteration=0, messages=[])
    ctx.tool_calls = [SimpleNamespace(name="exec", arguments={})]
    ctx.tool_results = ["ok"]
    ctx.tool_events = [{"name": "exec", "status": "ok", "detail": ""}]
    await hook.after_iteration(ctx)
    step = TraceRecorder(tmp_path).read_steps()[0]
    assert step.action_status == "ok" and step.failure_category is None


@pytest.mark.asyncio
async def test_hook_uses_authoritative_context_step_after_unrecorded_round(tmp_path):
    """Loop iterations that produce no trace record must not shift evidence IDs."""

    recorder = TraceRecorder(tmp_path)
    hook = WorkingMemoryHook(WorkingMemoryStore(tmp_path), recorder, start_step=40)

    skipped = AgentHookContext(iteration=99, messages=[], step_number=41)
    await hook.after_iteration(skipped)
    assert recorder.read_steps() == []

    recorded = AgentHookContext(iteration=100, messages=[], step_number=41)
    recorded.tool_calls = [SimpleNamespace(name="exec", arguments={"command": "true"})]
    recorded.tool_results = [{"status": "exited", "exit_code": 0}]
    recorded.tool_events = [{"name": "exec", "status": "ok", "detail": "done"}]
    await hook.after_iteration(recorded)

    assert [step.step for step in recorder.read_steps()] == [41]


def test_mixed_tool_step_keeps_successful_sibling_as_evidence(tmp_path):
    recorder = TraceRecorder(tmp_path)
    recorder.append_step(AgentStep(
        step=7,
        timestamp="t",
        action="mixed tools",
        reasoning="",
        working_memory="",
        environment_response="useful output\n\nfailed output",
        action_status="failed",
        failure_category="tool_error",
        tool_events=[
            {"name": "read_file", "status": "ok", "detail": "useful output"},
            {"name": "grep", "status": "error", "detail": "failed output"},
        ],
    ))

    result = verify_step_references(recorder, [7], claim="useful output")
    assert result.verified
    assert result.references == ("step:7",)
    assert not verify_step_references(recorder, [7], claim="failed output").verified


@pytest.mark.asyncio
async def test_hook_reports_each_persisted_step_for_live_session_metadata(tmp_path):
    recorded: list[int] = []
    hook = WorkingMemoryHook(
        WorkingMemoryStore(tmp_path), TraceRecorder(tmp_path),
        on_step_recorded=recorded.append,
    )
    ctx = AgentHookContext(iteration=0, messages=[], step_number=3)
    ctx.tool_calls = [SimpleNamespace(name="exec", arguments={"command": "true"})]
    ctx.tool_results = ["ok"]
    ctx.tool_events = [{"name": "exec", "status": "ok", "detail": "ok"}]

    await hook.after_iteration(ctx)

    assert recorded == [3]


@pytest.mark.asyncio
async def test_verified_goal_event_wins_over_generic_tool_progress(tmp_path):
    hook = WorkingMemoryHook(
        WorkingMemoryStore(tmp_path), TraceRecorder(tmp_path),
        progress_signal_fn=lambda step: ObjectiveProgressSignal(
            value=1.0,
            confidence=1.0,
            source="verified_goal_completion",
            goal_ids=("goal-1",),
            evidence_refs=("step:4",),
        ),
    )
    ctx = AgentHookContext(iteration=0, messages=[], step_number=4)
    ctx.tool_calls = [SimpleNamespace(name="verification", arguments={})]
    ctx.tool_results = [{"status": "ok", "progress": 0.0, "confidence": 1.0}]
    ctx.tool_events = [{"name": "verification", "status": "ok", "detail": "ok"}]

    await hook.after_iteration(ctx)
    step = TraceRecorder(tmp_path).read_steps()[0]

    assert step.objective_progress == 1.0
    assert step.objective_progress_source == "verified_goal_completion"
    assert step.objective_event_ids == ("goal-1",)


class TestCheckpointGoalStateDedup:
    def _payload(self, i):
        return {"phase": "act", "iteration": i}

    def test_unchanged_goal_state_written_once(self, tmp_path):
        store = CheckpointStore(tmp_path)
        gs = {"tree": {"goal": "g", "children": list(range(50))}}
        store.append(self._payload(1), working_memory="w", goal_state=gs, segment_id=None)
        store.append(self._payload(2), working_memory="w", goal_state=gs, segment_id=None)
        gs2 = {"tree": {"goal": "g2"}}
        store.append(self._payload(3), working_memory="w", goal_state=gs2, segment_id=None)
        records = store.all()
        assert [r.sequence for r in records] == [1, 2, 3]
        assert records[0].goal_state is not None
        assert records[1].goal_state is None          # 未变化 → 去重
        assert records[2].goal_state == gs2           # 变化 → 落新快照

    def test_latest_goal_state_scans_backward(self, tmp_path):
        store = CheckpointStore(tmp_path)
        gs = {"tree": {"goal": "g"}}
        store.append(self._payload(1), working_memory="w", goal_state=gs, segment_id=None)
        store.append(self._payload(2), working_memory="w", goal_state=gs, segment_id=None)
        assert store.latest().goal_state is None
        assert store.latest_goal_state() == gs

    def test_new_store_resumes_sequence_and_writes_full_snapshot(self, tmp_path):
        gs = {"tree": {"goal": "g"}}
        CheckpointStore(tmp_path).append(
            self._payload(1), working_memory="w", goal_state=gs, segment_id=None
        )
        # 新进程（新实例）不知道上次指纹 → 保守写全量快照，sequence 续接
        store2 = CheckpointStore(tmp_path)
        rec = store2.append(self._payload(2), working_memory="w", goal_state=gs, segment_id=None)
        assert rec.sequence == 2
        assert rec.goal_state == gs


class TestIsValidRunDir:
    def test_valid_run_id_name(self, tmp_path):
        d = tmp_path / "20260714-090035-a72671"
        d.mkdir()
        assert is_valid_run_dir(d)

    def test_mismatched_copy_rejected(self, tmp_path):
        d = tmp_path / "220260714-090035-a72671"  # 手误拷贝：目录名与内部 id 不符
        d.mkdir()
        (d / "session.json").write_text(
            json.dumps({"session_id": "20260714-090035-a72671"}), encoding="utf-8"
        )
        assert not is_valid_run_dir(d)

    def test_dir_without_session_rejected(self, tmp_path):
        d = tmp_path / "游戏QQ群"
        d.mkdir()
        assert not is_valid_run_dir(d)

    def test_custom_name_with_matching_session_id_accepted(self, tmp_path):
        d = tmp_path / "r1"
        d.mkdir()
        (d / "session.json").write_text(json.dumps({"session_id": "r1"}), encoding="utf-8")
        assert is_valid_run_dir(d)

    def test_file_rejected(self, tmp_path):
        f = tmp_path / "20260714-090035-a72671"
        f.write_text("x", encoding="utf-8")
        assert not is_valid_run_dir(f)


class TestRunTraceSchemaVersion:
    def test_new_trace_is_v2(self):
        assert RunTrace(session_id="s").to_dict()["schema_version"] == 2

    def test_old_session_json_reads_as_v1(self):
        assert RunTrace.from_dict({"session_id": "s"}).schema_version == 1
