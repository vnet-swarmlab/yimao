import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from sn_agent.runtime.goal.model_transport import MeteredGoalProvider
from sn_agent.runtime.llm_usage_monitor import (
    LLMUsageRecorder,
    active_recorder,
    build_usage_data,
    classify_caller,
    usage_category,
    usage_recording,
)
from sn_agent.runtime.providers.base import LLMProvider, LLMResponse


def flushed_usage(recorder: LLMUsageRecorder) -> dict:
    assert recorder.flush(), "background ledger did not drain"
    return build_usage_data(recorder.run_dir)


class RetryProvider(LLMProvider):
    def __init__(self):
        super().__init__()
        self.calls = 0

    async def chat(self, messages, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                content="request timed out", finish_reason="error",
                error_kind="timeout",
                usage={"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
            )
        return LLMResponse(
            content="ok", usage={"prompt_tokens": 20, "completion_tokens": 5,
                                 "total_tokens": 25, "cached_tokens": 8},
        )

    def get_default_model(self):
        return "test-model"


def test_scoped_category_restores_after_nested_call():
    assert classify_caller("main") == "action"
    # Action 的上下文摘要、状态快照、上下文排序算 Action；其余未归类来源算「其他」。
    assert classify_caller("summary") == classify_caller("status") == "action"
    assert classify_caller("evolver") == "other"
    with usage_category("goal"):
        assert classify_caller("main") == "goal"
        with usage_category("memory_read"):
            assert classify_caller("main") == "memory_read"
        assert classify_caller("main") == "goal"
    assert classify_caller("main") == "action"


@pytest.mark.asyncio
async def test_cancelled_provider_attempt_is_visible_without_changing_cancellation(tmp_path):
    class CancelProvider(RetryProvider):
        async def chat(self, messages, **kwargs):
            raise asyncio.CancelledError

    recorder = LLMUsageRecorder(tmp_path)
    provider = CancelProvider()
    provider.usage_monitor = recorder
    with pytest.raises(asyncio.CancelledError):
        await provider.chat_with_retry([{"role": "user", "content": "stop"}], caller="main")
    data = flushed_usage(recorder)
    assert data["totals"]["calls"] == 1
    assert data["totals"]["failed_calls"] == 1
    assert data["totals"]["duration_known_calls"] == 1
    assert data["by_error"][0]["kind"] == "cancelled"
    assert data["totals"]["unknown_usage_calls"] == 1


@pytest.mark.asyncio
async def test_retry_attempts_are_counted_once_each_and_usage_is_not_double_counted(tmp_path):
    recorder = LLMUsageRecorder(tmp_path)
    provider = RetryProvider()
    provider.usage_monitor = recorder
    provider._CHAT_RETRY_DELAYS = (0,)
    with usage_category("goal"):
        response = await provider.chat_with_retry(
            [{"role": "user", "content": "test"}], model="test-model", caller="main",
        )
    assert response.usage["total_tokens"] == 35
    data = flushed_usage(recorder)
    assert data["totals"]["calls"] == 2
    assert data["totals"]["total_tokens"] == 35
    assert data["totals"]["cached_tokens"] == 8
    assert data["by_model"] == [{"model": "test-model", "calls": 2, "total_tokens": 35}]
    assert data["totals"]["failed_calls"] == 1
    assert data["totals"]["duration_known_calls"] == 2
    assert data["by_error"][0]["kind"] == "timeout"
    assert data["coverage"]["live_attempts"] == 2
    assert next(row for row in data["categories"] if row["key"] == "goal")["token_percent"] == 100
    rows = [json.loads(line) for line in recorder.path.read_text().splitlines()]
    assert [row["attempt"] for row in rows] == [1, 2]
    assert all("content" not in row and "messages" not in row for row in rows)


@pytest.mark.asyncio
async def test_goal_transport_scopes_shared_action_provider(tmp_path):
    recorder = LLMUsageRecorder(tmp_path)
    provider = RetryProvider()
    provider.calls = 1  # The next call succeeds without a retry.
    provider.usage_monitor = recorder
    driver = SimpleNamespace(_check_budget=lambda: None, _consume_usage=lambda usage: None)
    goal = MeteredGoalProvider(provider, driver)
    await goal.chat_stream_with_retry(
        [{"role": "user", "content": "goal"}], model="test-model", caller="main",
    )
    assert next(row for row in flushed_usage(recorder)["categories"]
                if row["key"] == "goal")["calls"] == 1


@pytest.mark.asyncio
async def test_monitor_failure_cannot_change_provider_result():
    provider = RetryProvider()
    provider.calls = 1

    def broken_monitor(**kwargs):
        raise OSError("telemetry disk unavailable")

    provider.usage_monitor = SimpleNamespace(record=broken_monitor)
    response = await provider.chat_with_retry(
        [{"role": "user", "content": "continue"}], caller="main",
    )
    assert response.content == "ok"


def test_memory_read_write_action_other_and_percentages(tmp_path):
    recorder = LLMUsageRecorder(tmp_path)
    for category, caller, tokens in (
        ("memory_read", "main", 10),
        ("memory_write", "main", 20),
        ("action", "main", 30),
        ("other", "status", 40),
    ):
        with usage_category(category):
            recorder.record(caller=caller, model="test", attempt=1, finish_reason="stop",
                            usage={"prompt_tokens": tokens - 1, "completion_tokens": 1})
    data = flushed_usage(recorder)
    assert data["totals"]["calls"] == 4
    assert data["totals"]["total_tokens"] == 100
    assert {row["key"]: row["token_percent"] for row in data["categories"]} == {
        "goal": 0, "memory_read": 10, "memory_write": 20, "action": 30, "curator": 0, "other": 40,
    }


def test_elapsed_time_and_error_reasons_are_aggregated_from_async_rows(tmp_path):
    recorder = LLMUsageRecorder(tmp_path)
    with usage_category("goal"):
        recorder.record(caller="consult", model="model-a", attempt=1,
                        finish_reason="error", error_kind="timeout",
                        error_status_code=504, duration_ms=120,
                        usage={"prompt_tokens": 10, "completion_tokens": 0})
        recorder.record(caller="consult", model="model-a", attempt=2,
                        finish_reason="stop", duration_ms=280,
                        usage={"prompt_tokens": 10, "completion_tokens": 5})
    recorder.record(caller="main", model="model-b", attempt=1,
                    finish_reason="error", error_kind="connection",
                    duration_ms=None, usage={})
    data = flushed_usage(recorder)

    assert data["totals"]["calls"] == 3
    assert data["totals"]["failed_calls"] == 2
    assert data["totals"]["duration_ms"] == 400
    assert data["totals"]["duration_known_calls"] == 2
    assert data["totals"]["avg_duration_ms"] == 200
    assert data["coverage"]["duration_missing_calls"] == 1
    goal = next(row for row in data["categories"] if row["key"] == "goal")
    assert goal["failed_calls"] == 1
    assert goal["failure_rate_percent"] == 50
    assert goal["avg_duration_ms"] == 200
    assert {row["kind"]: row["calls"] for row in data["by_error"]} == {
        "timeout": 1, "connection": 1,
    }
    timeout = next(row for row in data["by_error"] if row["kind"] == "timeout")
    assert timeout["status_code"] == 504
    assert timeout["known_tokens"] == 10
    assert timeout["avg_duration_ms"] == 120
    assert timeout["category"] == "goal"
    assert timeout["caller"] == "consult"
    rows = [json.loads(line) for line in recorder.path.read_text().splitlines()]
    assert all("content" not in row and "messages" not in row for row in rows)


def test_failed_calls_are_split_by_calling_source(tmp_path):
    recorder = LLMUsageRecorder(tmp_path)
    with usage_category("goal"):
        for caller in ("consult", "observer"):
            recorder.record(caller=caller, model="test", attempt=1,
                            finish_reason="error", error_kind="timeout", usage={})
    errors = flushed_usage(recorder)["by_error"]
    assert {(row["category"], row["caller"], row["kind"], row["calls"])
            for row in errors} == {
                ("goal", "consult", "timeout", 1),
                ("goal", "observer", "timeout", 1),
            }


def test_task_execution_duration_excludes_paused_gap_and_llm_latency(tmp_path):
    session_path = tmp_path / "session.json"
    session_path.write_text('{"run_status":"running"}', encoding="utf-8")
    recorder = LLMUsageRecorder(tmp_path)
    recorder.record_task_timing("start", "segment-a")
    live = flushed_usage(recorder)
    assert live["task_timing"]["source"] == "recorded"
    assert live["task_timing"]["running"] is True
    # Action may publish "finished" while Goal review is still executing.
    session_path.write_text('{"run_status":"finished"}', encoding="utf-8")
    assert build_usage_data(tmp_path)["task_timing"]["running"] is True
    recorder.record(caller="main", model="test", attempt=1,
                    finish_reason="stop", duration_ms=5000, usage={})
    recorder.record_task_timing("end", "segment-a", duration_ms=125)
    session_path.write_text('{"run_status":"paused"}', encoding="utf-8")
    paused = flushed_usage(recorder)
    assert paused["task_timing"] == {
        "duration_ms": 125, "source": "recorded", "running": False,
        "completed_intervals": 1,
    }
    assert paused["totals"]["duration_ms"] == 5000
    time.sleep(0.01)
    assert build_usage_data(tmp_path)["task_timing"]["duration_ms"] == 125
    recorder.record_task_timing("start", "segment-b")
    recorder.record_task_timing("end", "segment-b", duration_ms=75)
    assert flushed_usage(recorder)["task_timing"]["duration_ms"] == 200


def test_unclosed_timing_segment_stops_growing_when_recorder_closes(tmp_path):
    recorder = LLMUsageRecorder(tmp_path)
    recorder.record_task_timing("start", "orphan")
    assert flushed_usage(recorder)["task_timing"]["running"] is True
    assert recorder.close()
    stopped = build_usage_data(tmp_path)["task_timing"]
    assert stopped["running"] is False
    assert stopped["source"] == "recorded_partial"


def test_legacy_task_timing_is_estimated_or_marked_partial(tmp_path):
    session_path = tmp_path / "session.json"
    session_path.write_text(json.dumps({
        "started_at": "2026-09-24T10:00:00Z",
        "finished_at": "2026-09-24T10:03:00Z",
        "run_status": "paused", "resumed": False,
    }), encoding="utf-8")
    assert build_usage_data(tmp_path)["task_timing"] == {
        "duration_ms": 180000, "source": "session_estimate", "running": False,
        "completed_intervals": 0,
    }
    session_path.write_text(json.dumps({
        "started_at": "2026-09-24T10:02:00Z",
        "finished_at": "2026-09-24T10:03:00Z",
        "run_status": "paused", "resumed": True,
    }), encoding="utf-8")
    assert build_usage_data(tmp_path)["task_timing"]["source"] == "unavailable"
    recorder = LLMUsageRecorder(tmp_path)
    recorder.record(caller="main", model="test", attempt=1,
                    finish_reason="stop", usage={})
    recorder.record_task_timing("start", "new-segment")
    recorder.record_task_timing("end", "new-segment", duration_ms=700)
    partial = flushed_usage(recorder)["task_timing"]
    assert partial["duration_ms"] == 700
    assert partial["source"] == "recorded_partial"


@pytest.mark.asyncio
async def test_session_send_emits_execution_end_even_on_failure(tmp_path):
    from sn_agent.runtime.agent import AgentSession

    recorder = LLMUsageRecorder(tmp_path)

    class FailingDriver:
        async def send(self, *args, **kwargs):
            raise RuntimeError("task failed")

    session = AgentSession()
    session._usage_monitor, session._goal_driver = recorder, FailingDriver()
    with pytest.raises(RuntimeError, match="task failed"):
        await session.send("task")
    assert flushed_usage(recorder)["task_timing"]["completed_intervals"] == 1
    assert flushed_usage(recorder)["totals"]["calls"] == 0


@pytest.mark.asyncio
async def test_provider_exception_is_counted_without_changing_response_contract(tmp_path):
    class RaisingProvider(RetryProvider):
        async def chat(self, messages, **kwargs):
            raise RuntimeError("secret request content must not be logged")

    recorder = LLMUsageRecorder(tmp_path)
    provider = RaisingProvider()
    provider.usage_monitor = recorder
    response = await provider.chat_with_retry(
        [{"role": "user", "content": "private"}], caller="main",
    )
    assert response.finish_reason == "error"
    data = flushed_usage(recorder)
    assert data["totals"]["calls"] == data["totals"]["failed_calls"] == 1
    # _safe_chat 不为监控改写 error_kind（它参与重试判定与上下文），未知类型如实记为 unknown。
    assert data["by_error"][0]["kind"] == "unknown"
    assert data["totals"]["duration_known_calls"] == 1
    assert "secret request content" not in recorder.path.read_text()


@pytest.mark.asyncio
async def test_protocol_validation_exception_is_counted_once_and_reraised(tmp_path):
    class InvalidProvider(RetryProvider):
        def _validate_response_protocol(self, response, messages, *, reasoning_effort=None):
            raise ValueError("private validation detail")

    recorder = LLMUsageRecorder(tmp_path)
    provider = InvalidProvider()
    provider.calls = 1  # Chat succeeds; protocol validation then raises.
    provider.usage_monitor = recorder
    with pytest.raises(ValueError, match="private validation detail"):
        await provider.chat_with_retry([{"role": "user", "content": "private"}], caller="main")
    data = flushed_usage(recorder)
    assert data["totals"]["calls"] == data["totals"]["failed_calls"] == 1
    assert data["by_error"][0]["kind"] == "valueerror"
    assert "private validation detail" not in recorder.path.read_text()


def test_historical_mixed_bucket_does_not_assign_all_tokens_to_errors(tmp_path):
    ledger = tmp_path / "llm_usage.jsonl"
    ledger.write_text(json.dumps({
        "source": "legacy", "category": "goal", "caller": "historical",
        "status": "historical", "calls": 3, "failed_calls": 1,
        "usage": {"total_tokens": 90},
    }) + "\n", encoding="utf-8")
    data = build_usage_data(tmp_path)
    assert data["by_error"][0]["kind"] == "historical/unknown"
    assert data["by_error"][0]["calls"] == 1
    assert data["by_error"][0]["known_tokens"] == 0
    assert data["coverage"]["duration_missing_calls"] == 3


def test_error_kind_does_not_persist_arbitrary_provider_text(tmp_path):
    recorder = LLMUsageRecorder(tmp_path)
    recorder.record(caller="main", model="test", attempt=1, finish_reason="error",
                    error_kind="secret-key-12345", error_status_code=999,
                    duration_ms=7, usage={})
    data = flushed_usage(recorder)
    assert data["by_error"][0]["kind"] == "other"
    assert data["by_error"][0]["status_code"] is None
    assert "secret-key-12345" not in recorder.path.read_text()


def test_resume_backfills_old_run_once_and_labels_estimate(tmp_path):
    (tmp_path / "history.jsonl").write_text(json.dumps({
        "model": "test", "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }) + "\n", encoding="utf-8")
    (tmp_path / "goal_model_attempts.jsonl").write_text(json.dumps({
        "finish_reason": "stop", "usage": {"prompt_tokens": 15, "completion_tokens": 5},
    }) + "\n", encoding="utf-8")
    (tmp_path / "task_memory_events.jsonl").write_text("\n".join(json.dumps(row) for row in (
        {"model_operation": "query", "model_invoked": True,
         "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
        {"model_operation": "curate", "model_invoked": True,
         "usage": {"prompt_tokens": 4, "completion_tokens": 1}},
    )) + "\n", encoding="utf-8")
    first = LLMUsageRecorder(tmp_path)
    second = LLMUsageRecorder(tmp_path)
    assert first.path == second.path
    assert first.flush() and second.flush()
    data = build_usage_data(tmp_path)
    assert data["totals"]["calls"] == 4
    assert data["totals"]["total_tokens"] == 40
    assert data["coverage"]["historical_estimated_calls"] == 4
    assert data["totals"]["duration_known_calls"] == 0
    assert data["coverage"]["duration_missing_calls"] == 4
    assert len(first.path.read_text().splitlines()) == 4
    second.record(caller="main", model="new", attempt=1, finish_reason="stop",
                  usage={"prompt_tokens": 6, "completion_tokens": 4})
    resumed = flushed_usage(second)
    assert resumed["totals"]["calls"] == 5
    assert resumed["totals"]["total_tokens"] == 50
    assert resumed["coverage"]["live_attempts"] == 1
    assert resumed["coverage"]["historical_estimated_calls"] == 4


def test_empty_run_and_missing_provider_usage_are_explicit(tmp_path):
    assert build_usage_data(tmp_path)["totals"]["calls"] == 0
    recorder = LLMUsageRecorder(tmp_path)
    recorder.record(caller="status", model=None, attempt=1, finish_reason="error", usage={})
    data = flushed_usage(recorder)
    assert data["totals"]["calls"] == 1
    assert data["totals"]["unknown_usage_calls"] == 1
    assert data["totals"]["total_tokens"] == 0


def test_dashboard_tolerates_malformed_live_line(tmp_path):
    path = tmp_path / "llm_usage.jsonl"
    path.write_text('{"calls":"bad","usage":{"total_tokens":"bad"}}\nnot-json\n',
                    encoding="utf-8")
    assert build_usage_data(tmp_path)["totals"]["calls"] == 0


@pytest.mark.asyncio
async def test_providers_created_during_session_fall_back_to_session_ledger(tmp_path):
    """Goal 观察器这类运行中新建、未挂 monitor 的 provider 也要计入；运行结束后的调用不计。"""
    for name in ("session", "explicit"):
        (tmp_path / name).mkdir()
    ledger = LLMUsageRecorder(tmp_path / "session")
    explicit = LLMUsageRecorder(tmp_path / "explicit")
    driver = SimpleNamespace(_check_budget=lambda: None, _consume_usage=lambda usage: None)
    observer, pinned = RetryProvider(), RetryProvider()
    observer.calls = pinned.calls = 1  # 下一次直接成功
    pinned.usage_monitor = explicit
    with usage_recording(ledger):
        await MeteredGoalProvider(observer, driver).chat_stream_with_retry(
            [{"role": "user", "content": "observe"}], caller="goal_progress_reply",
        )
        # 显式挂载的 monitor 优先，不会重复记到会话台账。
        await pinned.chat_with_retry([{"role": "user", "content": "pinned"}], caller="main")
    # 作用域外发起的调用（如本轮结束后的自动进化）不计入。
    late = RetryProvider()
    late.calls = 1
    await late.chat_with_retry([{"role": "user", "content": "evolve"}], caller="evolver")
    data = flushed_usage(ledger)
    assert data["totals"]["calls"] == 1
    assert next(row for row in data["categories"] if row["key"] == "goal")["calls"] == 1
    assert flushed_usage(explicit)["totals"]["calls"] == 1


@pytest.mark.asyncio
async def test_background_task_started_in_session_keeps_its_ledger(tmp_path):
    """会话内创建的后台任务（观察器、记忆队列）在本轮返回后完成，仍记入本会话台账。"""
    ledger = LLMUsageRecorder(tmp_path)
    provider = RetryProvider()
    provider.calls = 1
    release = asyncio.Event()

    async def observe():
        await release.wait()
        await provider.chat_with_retry([{"role": "user", "content": "later"}], caller="summary")

    with usage_recording(ledger):
        task = asyncio.create_task(observe())
    release.set()
    await task
    assert flushed_usage(ledger)["totals"]["calls"] == 1


@pytest.mark.asyncio
async def test_agent_session_send_scopes_ledger_and_subagents_inherit(tmp_path):
    from sn_agent.runtime.agent import AgentSession

    ledger = LLMUsageRecorder(tmp_path)
    seen = []

    class Driver:
        async def send(self, text, **kwargs):
            seen.append(active_recorder())
            return text

    root, child = AgentSession(), AgentSession()
    root._usage_monitor, root._goal_driver = ledger, Driver()
    child._goal_driver = Driver()  # 子代理会话自身没有台账，继承父会话的作用域。
    with usage_recording(ledger):
        assert await child.send("sub") == "sub"
    assert await root.send("task") == "task"
    assert seen == [ledger, ledger]
    assert active_recorder() is None


def test_dashboard_reads_only_new_complete_lines(tmp_path):
    """看板增量读取：半行不计，补全后只计一次；文件被替换时从头重算。"""
    ledger = tmp_path / "llm_usage.jsonl"
    line = json.dumps({"category": "action", "caller": "main", "calls": 1,
                       "usage": {"prompt_tokens": 9, "completion_tokens": 1}, "source": "live"})
    ledger.write_text(line + "\n" + line[:20], encoding="utf-8")
    assert build_usage_data(tmp_path)["totals"]["calls"] == 1
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(line[20:] + "\n")
    data = build_usage_data(tmp_path)
    assert data["totals"]["calls"] == 2 and data["totals"]["total_tokens"] == 20
    assert build_usage_data(tmp_path)["totals"]["calls"] == 2
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_text(line + "\n", encoding="utf-8")
    replacement.replace(ledger)
    assert build_usage_data(tmp_path)["totals"]["calls"] == 1


def test_backfill_counts_memory_model_turns_and_keeps_model_names(tmp_path):
    (tmp_path / "history.jsonl").write_text(json.dumps({
        "model": "glm-5.3", "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }) + "\n", encoding="utf-8")
    runs = [
        # 成功的写入：两轮带工具 + 最后一轮 = 3 次请求。
        {"memory_run_id": "w", "event": "operation_started", "operation": "curate", "model": "glm-5.3"},
        {"memory_run_id": "w", "event": "checkpoint", "checkpoint": {"phase": "awaiting_tools"}},
        {"memory_run_id": "w", "event": "checkpoint", "checkpoint": {"phase": "tools_completed"}},
        {"memory_run_id": "w", "event": "checkpoint", "checkpoint": {"phase": "awaiting_tools"}},
        {"memory_run_id": "w", "event": "model_finished", "stop_reason": "completed",
         "usage": {"prompt_tokens": 30, "completion_tokens": 6}},
        # 超时失败的查询：一轮带工具成功，最后一轮失败且无用量。
        {"memory_run_id": "q", "event": "operation_started", "operation": "query", "model": "glm-5.3"},
        {"memory_run_id": "q", "event": "checkpoint", "checkpoint": {"phase": "awaiting_tools"}},
        {"memory_run_id": "q", "event": "model_finished", "stop_reason": "llm_error",
         "usage": {"prompt_tokens": 8, "completion_tokens": 2}},
        # 尚未结束的操作不计。
        {"memory_run_id": "open", "event": "operation_started", "operation": "curate", "model": "glm-5.3"},
    ]
    (tmp_path / "task_memory_agent_runs.jsonl").write_text(
        "\n".join(json.dumps(row) for row in runs) + "\n", encoding="utf-8")
    # 有逐轮记录时不再按操作事件重复计数。
    (tmp_path / "task_memory_events.jsonl").write_text(json.dumps({
        "model_operation": "curate", "model_invoked": True, "usage": {"prompt_tokens": 99},
    }) + "\n", encoding="utf-8")
    data = build_usage_data(tmp_path)
    rows = {row["key"]: row for row in data["categories"]}
    assert (rows["memory_write"]["calls"], rows["memory_write"]["total_tokens"]) == (3, 36)
    assert rows["memory_read"]["calls"] == 2
    assert rows["memory_read"]["failed_calls"] == rows["memory_read"]["unknown_usage_calls"] == 1
    assert data["by_model"] == [{"model": "glm-5.3", "calls": 6, "total_tokens": 56}]


def test_objects_holding_recorder_stay_deep_copyable(tmp_path):
    """持有记录器的 provider 等对象被深拷贝时共享同一台账句柄，不因内部锁失败。"""
    import copy

    recorder = LLMUsageRecorder(tmp_path)
    holder = {"provider": SimpleNamespace(usage_monitor=recorder)}
    copied = copy.deepcopy(holder)
    assert copied["provider"] is not holder["provider"]
    assert copied["provider"].usage_monitor is recorder


def test_slow_disk_does_not_delay_recording_and_close_drains(tmp_path, monkeypatch):
    recorder = LLMUsageRecorder(tmp_path)
    assert recorder.flush()
    original_append = recorder._append
    writing = threading.Event()
    release = threading.Event()

    def slow_append(row):
        writing.set()
        assert release.wait(2)
        original_append(row)

    monkeypatch.setattr(recorder, "_append", slow_append)
    recorder.record(caller="main", model="test", attempt=1, finish_reason="stop",
                    usage={"total_tokens": 3})
    assert writing.wait(2)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(recorder.record, caller="main", model="test", attempt=2,
                                 finish_reason="stop", usage={"total_tokens": 5})
            future.result(timeout=0.5)  # A synchronous disk write would still be blocked.
    finally:
        release.set()
    assert recorder.close()
    assert build_usage_data(tmp_path)["totals"]["total_tokens"] == 8
    recorder.record(caller="main", model="test", attempt=3, finish_reason="stop", usage={})
    assert build_usage_data(tmp_path)["totals"]["calls"] == 2


def test_full_queue_drops_telemetry_without_blocking_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(LLMUsageRecorder, "QUEUE_LIMIT", 1)
    recorder = LLMUsageRecorder(tmp_path)
    assert recorder.flush()
    original_append = recorder._append
    writing = threading.Event()
    release = threading.Event()

    def slow_append(row):
        writing.set()
        assert release.wait(2)
        original_append(row)

    monkeypatch.setattr(recorder, "_append", slow_append)
    recorder.record(caller="main", model="test", attempt=1, finish_reason="stop", usage={})
    assert writing.wait(2)
    recorder.record(caller="main", model="test", attempt=2, finish_reason="stop", usage={})
    recorder.record(caller="main", model="test", attempt=3, finish_reason="stop", usage={})
    release.set()
    assert recorder.close()
    data = build_usage_data(tmp_path)
    assert data["totals"]["calls"] == 2
    assert data["coverage"]["dropped_attempts"] == 1
    assert "总数是下限" in data["coverage"]["note"]


def test_legacy_backfill_runs_outside_constructor(tmp_path, monkeypatch):
    from sn_agent.runtime import llm_usage_monitor

    scanning = threading.Event()
    release = threading.Event()
    original = llm_usage_monitor._legacy_baseline

    def slow_baseline(run_dir):
        scanning.set()
        assert release.wait(2)
        return original(run_dir)

    monkeypatch.setattr(llm_usage_monitor, "_legacy_baseline", slow_baseline)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            recorder = pool.submit(LLMUsageRecorder, tmp_path).result(timeout=0.5)
        assert scanning.wait(2)
    finally:
        release.set()
    assert recorder.close()


def test_concurrent_attempts_are_durable_after_close(tmp_path):
    recorder = LLMUsageRecorder(tmp_path)

    def submit_batch(worker):
        for attempt in range(100):
            recorder.record(caller="main", model=f"model-{worker}", attempt=attempt + 1,
                            finish_reason="stop", usage={"total_tokens": 1})

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(submit_batch, range(4)))
    assert recorder.close()
    data = build_usage_data(tmp_path)
    assert data["totals"]["calls"] == data["totals"]["total_tokens"] == 400
    assert data["coverage"]["dropped_attempts"] == 0


def test_transient_write_failure_is_reported_without_stopping_worker(tmp_path, monkeypatch):
    recorder = LLMUsageRecorder(tmp_path)
    assert recorder.flush()
    original_append = recorder._append
    attempts = 0

    def flaky_append(row):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("disk temporarily unavailable")
        original_append(row)

    monkeypatch.setattr(recorder, "_append", flaky_append)
    recorder.record(caller="main", model="test", attempt=1, finish_reason="stop", usage={})
    recorder.record(caller="main", model="test", attempt=2, finish_reason="stop", usage={})
    assert recorder.close()
    data = build_usage_data(tmp_path)
    assert data["totals"]["calls"] == 1
    assert data["coverage"]["dropped_attempts"] == 1


def test_backfill_reads_runtime_memory_logs_and_route_events(tmp_path):
    """记忆日志已迁入 task_memory_runtime/；路由不经运行器，只能从操作事件补计。"""
    runtime = tmp_path / "task_memory_runtime"
    runtime.mkdir()
    (runtime / "task_memory_agent_runs.jsonl").write_text("\n".join(json.dumps(row) for row in [
        {"memory_run_id": "s", "event": "operation_started", "operation": "finalize_summary",
         "model": "flash"},
        {"memory_run_id": "s", "event": "model_finished", "stop_reason": "completed",
         "usage": {"prompt_tokens": 4, "completion_tokens": 1}},
    ]) + "\n", encoding="utf-8")
    (runtime / "task_memory_events.jsonl").write_text("\n".join(json.dumps(row) for row in [
        {"model_operation": "route", "model_invoked": True, "model": "flash",
         "usage": {"prompt_tokens": 6, "completion_tokens": 2}},
        # 已由逐轮记录计入的操作不重复计。
        {"model_operation": "finalize_summary", "model_invoked": True, "usage": {"prompt_tokens": 99}},
    ]) + "\n", encoding="utf-8")
    rows = {row["key"]: row for row in build_usage_data(tmp_path)["categories"]}
    assert (rows["memory_write"]["calls"], rows["memory_write"]["total_tokens"]) == (2, 13)


@pytest.mark.asyncio
@pytest.mark.parametrize("api_base, answered", [(None, True), ("http://localhost:8080/v1", False)])
async def test_a_dropped_network_is_waited_out_but_a_local_server_that_is_down_is_not(api_base, answered):
    class Outage(RetryProvider):
        async def chat(self, messages, **kwargs):
            self.calls += 1
            if self.calls <= 6:
                return LLMResponse(content="Error calling LLM: Connection error.", finish_reason="error",
                                   error_kind="connection")
            return LLMResponse(content="ok")

    provider = Outage()
    provider.api_base = api_base
    waited = []

    async def sleep(delay, **_):
        waited.append(delay)

    provider._sleep_with_heartbeat = sleep
    response = await provider.chat_with_retry([{"role": "user", "content": "hi"}], caller="main")
    assert (response.content == "ok") is answered
    if answered:
        assert waited[:6] == [2, 4, 8, 16, 32, 60]


@pytest.mark.asyncio
async def test_a_rate_limit_burst_is_waited_out_with_jitter():
    # learn4: a 12-second 429 burst outlasted the 1+2+4s retries and ended two runs.
    class Burst(RetryProvider):
        async def chat(self, messages, **kwargs):
            self.calls += 1
            if self.calls <= 5:
                return LLMResponse(content="too many requests", finish_reason="error", error_status_code=429)
            return LLMResponse(content="ok")

    provider = Burst()
    waited = []

    async def sleep(delay, **_):
        waited.append(delay)

    provider._sleep_with_heartbeat = sleep
    response = await provider.chat_with_retry([{"role": "user", "content": "hi"}], caller="main")
    assert response.content == "ok" and len(waited) == 5
    assert all(base <= delay <= base * 1.5 for base, delay in zip([2, 4, 8, 16, 32], waited))
