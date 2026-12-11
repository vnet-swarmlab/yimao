"""Best-effort, content-free LLM attempt ledger and dashboard projection.

One row represents one physical provider attempt, including retries. Existing
run files are used only for a clearly labelled historical baseline on resume.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_CATEGORY: ContextVar[str | None] = ContextVar("sn_agent_llm_usage_category", default=None)
# 会话级回退记录器：会话运行期间新建、未显式挂 monitor 的 provider（Goal 观察器、
# 子代理等）也记入本会话台账；运行结束后才启动的进化、评测调用不会被计入。
_RECORDER: ContextVar[Any] = ContextVar("sn_agent_llm_usage_recorder", default=None)
CATEGORIES = ("goal", "memory_read", "memory_write", "action", "curator", "other")
LABELS = {
    "goal": "Goal 交互",
    "memory_read": "记忆读取",
    "memory_write": "记忆写入",
    "action": "Action 交互",
    "curator": "账本整理",
    "other": "其他调用",
}
_SAFE_ERROR_KINDS = frozenset({
    "timeout", "connection", "protocol", "cancelled", "runtimeerror",
    "valueerror", "typeerror", "timeouterror", "connectionerror",
    "oserror", "keyerror", "attributeerror", "assertionerror",
    # 写盘与看板聚合各归一化一次，归一化结果本身须保持不变。
    "unknown", "other",
})

# A resumed run can briefly have more than one recorder for the same ledger.
# Serialize bootstrap and appends across those workers, without taking this
# lock on the provider/event-loop thread.
_WRITE_LOCKS: dict[Path, threading.Lock] = {}
_WRITE_LOCKS_GUARD = threading.Lock()
_ACTIVE_TIMING: dict[Path, set[str]] = {}
_ACTIVE_TIMING_LOCK = threading.Lock()
_STOP = object()


def _write_lock(path: Path) -> threading.Lock:
    with _WRITE_LOCKS_GUARD:
        return _WRITE_LOCKS.setdefault(path.absolute(), threading.Lock())


@contextmanager
def usage_category(category: str) -> Iterator[None]:
    """Attribute nested async provider work without changing provider APIs."""
    token = _CATEGORY.set(category)
    try:
        yield
    finally:
        _CATEGORY.reset(token)


@contextmanager
def usage_recording(recorder: Any) -> Iterator[None]:
    """在当前异步作用域内设定会话台账；作用域内创建的后台任务会继承它。"""
    token = _RECORDER.set(recorder)
    try:
        yield
    finally:
        _RECORDER.reset(token)


def active_recorder() -> Any:
    """当前作用域的会话台账；不在任何会话运行期内时为 None。"""
    return _RECORDER.get()


# Action 主循环、收尾，以及为 Action 服务的上下文摘要、状态快照、上下文排序；
# 各自明细仍在「按调用来源」可见。Goal 与记忆调用由作用域标注，不走这张表。
_ACTION_CALLERS = frozenset({"main", "finalization", "summary", "status", "context_sort"})


def classify_caller(caller: str) -> str:
    scoped = _CATEGORY.get()
    if scoped in CATEGORIES:
        return scoped
    return "action" if caller in _ACTION_CALLERS else "other"


def _nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value)) if not isinstance(value, bool) else 0
    except (TypeError, ValueError, OverflowError):
        return 0


def _usage(value: Any) -> dict[str, int]:
    raw = value if isinstance(value, dict) else {}
    result = {
        key: _nonnegative_int(raw.get(key))
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")
        if isinstance(raw.get(key), (int, float)) and not isinstance(raw.get(key), bool)
    }
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
        result.setdefault(key, 0)
    result["total_tokens"] = result.get("total_tokens") or (
        result["prompt_tokens"] + result["completion_tokens"]
    )
    return result


def _duration_ms(value: Any) -> int | None:
    """Unknown latency is not zero latency, especially for historical rows."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        duration = int(value)
    except (ValueError, OverflowError):
        return None
    return duration if duration >= 0 else None


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else None


def _error_kind(value: Any, status: str) -> str | None:
    if status not in {"error", "cancelled"}:
        return None
    if status == "cancelled":
        return "cancelled"
    # An allowlist prevents a provider from accidentally writing a message or
    # credential disguised as an error-kind string into the content-free ledger.
    raw = value.strip().lower() if isinstance(value, str) else ""
    return raw if raw in _SAFE_ERROR_KINDS else ("unknown" if not raw else "other")


def _error_status_code(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 100 <= value <= 599 else None


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
                if isinstance(row, dict):
                    yield row
    except OSError:
        return


def _memory_log_rows(run_dir: Path, filename: str) -> Iterator[dict[str, Any]]:
    """记忆运行日志已集中到 task_memory_runtime/；旧 run 仍在根目录，两处都读。"""
    for path in (run_dir / filename, run_dir / "task_memory_runtime" / filename):
        if path.is_file():
            yield from _rows(path)


def _legacy_baseline(run_dir: Path) -> list[dict[str, Any]]:
    """Approximate pre-monitor usage from existing, disjoint durable sources."""
    # 按（类别, 模型）分桶，保留轨迹里已有的模型名。
    buckets: dict[tuple[str, str | None], dict[str, Any]] = {}

    def add(category: str, model: Any, raw_usage: Any, *, calls: int = 1,
            failed: int = 0, unknown: int | None = None) -> None:
        usage = _usage(raw_usage)
        bucket = buckets.setdefault((category, model if isinstance(model, str) else None), {
            "calls": 0, "failed_calls": 0, "unknown_usage_calls": 0,
            "usage": {key: 0 for key in usage},
        })
        bucket["calls"] += calls
        bucket["failed_calls"] += failed
        bucket["unknown_usage_calls"] += (
            (0 if usage["total_tokens"] else calls) if unknown is None else unknown
        )
        for key, value in usage.items():
            bucket["usage"][key] += value

    for row in _rows(run_dir / "history.jsonl"):
        if isinstance(row.get("usage"), dict) and row.get("model"):
            add("action", row.get("model"), row["usage"])
    for row in _rows(run_dir / "goal_model_attempts.jsonl"):
        if isinstance(row.get("usage"), dict) or row.get("finish_reason"):
            add("goal", row.get("model"), row.get("usage"),
                failed=int(row.get("finish_reason") == "error"))
    if any(path.is_file() for path in (
        run_dir / "task_memory_agent_runs.jsonl",
        run_dir / "task_memory_runtime" / "task_memory_agent_runs.jsonl",
    )):
        # 一次记忆操作含多轮模型请求：按「带工具的轮次 + 最后一轮」估算；
        # 以 llm_error 结束时最后一轮失败且没有用量。
        runs: dict[Any, dict[str, Any]] = {}
        for row in _memory_log_rows(run_dir, "task_memory_agent_runs.jsonl"):
            run = runs.setdefault(row.get("memory_run_id"), {"turns": 1})
            event, checkpoint = row.get("event"), row.get("checkpoint")
            if event == "operation_started":
                run["operation"], run["model"] = row.get("operation"), row.get("model")
            elif (event == "checkpoint" and isinstance(checkpoint, dict)
                    and checkpoint.get("phase") == "awaiting_tools"):
                run["turns"] += 1
            elif event == "model_finished":
                run["stop"], run["usage"] = row.get("stop_reason"), row.get("usage")
        for run in runs.values():
            if "stop" not in run:
                continue  # 尚未结束的操作不计
            failed = int(run["stop"] == "llm_error")
            usage = _usage(run.get("usage"))
            add("memory_read" if run.get("operation") == "query" else "memory_write",
                run.get("model"), usage, calls=run["turns"], failed=failed,
                unknown=failed if usage["total_tokens"] else run["turns"])
        # 记忆路由不经记忆 Agent 运行器，逐轮记录里没有它，只能按操作事件补计。
        for row in _memory_log_rows(run_dir, "task_memory_events.jsonl"):
            if row.get("model_operation") == "route" and row.get("model_invoked") is True:
                add("memory_write", row.get("model"), row.get("usage"),
                    failed=int(row.get("outcome") in {"error", "rejected", "cancelled"}))
    else:
        for row in _memory_log_rows(run_dir, "task_memory_events.jsonl"):
            if row.get("model_operation") and row.get("model_invoked") is True:
                category = "memory_read" if row["model_operation"] == "query" else "memory_write"
                add(category, row.get("model"), row.get("usage"),
                    failed=int(row.get("outcome") in {"error", "rejected", "cancelled"}))

    return [
        {
            "timestamp": None, "category": category, "caller": "historical",
            "model": model, "attempt": None, "status": "historical",
            "calls": values["calls"], "failed_calls": values["failed_calls"],
            "unknown_usage_calls": values["unknown_usage_calls"],
            "usage": values["usage"], "source": "legacy",
        }
        for (category, model), values in buckets.items()
    ]


class LLMUsageRecorder:
    """Queue content-free attempt metadata; all ledger I/O runs off the event loop."""

    QUEUE_LIMIT = 8192

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / "llm_usage.jsonl"
        self._path_lock = _write_lock(self.path)
        self._state_lock = threading.Lock()
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self.QUEUE_LIMIT)
        self._closed = False
        self._dropped = 0
        self._reported_dropped = 0
        self._dropped_timing = 0
        self._reported_dropped_timing = 0
        self._active_timing_ids: set[str] = set()
        self._thread = threading.Thread(
            target=self._run, name="llm-usage-recorder", daemon=True,
        )
        self._thread.start()

    def __deepcopy__(self, memo: dict[int, Any]) -> LLMUsageRecorder:
        # Providers copied for an independent route still share this ledger.
        return self

    def _append(self, row: dict[str, Any]) -> None:
        with self._path_lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    def _bootstrap(self) -> None:
        # A large legacy trace must not delay AgentSession.create(). Holding
        # the per-path lock also prevents two resumed recorders from backfilling
        # the same empty ledger twice.
        with self._path_lock:
            if self.path.exists() and self.path.stat().st_size:
                return
            rows = _legacy_baseline(self.run_dir)
            # An empty file also marks baseline initialization as complete;
            # otherwise each dashboard refresh would rescan an empty old run.
            with self.path.open("a", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    def _report_drops(self) -> None:
        count = self._dropped - self._reported_dropped
        timing_count = self._dropped_timing - self._reported_dropped_timing
        if count <= 0 and timing_count <= 0:
            return
        try:
            self._append({"source": "monitor", "dropped_attempts": count,
                          "dropped_timing_events": timing_count})
            self._reported_dropped += count
            self._reported_dropped_timing += timing_count
        except Exception:
            pass

    def _run(self) -> None:
        try:
            self._bootstrap()
        except Exception:
            pass  # Telemetry must not prevent subsequent live attempts.
        while True:
            try:
                item = self._queue.get(timeout=0.25)
            except queue.Empty:
                if self._closed:
                    break
                continue
            try:
                if item is _STOP:
                    break
                if isinstance(item, threading.Event):
                    item.set()
                elif item[0] == "task_timing":
                    _, timestamp, phase, segment_id, duration_ms = item
                    self._append({
                        "source": "task_timing", "timestamp": timestamp,
                        "phase": phase, "segment_id": segment_id,
                        "duration_ms": _duration_ms(duration_ms),
                    })
                else:
                    (timestamp, category, caller, model, attempt, status, usage,
                     duration_ms, error_kind, error_status_code) = item
                    normalized = _usage(usage)
                    self._append({
                        "timestamp": timestamp, "category": category, "caller": caller,
                        "model": model, "attempt": attempt, "status": status,
                        "calls": 1, "failed_calls": int(status in {"error", "cancelled"}),
                        "unknown_usage_calls": int(not normalized["total_tokens"]),
                        "usage": normalized, "duration_ms": _duration_ms(duration_ms),
                        "error_kind": _error_kind(error_kind, status),
                        "error_status_code": _error_status_code(error_status_code),
                        "source": "live",
                    })
            except Exception:
                # Disk errors are also missing telemetry, not successful calls.
                # Report the loss if a later write becomes possible.
                with self._state_lock:
                    if isinstance(item, tuple) and item[0] == "task_timing":
                        self._dropped_timing += 1
                    else:
                        self._dropped += 1
            finally:
                self._queue.task_done()
            if self._queue.empty():
                self._report_drops()
        self._report_drops()

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait for queued rows (for tests/explicit snapshots, never provider calls)."""
        if not self._thread.is_alive():
            return True
        marker = threading.Event()
        deadline = time.monotonic() + max(0.0, timeout)
        try:
            self._queue.put(marker, timeout=max(0.0, deadline - time.monotonic()))
        except queue.Full:
            return False
        return marker.wait(max(0.0, deadline - time.monotonic()))

    def close(self, timeout: float = 5.0) -> bool:
        """Stop accepting records and drain in the worker; call off the event loop."""
        with self._state_lock:
            with _ACTIVE_TIMING_LOCK:
                active = _ACTIVE_TIMING.get(self.path.absolute())
                if active is not None:
                    active.difference_update(self._active_timing_ids)
                    if not active:
                        _ACTIVE_TIMING.pop(self.path.absolute(), None)
                self._active_timing_ids.clear()
            if not self._closed:
                self._closed = True
                try:
                    self._queue.put_nowait(_STOP)
                except queue.Full:
                    # The worker will drain the full queue, then exit on its
                    # next timed read. Never wait for disk on this path.
                    pass
        if threading.current_thread() is self._thread:
            return False
        self._thread.join(timeout=max(0.0, timeout))
        return not self._thread.is_alive()

    def record(
        self, *, caller: str, model: str | None, attempt: int,
        finish_reason: str, usage: dict[str, Any] | None,
        duration_ms: int | None = None,
        error_kind: str | None = None,
        error_status_code: int | None = None,
    ) -> None:
        try:
            item = (
                datetime.now(timezone.utc).isoformat(), classify_caller(caller),
                caller, model, attempt, finish_reason,
                usage.copy() if isinstance(usage, dict) else {}, duration_ms,
                error_kind, error_status_code,
            )
            with self._state_lock:
                if self._closed:
                    return
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    self._dropped += 1
        except Exception:
            # Telemetry is a side channel. It must never alter an LLM result.
            return

    def record_task_timing(
        self, phase: str, segment_id: str, *, duration_ms: int | None = None,
    ) -> None:
        """Nonblocking execution-interval event, separate from LLM attempts."""
        if phase not in {"start", "end"} or not segment_id:
            return
        try:
            item = ("task_timing", datetime.now(timezone.utc).isoformat(), phase,
                    segment_id, duration_ms)
            with self._state_lock:
                if phase == "end":
                    self._active_timing_ids.discard(segment_id)
                    with _ACTIVE_TIMING_LOCK:
                        active = _ACTIVE_TIMING.get(self.path.absolute())
                        if active is not None:
                            active.discard(segment_id)
                            if not active:
                                _ACTIVE_TIMING.pop(self.path.absolute(), None)
                if self._closed:
                    return
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    self._dropped_timing += 1
                else:
                    if phase == "start":
                        self._active_timing_ids.add(segment_id)
                        with _ACTIVE_TIMING_LOCK:
                            _ACTIVE_TIMING.setdefault(self.path.absolute(), set()).add(segment_id)
        except Exception:
            return


class _Aggregate:
    """台账行的累加结果；看板刷新时只需累加新写入的行。"""

    def __init__(self) -> None:
        self.buckets = {
            category: {
                "key": category, "label": LABELS[category], "calls": 0,
                "failed_calls": 0, "unknown_usage_calls": 0,
                "duration_ms": 0, "duration_known_calls": 0,
                **_usage({}),
            }
            for category in CATEGORIES
        }
        self.by_caller: dict[str, dict[str, int]] = defaultdict(
            lambda: {"calls": 0, "total_tokens": 0})
        self.by_model: dict[str, dict[str, int]] = defaultdict(
            lambda: {"calls": 0, "total_tokens": 0})
        self.by_error: dict[tuple[str, str, str, int | None], dict[str, int]] = defaultdict(
            lambda: {"calls": 0, "known_tokens": 0, "duration_ms": 0,
                     "duration_known_calls": 0})
        self.recent: deque[dict[str, Any]] = deque(maxlen=30)
        self.legacy_calls = self.live_calls = self.dropped_attempts = 0
        self.dropped_timing_events = 0
        self.task_execution_ms = self.task_intervals = 0
        self.open_task_timing: tuple[str, datetime] | None = None
        self.calls_before_timing = 0
        self.saw_task_timing = False

    def add(self, row: dict[str, Any]) -> None:
        if row.get("source") == "task_timing":
            self.saw_task_timing = True
            phase, segment_id = row.get("phase"), row.get("segment_id")
            if not isinstance(segment_id, str) or not segment_id:
                return
            if phase == "start":
                started = _timestamp(row.get("timestamp"))
                if started is not None:
                    self.open_task_timing = (segment_id, started)
            elif phase == "end":
                duration = _duration_ms(row.get("duration_ms"))
                if duration is not None:
                    self.task_execution_ms += duration
                    self.task_intervals += 1
                if self.open_task_timing and self.open_task_timing[0] == segment_id:
                    self.open_task_timing = None
            return
        if row.get("source") == "monitor":
            self.dropped_attempts += _nonnegative_int(row.get("dropped_attempts"))
            self.dropped_timing_events += _nonnegative_int(row.get("dropped_timing_events"))
            return
        category = str(row.get("category") or "other")
        if category not in self.buckets:
            category = "other"
        calls = _nonnegative_int(row.get("calls"))
        if not self.saw_task_timing:
            self.calls_before_timing += calls
        failed = _nonnegative_int(row.get("failed_calls"))
        duration = _duration_ms(row.get("duration_ms"))
        usage = _usage(row.get("usage"))
        bucket = self.buckets[category]
        bucket["calls"] += calls
        bucket["failed_calls"] += failed
        bucket["unknown_usage_calls"] += _nonnegative_int(row.get("unknown_usage_calls"))
        if duration is not None:
            bucket["duration_ms"] += duration
            bucket["duration_known_calls"] += calls
        for key, value in usage.items():
            bucket[key] += value
        error_kind = _error_kind(row.get("error_kind"), str(row.get("status") or ""))
        error_status_code = _error_status_code(row.get("error_status_code"))
        caller = str(row.get("caller") or "unknown")
        if failed:
            error = self.by_error[(category, caller, error_kind or "historical/unknown",
                                   error_status_code)]
            error["calls"] += failed
            # Historical buckets may mix successes and failures; their combined
            # usage cannot be attributed entirely to the failed attempts.
            if failed == calls:
                error["known_tokens"] += usage["total_tokens"]
            if duration is not None:
                error["duration_ms"] += duration
                error["duration_known_calls"] += failed
        self.by_caller[caller]["calls"] += calls
        self.by_caller[caller]["total_tokens"] += usage["total_tokens"]
        model = str(row.get("model") or "historical/unknown")
        self.by_model[model]["calls"] += calls
        self.by_model[model]["total_tokens"] += usage["total_tokens"]
        if row.get("source") == "legacy":
            self.legacy_calls += calls
        else:
            self.live_calls += calls
            self.recent.append({
                "timestamp": row.get("timestamp"), "category": category,
                "caller": caller, "model": row.get("model"),
                "status": row.get("status"), "attempt": row.get("attempt"),
                "usage": usage, "duration_ms": duration,
                "error_kind": error_kind, "error_status_code": error_status_code,
            })

    def snapshot(self, session_id: str) -> dict[str, Any]:
        buckets = self.buckets.values()
        totals = {
            key: sum(bucket[key] for bucket in buckets)
            for key in ("calls", "failed_calls", "unknown_usage_calls", "prompt_tokens",
                        "completion_tokens", "total_tokens", "cached_tokens",
                        "duration_ms", "duration_known_calls")
        }
        totals["avg_duration_ms"] = (
            round(totals["duration_ms"] / totals["duration_known_calls"])
            if totals["duration_known_calls"] else None
        )
        categories = [
            {
                **bucket,
                "call_percent": round(100 * bucket["calls"] / totals["calls"], 2) if totals["calls"] else 0,
                "failure_rate_percent": (
                    round(100 * bucket["failed_calls"] / bucket["calls"], 2)
                    if bucket["calls"] else 0
                ),
                "token_percent": (round(100 * bucket["total_tokens"] / totals["total_tokens"], 2)
                                  if totals["total_tokens"] else 0),
                "avg_tokens_per_call": round(bucket["total_tokens"] / bucket["calls"]) if bucket["calls"] else 0,
                "avg_duration_ms": (
                    round(bucket["duration_ms"] / bucket["duration_known_calls"])
                    if bucket["duration_known_calls"] else None
                ),
            }
            for bucket in buckets
        ]
        return {
            "session_id": session_id, "totals": totals, "categories": categories,
            "by_caller": [{"caller": key, **value} for key, value in sorted(
                self.by_caller.items(), key=lambda item: item[1]["total_tokens"], reverse=True)],
            "by_model": [{"model": key, **value} for key, value in sorted(
                self.by_model.items(), key=lambda item: item[1]["total_tokens"], reverse=True)],
            "by_error": [
                {"category": category, "caller": caller, "kind": kind,
                 "status_code": status_code, **values,
                 "avg_duration_ms": (
                     round(values["duration_ms"] / values["duration_known_calls"])
                     if values["duration_known_calls"] else None
                 )}
                for (category, caller, kind, status_code), values in sorted(
                    self.by_error.items(), key=lambda item: item[1]["calls"], reverse=True,
                )
            ],
            "recent": list(reversed(self.recent)),
            "coverage": {
                "live_attempts": self.live_calls, "historical_estimated_calls": self.legacy_calls,
                "dropped_attempts": self.dropped_attempts,
                "dropped_timing_events": self.dropped_timing_events,
                "usage_missing_calls": totals["unknown_usage_calls"],
                "duration_missing_calls": totals["calls"] - totals["duration_known_calls"],
                "note": (
                    (f"监控队列拥塞丢失 {self.dropped_attempts} 次请求记录；调用和 Token 总数是下限。 "
                     if self.dropped_attempts else "")
                    + (f"丢失 {self.dropped_timing_events} 条任务计时事件；总耗时可能不完整。 "
                       if self.dropped_timing_events else "")
                    + ("历史部分按已有 Goal/Action/记忆轨迹估算；旧版重试和其他旁路调用可能缺失。"
                       if self.legacy_calls else "新记录逐次统计实际 provider 尝试，含重试。")
                ),
            },
        }


def _task_timing(root: Path, aggregate: _Aggregate) -> dict[str, Any]:
    """Active task time; paused gaps are excluded for newly recorded runs."""
    try:
        session = json.loads((root / "session.json").read_text(encoding="utf-8"))
        if not isinstance(session, dict):
            session = {}
    except (OSError, ValueError):
        session = {}
    status = session.get("run_status")
    if aggregate.task_intervals or aggregate.open_task_timing:
        elapsed = aggregate.task_execution_ms
        with _ACTIVE_TIMING_LOCK:
            active = _ACTIVE_TIMING.get((root / "llm_usage.jsonl").absolute(), set())
            running = bool(aggregate.open_task_timing
                           and aggregate.open_task_timing[0] in active)
        if running:
            elapsed += max(0, round(
                (datetime.now(timezone.utc) - aggregate.open_task_timing[1]).total_seconds() * 1000
            ))
        source = ("recorded_partial" if aggregate.calls_before_timing
                  or aggregate.dropped_timing_events
                  or (aggregate.open_task_timing and not running)
                  else "recorded")
        return {"duration_ms": elapsed, "source": source, "running": running,
                "completed_intervals": aggregate.task_intervals}

    # Pre-monitor runs have no active-interval records. This is only an
    # estimate, and resumed runs cannot be reconstructed from started_at:
    # AgentSession.create() historically replaced it on every resume.
    started = _timestamp(session.get("started_at"))
    if started is None or session.get("resumed") is True:
        return {"duration_ms": None, "source": "unavailable", "running": False,
                "completed_intervals": 0}
    running = status == "running"
    ended = datetime.now(timezone.utc) if running else _timestamp(
        session.get("finalized_at") or session.get("finished_at")
    )
    return {"duration_ms": max(0, round((ended - started).total_seconds() * 1000))
            if ended is not None else None,
            "source": "session_estimate", "running": running,
            "completed_intervals": 0}


# 每个台账文件：已读字节偏移、inode、累加结果。看板线程并发读取，需加锁。
_LEDGER_CACHE: dict[str, tuple[int, int, _Aggregate]] = {}
_LEDGER_LOCK = threading.Lock()


def build_usage_data(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    ledger = root / "llm_usage.jsonl"
    if not ledger.is_file():
        aggregate = _Aggregate()
        for row in _legacy_baseline(root):
            aggregate.add(row)
        return {**aggregate.snapshot(root.name), "task_timing": _task_timing(root, aggregate)}
    with _LEDGER_LOCK:
        stat = ledger.stat()
        offset, inode, aggregate = _LEDGER_CACHE.get(str(ledger), (0, stat.st_ino, None))
        if aggregate is None or inode != stat.st_ino or stat.st_size < offset:
            # 首次读取，或文件被替换/截断：从头重算。
            offset, aggregate = 0, _Aggregate()
        with ledger.open("rb") as stream:
            stream.seek(offset)
            chunk = stream.read()
        # 只消费完整行；写到一半的最后一行留到下次读取。
        complete = chunk.rfind(b"\n") + 1
        for line in chunk[:complete].splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                aggregate.add(row)
        _LEDGER_CACHE[str(ledger)] = (offset + complete, stat.st_ino, aggregate)
        return {**aggregate.snapshot(root.name), "task_timing": _task_timing(root, aggregate)}
