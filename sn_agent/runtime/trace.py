"""轨迹记录（Phase 0 契约，设计文档 3.1 / §11 三层粒度 / 第12章）。

三层粒度 trace schema：
- **run 级** ``RunTrace``：一次会话的整体元信息与结果（含 task_type）。
- **segment 级** ``SegmentTrace``：run 内的里程碑分段（Phase 1 由目标系统按焦点
  目标状态迁移填充；Phase 0 仅提供 schema 与读写，不自动分段）。
- **step 级** ``AgentStep``：一步决策记录，可选 ``segment_id`` 归属到某个 segment。

持久化布局：
- ``data/runs/<session-id>/history.jsonl``：每行一个 AgentStep（step 级）。
- ``data/runs/<session-id>/segments.jsonl``：每行一个 SegmentTrace（segment 级）。
- ``data/runs/<session-id>/session.json``：RunTrace（run 级）。
- ``data/transcripts/session-<id>.log``：人类可读 transcript。
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from sn_agent.utils.redaction import redact_secrets, redact_tree


def utc_now_iso() -> str:
    """返回 UTC ISO-8601 时间戳（秒级）。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# run id 格式：YYYYMMDD-HHMMSS-hex6（runner 生成）。离线扫描据此过滤混入
# runs/ 的脏目录（手误拷贝、无关文件夹），避免污染进化消费与回放采集。
RUN_ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


def is_run_id(name: str) -> bool:
    return bool(RUN_ID_RE.match(name))


def is_valid_run_dir(path: Path) -> bool:
    """runs/ 下合法 run 目录：目录名匹配 run id 格式，或 session.json 的
    session_id 与目录名一致。排除手误拷贝的脏目录（目录名与内部 id 不符）
    与混入的无关文件夹。"""
    if not path.is_dir():
        return False
    if is_run_id(path.name):
        return True
    session = path / "session.json"
    if not session.exists():
        return False
    try:
        data = json.loads(session.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return False
    return isinstance(data, dict) and data.get("session_id") == path.name


@dataclass
class AgentStep:
    """一步决策的完整记录（一轮 tool call 即一步；终局轮 action="final_answer"）。"""

    step: int
    timestamp: str
    action: str
    reasoning: str
    working_memory: str
    environment_response: str
    # 归属的 segment（可选）：Phase 1 目标系统分段后填充；旧 trace 无此字段。
    segment_id: str | None = None
    environment_state: dict | None = None
    state_delta: dict | None = None
    action_status: str | None = None
    failure_category: str | None = None
    objective_progress: float | None = None
    terminal_outcome: str | None = None
    reward_signal_confidence: float | None = None
    objective_progress_source: str | None = None
    objective_event_ids: tuple[str, ...] = ()
    objective_evidence_refs: tuple[str, ...] = ()
    task_epoch: int | None = None
    decision_context: list | None = None
    exposed_rule_ids: tuple[str, ...] = ()
    # ---- step 级遥测（旁路字段：源自运行时已有对象，缺省 None 兼容旧 trace）----
    tool_events: list | None = None      # 每个工具调用一条 {name, status, detail}
    model: str | None = None             # 本步模型名
    duration_ms: int | None = None       # 本步 LLM 调用耗时（毫秒）
    usage: dict | None = None            # 本步 token 用量

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "AgentStep":
        data = json.loads(line)
        seg = data.get("segment_id")
        return cls(
            step=int(data.get("step", 0)),
            timestamp=str(data.get("timestamp", "")),
            action=str(data.get("action", "")),
            reasoning=str(data.get("reasoning", "")),
            working_memory=str(data.get("working_memory", "")),
            environment_response=str(data.get("environment_response", "")),
            segment_id=str(seg) if seg is not None else None,
            decision_context=data.get("decision_context"),
            exposed_rule_ids=tuple(data.get("exposed_rule_ids") or ()),
            task_epoch=data.get("task_epoch"),
            objective_evidence_refs=tuple(data.get("objective_evidence_refs") or ()),
            environment_state=data.get("environment_state"),
            state_delta=data.get("state_delta"),
            action_status=data.get("action_status"),
            failure_category=data.get("failure_category"),
            objective_progress=(
                float(data["objective_progress"])
                if isinstance(data.get("objective_progress"), (int, float))
                and not isinstance(data.get("objective_progress"), bool)
                else None
            ),
            terminal_outcome=(
                str(data["terminal_outcome"])
                if data.get("terminal_outcome") is not None
                else None
            ),
            reward_signal_confidence=(
                float(data["reward_signal_confidence"])
                if isinstance(data.get("reward_signal_confidence"), (int, float))
                and not isinstance(data.get("reward_signal_confidence"), bool)
                else None
            ),
            objective_progress_source=(
                str(data["objective_progress_source"])
                if data.get("objective_progress_source") is not None
                else None
            ),
            objective_event_ids=(
                tuple(str(item) for item in data["objective_event_ids"])
                if isinstance(data.get("objective_event_ids"), (list, tuple))
                else ()
            ),
            tool_events=(
                data["tool_events"] if isinstance(data.get("tool_events"), list) else None
            ),
            model=str(data["model"]) if data.get("model") else None,
            duration_ms=(
                int(data["duration_ms"])
                if isinstance(data.get("duration_ms"), (int, float))
                and not isinstance(data.get("duration_ms"), bool)
                else None
            ),
            usage=data["usage"] if isinstance(data.get("usage"), dict) else None,
        )


def classify_failure_detail(detail: str) -> str:
    """从工具错误 detail 文本派生失败类别（step 落盘与离线挖掘共用）。"""
    text = detail.lower()
    if "cancelled" in text:
        return "cancelled"
    if "timed out" in text or "timeout" in text or "超时" in detail:
        return "timeout"
    if "dangerous pattern" in text or "path outside working dir" in text or "blocked" in text:
        return "blocked_by_guard"
    if "exited with code" in text:
        return "nonzero_exit"
    if any(k in text for k in ("connecterror", "ssl", "certificate", "connection", "network")):
        return "network"
    return "other"


# segment 状态（对齐设计 §271/§286：焦点目标状态迁移点）
SEGMENT_STATUSES = ("active", "completed", "blocked", "superseded", "abandoned")


@dataclass
class SegmentTrace:
    """里程碑分段（segment 级）：run 内一段连续 step 构成的可判定子目标区间。

    Phase 0 只提供 schema 与读写；边界与状态由 Phase 1 目标系统（焦点目标状态
    迁移）填充，此处不自动分段。
    """

    segment_id: str
    segment_type: str
    start_step: int
    end_step: int | None = None      # None 表示分段仍开放
    status: str = "active"
    summary: str = ""
    timestamp: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "SegmentTrace":
        data = json.loads(line)
        end = data.get("end_step")
        return cls(
            segment_id=str(data.get("segment_id", "")),
            segment_type=str(data.get("segment_type", "")),
            start_step=int(data.get("start_step", 0)),
            end_step=int(end) if end is not None else None,
            status=str(data.get("status", "active")),
            summary=str(data.get("summary", "")),
            timestamp=str(data.get("timestamp", "")),
        )


@dataclass
class RunTrace:
    """会话整体记录（run 级）：session.json 的类型化 schema。

    字段是现有 ``session.json`` 的超集，新增 ``task_type``（S0.2 taxonomy）。
    ``from_dict`` 容忍缺字段，可读取旧 session.json。
    """

    session_id: str
    schema_version: int = 2   # trace schema 版本：2 = 含 step 级遥测字段
    task: str = ""
    task_type: str = "general"
    model: str = ""
    harness_id: str | None = None
    harness_version: str | None = None
    status: str = "running"
    started_at: str = ""
    finished_at: str | None = None
    steps: int = 0
    turns: int = 0
    resumed: bool = False
    usage: dict = field(default_factory=dict)
    # ---- 子代理血缘（spawn fan-out：可追溯嵌套）----
    parent_id: str | None = None        # 派生本 run 的父 session_id；根 run 为 None
    spawn_depth: int = 0                 # 嵌套深度：0=根，1=一级子代理，……
    # ---- 闭环信号（方案A：观察链/judge 的输入）----
    error: str | None = None            # 终态错误摘要（stop_reason=error 时）
    final_content: str | None = None    # 最终回答（脱敏+截断），judge 判分的候选文本
    failed_tools: list = field(default_factory=list)  # top-N 工具错误 [{name, detail, count}]
    progress_recoveries: list = field(default_factory=list)  # 在线停滞检测触发的换路事件
    judge_verdict: str | None = None    # judge 判定 pass/fail（离线 judge_runs 写回）
    judge_version: str | None = None    # 产出该判定的 judge 版本
    judge_scope: str | None = None
    task_outcome: str | None = None     # succeeded / failed / incomplete / unverified
    progress_verdict: str | None = None  # fitness threshold, NOT task completion
    progress_score: float | None = None
    progress_version: str | None = None
    release_version: str | None = None
    release_hash: str | None = None
    turn_start_step: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RunTrace":
        known = {f for f in cls.__dataclass_fields__}
        payload = {k: v for k, v in data.items() if k in known}
        payload.setdefault("schema_version", 1)  # 旧 session.json 无此字段 → v1
        return cls(**payload)


class TraceRecorder:
    """维护 run 目录下的三层 trace：history.jsonl / segments.jsonl / session.json。"""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.run_dir / "history.jsonl"
        self.segments_path = self.run_dir / "segments.jsonl"
        self.session_path = self.run_dir / "session.json"

    def append_step(self, step: AgentStep) -> None:
        # 落盘前脱敏（§536）：仅对写入 history.jsonl 的副本脱敏，不改动调用方
        # 内存中的 AgentStep，实时 run 状态不受影响。
        redacted = replace(
            step,
            action=redact_secrets(step.action),
            reasoning=redact_secrets(step.reasoning),
            working_memory=redact_secrets(step.working_memory),
            environment_response=redact_secrets(step.environment_response),
            tool_events=redact_tree(step.tool_events) if step.tool_events else step.tool_events,
            decision_context=redact_tree(step.decision_context) if step.decision_context else None,
        )
        if redacted.decision_context:
            # Content-addressed messages avoid quadratic transcript duplication.
            import hashlib

            from sn_agent.evolver.control_store import atomic_json

            refs = []
            for message in redacted.decision_context:
                encoded = json.dumps(message, sort_keys=True, ensure_ascii=False).encode()
                key = hashlib.sha256(encoded).hexdigest()
                path = self.run_dir / "replay_messages" / f"{key}.json"
                if not path.exists():
                    atomic_json(path, message)
                refs.append({"message_ref": key})
            redacted.decision_context = refs
        with self.history_path.open("a", encoding="utf-8") as f:
            f.write(redacted.to_json() + "\n")
        # 旁挂一路 OTel 导出：自研格式仍是唯一事实来源，这里只给外部分析生态
        # 一份镜像。未启用/未装依赖时是 no-op，零开销。
        from sn_agent.runtime import otel

        if otel.is_active():
            otel.emit_step_span(redacted, run_id=self.run_dir.name)

    def _iter_steps(self) -> list[AgentStep]:
        if not self.history_path.exists():
            return []
        steps = []
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                steps.append(AgentStep.from_json(line))
            except (json.JSONDecodeError, ValueError, TypeError):
                # 损坏行跳过：恢复时容忍部分写入
                continue
        return steps

    def read_steps(self) -> list[AgentStep]:
        """读取全部 step 记录（损坏行跳过）。离线消费方（记忆/进化）的公共入口。"""
        return self._iter_steps()

    def read_step(self, number: int) -> AgentStep | None:
        """Resolve one evidence reference without decoding the entire history."""
        from sn_agent.runtime.trace_index import TraceIndex

        line = TraceIndex(self.history_path).read(number)
        return AgentStep.from_json(line) if line else None

    def recent_steps(self, limit: int = 64) -> list[AgentStep]:
        from sn_agent.runtime.trace_index import TraceIndex

        return [step for number in TraceIndex(self.history_path).numbers(limit)
                if (step := self.read_step(number)) is not None]

    def last_step(self) -> AgentStep | None:
        steps = self.recent_steps(1)
        return steps[-1] if steps else None

    def max_step_number(self) -> int:
        from sn_agent.runtime.trace_index import TraceIndex

        return TraceIndex(self.history_path).max_number()

    # ---- segment 级 ----

    def append_segment(self, segment: SegmentTrace) -> None:
        """追加一条 segment 记录到 segments.jsonl。"""
        with self.segments_path.open("a", encoding="utf-8") as f:
            f.write(segment.to_json() + "\n")

    def upsert_segment(self, segment: SegmentTrace) -> None:
        """按 segment_id 更新当前记录，避免状态迁移制造重复分段。"""
        segments = self.read_segments()
        for index, current in enumerate(segments):
            if current.segment_id == segment.segment_id:
                segments[index] = segment
                break
        else:
            segments.append(segment)
        self.segments_path.write_text(
            "".join(item.to_json() + "\n" for item in segments), encoding="utf-8"
        )

    def read_segments(self) -> list[SegmentTrace]:
        """读取全部 segment 记录（损坏行跳过）。"""
        if not self.segments_path.exists():
            return []
        segments: list[SegmentTrace] = []
        for line in self.segments_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                segments.append(SegmentTrace.from_json(line))
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
        return segments

    # ---- run 级 ----

    def write_session_meta(self, meta: dict) -> None:
        """写 session.json（保留 dict 入口，向后兼容既有调用方）。"""
        self.session_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def write_run(self, run: RunTrace) -> None:
        """以类型化 RunTrace 写 session.json。"""
        self.write_session_meta(run.to_dict())

    def read_run(self) -> RunTrace | None:
        """读取 session.json 为类型化 RunTrace；不存在或损坏返回 None。"""
        if not self.session_path.exists():
            return None
        try:
            data = json.loads(self.session_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        return RunTrace.from_dict(data)


class TranscriptWriter:
    """人类可读 transcript：data/transcripts/session-<id>.log。"""

    def __init__(self, transcripts_dir: Path, session_id: str):
        self.path = Path(transcripts_dir) / f"session-{session_id}.log"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, role: str, text: str) -> None:
        # 落盘前脱敏（§536）：transcript 是人类可读产物，凭据不得进入。
        text = redact_secrets(text) or ""
        with self.path.open("a", encoding="utf-8") as f:
            f.write(f"[{utc_now_iso()}] {role}:\n{text}\n\n")
