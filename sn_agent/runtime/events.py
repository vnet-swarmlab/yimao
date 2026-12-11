"""Unified append-only event stream for agent runtime state."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from sn_agent.utils.redaction import redact_tree

EVENT_SCHEMA_VERSION = 1


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True, slots=True)
class AgentEvent:
    """One immutable fact emitted by the runtime."""

    event_id: str
    sequence: int
    run_id: str
    event_type: str
    payload: dict[str, Any]
    timestamp: str
    task_epoch: int = 1
    step: int = 0
    parent_run_id: str | None = None
    # 分支树的父节点（同一 run 内）。``parent_run_id`` 记的是 run 之间的血缘
    # （子智能体←父 run），这里记的是**事件之间**的血缘，两者不是一回事。
    # 有了它，历史就从一条直线变成一棵树：可以从任意历史点分叉重跑。
    # 老日志没有此字段 → None，读取时自动退化为线性流，行为不变。
    parent_event_id: str | None = None
    schema_version: int = EVENT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AgentEvent":
        payload = value.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("event payload must be an object")
        return cls(
            event_id=str(value["event_id"]),
            sequence=int(value["sequence"]),
            run_id=str(value["run_id"]),
            event_type=str(value["event_type"]),
            payload=payload,
            timestamp=str(value["timestamp"]),
            task_epoch=int(value.get("task_epoch", 1)),
            step=int(value.get("step", 0)),
            parent_run_id=(
                str(value["parent_run_id"])
                if value.get("parent_run_id") is not None
                else None
            ),
            parent_event_id=(
                str(value["parent_event_id"])
                if value.get("parent_event_id") is not None
                else None
            ),
            schema_version=int(value.get("schema_version", EVENT_SCHEMA_VERSION)),
        )


class EventStore:
    """Append-only JSONL store with monotonic per-run event sequence."""

    def __init__(
        self,
        path: str | Path,
        run_id: str,
        *,
        parent_run_id: str | None = None,
        task_epoch_fn: Callable[[], int] | None = None,
    ) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self.parent_run_id = parent_run_id
        self.task_epoch_fn = task_epoch_fn
        self._next_sequence: int | None = None
        self._head_event_id: str | None = None
        self._head_loaded = False

    def _load_head(self) -> None:
        """把写入头对齐到当前日志的最后一个事件（按 sequence）。

        重开 store 时必须续在原分支末端，否则新事件会挂成孤立根节点，
        ``read_branch`` 就读不到之前的历史。
        """
        if self._head_loaded:
            return
        events = self.read_all()
        self._head_event_id = events[-1].event_id if events else None
        self._next_sequence = max((event.sequence for event in events), default=0) + 1
        self._head_loaded = True

    def append(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        step: int = 0,
        task_epoch: int | None = None,
    ) -> AgentEvent:
        self._load_head()
        if self._next_sequence is None:
            self._next_sequence = max(
                (event.sequence for event in self.read_all()),
                default=0,
            ) + 1
        epoch = (
            int(task_epoch)
            if task_epoch is not None
            else int(self.task_epoch_fn() if self.task_epoch_fn is not None else 1)
        )
        event = AgentEvent(
            event_id=f"evt_{uuid.uuid4().hex}",
            sequence=self._next_sequence,
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            parent_event_id=self._head_event_id,
            task_epoch=max(1, epoch),
            step=max(0, int(step)),
            event_type=event_type,
            payload=redact_tree(payload or {}),
            timestamp=_utc_now_iso(),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        encoded = (json.dumps(event.to_dict(), ensure_ascii=False) + "\n").encode("utf-8")
        with self.path.open("a+b") as stream:
            # Preserve a torn last record for audit, but never concatenate the
            # next valid event onto it and silently lose that event on replay.
            stream.seek(0, 2)
            if stream.tell():
                stream.seek(-1, 2)
                if stream.read(1) != b"\n":
                    stream.write(b"\n")
            stream.write(encoded)
        self._next_sequence += 1
        self._head_event_id = event.event_id
        return event

    def read_all(self) -> list[AgentEvent]:
        if not self.path.exists():
            return []
        events: list[AgentEvent] = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    continue
                event = AgentEvent.from_dict(value)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            if event.run_id == self.run_id:
                events.append(event)
        return sorted(events, key=lambda event: event.sequence)

    def fork_at(self, event_id: str) -> None:
        """把写入头移到指定事件，之后的 append 从该点分叉成新分支。

        用途：进化闭环的配对检验要求 baseline 与 candidate **起点完全相同**。
        以前只能重跑整个任务（起点不可控、噪声大），现在可以在同一历史点分两
        条枝各跑一次，差异只来自被测改动本身。

        原分支不受影响——日志是追加式的，两条枝共享分叉点之前的全部事件。
        """
        known = {event.event_id for event in self.read_all()}
        if event_id not in known:
            raise ValueError(f"分叉点不存在于本 run 的事件流：{event_id}")
        self._head_event_id = event_id
        self._head_loaded = True

    def head_event_id(self) -> str | None:
        """当前写入头（最近一次 append 的事件，或 fork_at 指定的点）。"""
        self._load_head()
        return self._head_event_id

    def read_branch(self, leaf_event_id: str | None = None) -> list[AgentEvent]:
        """返回从根到指定叶子这一条分支上的事件（时间正序）。

        ``leaf_event_id`` 缺省用当前写入头。没有分叉时结果与 ``read_all``
        一致，因此调用方可以无条件改用本方法。

        兼容老日志：升级前写的事件没有 ``parent_event_id``，向上回溯会在那里
        断掉。规则是——回溯到父指针为空的事件后，把 sequence 更小的事件按序
        补在前面。这条规则同时覆盖两种情况：升级前后的衔接，以及从老日志的
        某个点分叉。
        """
        events = self.read_all()
        if not events:
            return []
        leaf = leaf_event_id if leaf_event_id is not None else self.head_event_id()
        by_id = {event.event_id: event for event in events}
        if leaf is None or leaf not in by_id:
            return events  # 头未知（如全是老事件）→ 退化为线性
        chain: list[AgentEvent] = []
        seen: set[str] = set()
        cursor: str | None = leaf
        while cursor is not None and cursor in by_id and cursor not in seen:
            seen.add(cursor)
            event = by_id[cursor]
            chain.append(event)
            cursor = event.parent_event_id
        chain.reverse()
        # 链首若不是全局最早的事件，说明断在老日志上，补齐更早的线性前缀
        prefix = [e for e in events if e.sequence < chain[0].sequence]
        return prefix + chain

    def branch_leaves(self) -> list[AgentEvent]:
        """所有分支末端（没有任何事件以之为父）。分叉后用它列出并行的枝。"""
        events = self.read_all()
        referenced = {e.parent_event_id for e in events if e.parent_event_id}
        return [e for e in events if e.event_id not in referenced]

    def replay(self, reducer: Any, initial_state: Any) -> Any:
        state = initial_state
        for event in self.read_all():
            state = reducer.apply(state, event)
        return state

    def replay_branch(
        self,
        reducer: Any,
        initial_state: Any,
        *,
        leaf_event_id: str | None = None,
    ) -> Any:
        """只重放一条分支上的事件。``replay`` 的分支版本。"""
        state = initial_state
        for event in self.read_branch(leaf_event_id):
            state = reducer.apply(state, event)
        return state

    def append_many(
        self,
        records: Iterable[tuple[str, dict[str, Any]]],
        *,
        step: int = 0,
    ) -> list[AgentEvent]:
        return [
            self.append(event_type, payload, step=step)
            for event_type, payload in records
        ]
