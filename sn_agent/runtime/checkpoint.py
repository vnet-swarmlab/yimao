"""任务运行检查点：append-only、脱敏、可恢复。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sn_agent.runtime.trace import utc_now_iso
from sn_agent.utils.redaction import redact_secrets, redact_tree


@dataclass(frozen=True)
class RuntimeCheckpoint:
    sequence: int
    phase: str
    iteration: int
    working_memory: str
    goal_state: dict[str, Any] | None
    segment_id: str | None
    payload: dict[str, Any]
    timestamp: str


class CheckpointStore:
    def __init__(self, run_dir: str | Path) -> None:
        self.path = Path(run_dir) / "checkpoints.jsonl"
        # 进程内状态：sequence 计数与 goal_state 去重指纹。首次 append 读一次文件尾
        # 初始化，之后不再每步全量重读（旧实现 append→latest→all 是 O(n²) I/O）。
        self._next_sequence: int | None = None
        self._last_goal_state_hash: str | None = None

    @staticmethod
    def _redact(value: Any) -> Any:
        # 逐字符串值递归脱敏，绝不"序列化 JSON→正则替换→重解析"——后者会让贪婪的凭据
        # 值组吃掉结构性引号/花括号，把合法 JSON 改坏后 json.loads 崩溃（真实实证：
        # nc 拿到 telnet 二进制字节，checkpoint 落盘时整轮任务崩掉）。redact_tree 只碰
        # 字符串值、不碰结构，二进制/畸形内容零风险。
        return redact_tree(value)

    def append(
        self,
        payload: dict[str, Any],
        *,
        working_memory: str,
        goal_state: dict[str, Any] | None,
        segment_id: str | None,
    ) -> RuntimeCheckpoint:
        if self._next_sequence is None:
            latest = self.latest()
            self._next_sequence = (latest.sequence + 1) if latest else 1
        # goal_state 去重：与上一条指纹相同则写 None（快照重复占 checkpoint 体积 90%+），
        # 恢复方用 latest_goal_state() 向后扫描第一个非 None 快照。
        goal_state_hash = None
        if goal_state is not None:
            goal_state_hash = hashlib.sha256(
                json.dumps(goal_state, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
        unchanged = goal_state_hash is not None and goal_state_hash == self._last_goal_state_hash
        record = RuntimeCheckpoint(
            sequence=self._next_sequence,
            phase=str(payload.get("phase", "unknown")),
            iteration=int(payload.get("iteration", -1)),
            working_memory=redact_secrets(working_memory) or "",
            goal_state=None if (unchanged or goal_state is None) else self._redact(goal_state),
            segment_id=segment_id,
            payload=self._redact(payload),
            timestamp=utc_now_iso(),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        self._next_sequence += 1
        if goal_state_hash is not None:
            self._last_goal_state_hash = goal_state_hash
        return record

    def all(self) -> list[RuntimeCheckpoint]:
        if not self.path.exists():
            return []
        records: list[RuntimeCheckpoint] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                data = json.loads(line)
                records.append(RuntimeCheckpoint(**data))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
        return records

    def latest(self) -> RuntimeCheckpoint | None:
        records = self.all()
        return records[-1] if records else None

    def latest_goal_state(self) -> dict[str, Any] | None:
        """向后扫描第一个非 None 的 goal_state 快照（去重后 latest() 可能为 None）。"""
        for record in reversed(self.all()):
            if record.goal_state is not None:
                return record.goal_state
        return None
