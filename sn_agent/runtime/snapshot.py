"""环境快照（Direction 3 · F1，设计文档 §920 长程基建 checkpoint 与环境快照）。

在某个 step 捕获环境状态，落 ``snapshots.jsonl``，供回退恢复 / 分支对照 / segment 回放
（F2）作为起点。快照内容是环境相关的自由 dict（由具体环境适配器填充）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sn_agent.runtime.trace import utc_now_iso


@dataclass
class EnvironmentSnapshot:
    """某 step 的环境状态快照。"""

    snapshot_id: str
    step: int
    state: dict = field(default_factory=dict)
    segment_id: str | None = None
    timestamp: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "EnvironmentSnapshot":
        d = json.loads(line)
        return cls(
            snapshot_id=str(d.get("snapshot_id", "")),
            step=int(d.get("step", 0)),
            state=dict(d.get("state", {})),
            segment_id=d.get("segment_id"),
            timestamp=str(d.get("timestamp", "")),
        )


class SnapshotStore:
    """run 目录下的环境快照存储（snapshots.jsonl）。"""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "snapshots.jsonl"

    def save(
        self,
        step: int,
        state: dict,
        segment_id: str | None = None,
    ) -> EnvironmentSnapshot:
        snap = EnvironmentSnapshot(
            snapshot_id=f"snap-{step}",
            step=step,
            state=dict(state),
            segment_id=segment_id,
            timestamp=utc_now_iso(),
        )
        with self.path.open("a", encoding="utf-8") as f:
            f.write(snap.to_json() + "\n")
        return snap

    def all(self) -> list[EnvironmentSnapshot]:
        if not self.path.exists():
            return []
        out: list[EnvironmentSnapshot] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(EnvironmentSnapshot.from_json(line))
                except (json.JSONDecodeError, ValueError, TypeError):
                    continue
        return out

    def latest(self) -> EnvironmentSnapshot | None:
        snaps = self.all()
        return max(snaps, key=lambda s: s.step) if snaps else None

    def at_or_before(self, step: int) -> EnvironmentSnapshot | None:
        """最近的一个 step ≤ 给定 step 的快照（回退到最近健康 checkpoint）。"""
        candidates = [s for s in self.all() if s.step <= step]
        return max(candidates, key=lambda s: s.step) if candidates else None
