"""进化状态层（方案D：游标 + 候选去重，落 ``evolver/state.json``）。

让进化可增量、幂等：
- ``processed_run_ids``：已被进化管道消费过的 run（游标）——``evolve`` 缺省只吃新 runs；
- ``processed_steps``：消费时该 run 的步数——连续续跑会让同一 session 在被消费后继续
  增长（真实实证：run 被 cycle 消费时 87 步、16 秒后续跑 +71 步），步数超过记录值的
  run 重新入选，否则续跑新增的轨迹证据永远不会被挖掘；
- ``candidate_keys``：已生成候选的去重键（weakness_id + content 哈希）——同一弱点同一
  内容不重复产候选（run 重新入选后旧弱点不会重复产出候选，靠此键兜底）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from sn_agent.runtime.trace import is_valid_run_dir


def state_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "evolver" / "state.json"


@dataclass
class EvolverState:
    """进化游标状态。"""

    processed_run_ids: list[str] = field(default_factory=list)
    processed_steps: dict[str, int] = field(default_factory=dict)
    candidate_keys: list[str] = field(default_factory=list)

    def is_processed(self, run_id: str) -> bool:
        return run_id in set(self.processed_run_ids)

    def mark_processed(
        self, run_ids: list[str], steps: dict[str, int] | None = None
    ) -> None:
        seen = set(self.processed_run_ids)
        for rid in run_ids:
            if rid not in seen:
                self.processed_run_ids.append(rid)
                seen.add(rid)
            if steps and rid in steps:
                self.processed_steps[rid] = int(steps[rid])

    @staticmethod
    def candidate_key(weakness_id: str, content: str) -> str:
        digest = hashlib.sha256(content.strip().encode("utf-8")).hexdigest()
        return f"{weakness_id}:{digest}"

    def is_duplicate_candidate(self, weakness_id: str, content: str) -> bool:
        keys = set(self.candidate_keys)
        legacy = f"{weakness_id}:" + hashlib.sha1(content.strip().encode()).hexdigest()[:12]
        return self.candidate_key(weakness_id, content) in keys or legacy in keys

    def mark_candidates(self, keys: list[str]) -> None:
        seen = set(self.candidate_keys)
        for key in keys:
            if key not in seen:
                self.candidate_keys.append(key)
                seen.add(key)

    # ---- 持久化 ----

    def save(self, data_dir: str | Path) -> None:
        path = state_path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "processed_run_ids": self.processed_run_ids,
            "processed_steps": self.processed_steps,
            "candidate_keys": self.candidate_keys,
        }
        from sn_agent.evolver.control_store import write_document

        write_document(data_dir, "cursor", payload, export=path)

    @classmethod
    def load(cls, data_dir: str | Path) -> "EvolverState":
        path = state_path(data_dir)
        from sn_agent.evolver.control_store import read_document

        try:
            data = read_document(data_dir, "cursor", legacy=path) or {}
        except (json.JSONDecodeError, ValueError):
            return cls()
        return cls(
            processed_run_ids=list(data.get("processed_run_ids", [])),
            processed_steps={
                k: int(v) for k, v in (data.get("processed_steps") or {}).items()
            },
            candidate_keys=list(data.get("candidate_keys", [])),
        )


def _run_steps(run_dir: Path) -> int:
    """读 session.json 的 steps 计数；缺失/损坏按 0（不触发重新入选）。"""
    try:
        data = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
        return int(data.get("steps") or 0)
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return 0


def discover_new_runs(data_dir: str | Path, state: EvolverState) -> list[str]:
    """列出待进化消费的 run id（按名字排序，确定性）。

    两类入选：① 从未消费过；② 消费后续跑增长（当前步数 > 消费时记录的步数）。
    旧格式 state（无 processed_steps 记录）的已消费 run 视为已完整消费，不重新入选。
    """
    runs_root = Path(data_dir) / "runs"
    if not runs_root.exists():
        return []
    processed = set(state.processed_run_ids)
    fresh: list[str] = []
    for d in runs_root.iterdir():
        if not is_valid_run_dir(d) or not (d / "session.json").exists():
            continue
        if d.name not in processed:
            fresh.append(d.name)
            continue
        recorded = state.processed_steps.get(d.name)
        if recorded is not None and _run_steps(d) > recorded:
            fresh.append(d.name)
    from sn_agent.evolver.exam_set import training_run_ids

    return training_run_ids(data_dir, sorted(fresh))
