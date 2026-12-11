"""judge 校准数据集（Direction 2 · C3，设计文档 §11 人类校准）。

JSONL 格式，每行一条：``{task_id, task, candidate, task_type, reference?, human_verdict?}``。
提供读写，使 ``calibration.run_calibration`` 能跑真实人工标注数据（judge 达标的数据侧）。
"""

from __future__ import annotations

import json
from pathlib import Path

from sn_agent.eval.judge import EvalSample


def load_labeled_samples(path: str | Path) -> tuple[list[EvalSample], dict[str, str]]:
    """读取 JSONL，返回 (样本列表, {task_id: 人工判定})。缺 human_verdict 的行不入标注。"""
    samples: list[EvalSample] = []
    labels: dict[str, str] = {}
    text = Path(path).read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        samples.append(EvalSample(
            task_id=str(d["task_id"]),
            task=str(d.get("task", "")),
            candidate=str(d.get("candidate", "")),
            task_type=str(d.get("task_type", "general")),
            reference=d.get("reference"),
        ))
        if d.get("human_verdict"):
            labels[str(d["task_id"])] = str(d["human_verdict"])
    return samples, labels


def append_sample(path: str | Path, record: dict) -> None:
    """追加一条标注记录（JSONL）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def collect_unlabeled_runs(
    data_dir: str | Path,
    dataset_path: str | Path,
    limit: int = 30,
) -> list[dict]:
    """收集尚未进标注集的已结束 run（新在前），供 ``sn-agent label`` 交互标注。

    candidate 取 session.json 的 final_content（已脱敏截断）——判分对象与
    judge 看到的一致；无 task 或未结束的 run 跳过。
    """
    dataset_path = Path(dataset_path)
    labeled: set[str] = set()
    if dataset_path.exists():
        for line in dataset_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    labeled.add(str(json.loads(line).get("task_id")))
                except json.JSONDecodeError:
                    continue

    runs_root = Path(data_dir) / "runs"
    if not runs_root.exists():
        return []
    pending: list[dict] = []
    for run_dir in sorted(runs_root.iterdir(), reverse=True):
        if len(pending) >= limit:
            break
        session_path = run_dir / "session.json"
        if run_dir.name in labeled or not session_path.exists():
            continue
        try:
            session = json.loads(session_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not session.get("finished_at") or not session.get("task"):
            continue
        pending.append({
            "task_id": run_dir.name,
            "task": session["task"],
            "candidate": session.get("final_content") or "",
            "task_type": session.get("task_type") or "general",
            "reference": None,
            "_status": session.get("status"),
        })
    return pending


def save_labeled_samples(
    path: str | Path,
    samples: list[EvalSample],
    labels: dict[str, str] | None = None,
) -> None:
    """写 JSONL。"""
    labels = labels or {}
    lines: list[str] = []
    for s in samples:
        d = {
            "task_id": s.task_id,
            "task": s.task,
            "candidate": s.candidate,
            "task_type": s.task_type,
            "reference": s.reference,
        }
        if s.task_id in labels:
            d["human_verdict"] = labels[s.task_id]
        lines.append(json.dumps(d, ensure_ascii=False))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
