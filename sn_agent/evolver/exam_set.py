"""考卷集治理（方案B：exam set 构建与 train/frozen 隔离，设计文档 §945）。

从**自己的历史 runs** 抽样构建考卷（不引外部数据集）：失败任务验证"修好了"、
成功任务验证"没修坏"。拆两份：

- ``exam_train.jsonl``：日常 gate 用；
- ``exam_frozen.jsonl``：只在 promote（canary/stable）前跑，**永不参与补丁生成**，
  防止候选补丁过拟合考卷。

条目带 ``stateful`` 标记：有状态环境复跑配对失真，此类任务默认不进
真跑配对 gate（由调用方过滤）。构建确定性（固定排序+固定步长交替分配），可重建。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from sn_agent.runtime.trace import TraceRecorder, is_valid_run_dir


@dataclass
class ExamItem:
    """一条考卷任务。"""

    task: str
    source_run: str = ""
    outcome: str = ""          # 抽样时该 run 的结论（pass/fail），仅供追溯
    stateful: bool = False     # 有状态环境任务：不进真跑配对


def exam_train_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "evolver" / "exam_train.jsonl"


def exam_frozen_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "evolver" / "exam_frozen.jsonl"


def _write_items(path: Path, items: list[ExamItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(i), ensure_ascii=False) for i in items]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_exam_items(path: str | Path) -> list[ExamItem]:
    """读取考卷（不存在返回空）。损坏行跳过。"""
    p = Path(path)
    if p.parent.name == "evolver" and p.name in {"exam_train.jsonl", "exam_frozen.jsonl"}:
        from sn_agent.evolver.control_store import read_document
        partition = read_document(p.parent.parent, "exam_partition")
        if partition is not None:
            key = "train" if p.name == "exam_train.jsonl" else "frozen"
            return [ExamItem(**item) for item in partition[key]]
    if not p.exists():
        return []
    items: list[ExamItem] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        task = str(d.get("task", "")).strip()
        if not task:
            continue
        items.append(ExamItem(
            task=task,
            source_run=str(d.get("source_run", "")),
            outcome=str(d.get("outcome", "")),
            stateful=bool(d.get("stateful", False)),
        ))
    return items


def gateable_tasks(items: list[ExamItem]) -> list[str]:
    """可进真跑配对 gate 的任务文本（排除 stateful）。"""
    return [i.task for i in items if not i.stateful]


def build_exam_set(
    data_dir: str | Path,
    train_size: int = 5,
    frozen_size: int = 3,
    stateful_task_types: Iterable[str] = (),
    min_gateable: int = 0,
    refresh: bool = False,
) -> tuple[list[ExamItem], list[ExamItem]]:
    """从历史 runs 抽样构建 train/frozen 考卷并落盘。返回 (train, frozen)。

    抽样策略：按 run_id 排序（确定性），任务文本去重；失败任务优先（验证"修好了"），
    成功任务补足（验证"没修坏"）；train/frozen 交替分配、互不重叠。

    ``stateful_task_types``（通用、任务无关）：其中的 task_type 标记为 stateful——
    这类任务真跑配对不可靠，gate 由调用方据此改走 replay 对照。

    ``min_gateable``：train 里至少保证这么多条**可真跑配对**（非 stateful）的任务。
    存在的理由是实测教训：历史 run 以 interactive_env 为主，纯按顺序取前 N 条时
    train 5 条里只剩 1 条可 gate、frozen 3 条里 0 条——配对检验拿 1 个任务做，
    统计上没有意义，gate 名存实亡。设为 0 保持旧行为。
    """
    data_dir = Path(data_dir)
    if not refresh and load_exam_items(exam_frozen_path(data_dir)) and exam_train_path(data_dir).exists():
        return load_exam_items(exam_train_path(data_dir)), load_exam_items(exam_frozen_path(data_dir))
    stateful = set(stateful_task_types)
    runs_root = data_dir / "runs"
    failed: list[ExamItem] = []
    passed: list[ExamItem] = []
    seen_tasks: set[str] = set()
    from sn_agent.evolver.state import EvolverState
    consumed_runs = set(EvolverState.load(data_dir).processed_run_ids)
    consumed_tasks = {
        " ".join(run.task.casefold().split())
        for rid in consumed_runs
        if (run := TraceRecorder(runs_root / rid).read_run()) is not None
    }
    def can_freeze(item):
        return item.source_run not in consumed_runs and " ".join(item.task.casefold().split()) not in consumed_tasks

    run_dirs = sorted(runs_root.iterdir()) if runs_root.exists() else []
    for run_dir in run_dirs:
        if not is_valid_run_dir(run_dir):
            continue
        run = TraceRecorder(run_dir).read_run()
        if run is None:
            continue
        task = (run.task or "").strip()
        identity = " ".join(task.casefold().split())
        if not task or identity in seen_tasks:
            continue
        seen_tasks.add(identity)
        from sn_agent.eval.outcomes import completion_verdict

        outcome = completion_verdict(run)
        if outcome == "unknown":
            continue
        item = ExamItem(
            task=task, source_run=run.session_id, outcome=outcome,
            stateful=(run.task_type in stateful),
        )
        (failed if outcome == "fail" else passed).append(item)

    existing_train = load_exam_items(exam_train_path(data_dir))
    existing_frozen = load_exam_items(exam_frozen_path(data_dir))
    if refresh and existing_frozen:
        # Append only: existing membership is immutable, including task duplicates.
        seen = {" ".join(item.task.casefold().split()) for item in existing_train + existing_frozen}
        for item in failed + passed:
            identity = " ".join(item.task.casefold().split())
            if identity in seen:
                continue
            if len(existing_frozen) < frozen_size and can_freeze(item):
                existing_frozen.append(item)
                seen.add(identity)
            elif len(existing_train) < train_size:
                existing_train.append(item)
                seen.add(identity)
        _persist_exam_set(data_dir, existing_train, existing_frozen)
        return existing_train, existing_frozen

    # 失败优先 + 成功补足；交替分配 train/frozen（确定性、不重叠）
    ordered = failed + passed
    train: list[ExamItem] = []
    frozen: list[ExamItem] = []

    # 先按下限预留可 gate 的任务，再走原有交替分配。顺序取自同一个确定性列表，
    # 因此重建结果仍然可复现。
    # train 与 frozen 都要预留：frozen 是 promote 前的门，只放 stateful 任务的话
    # 那道门同样做不了配对检验（实测：只给 train 预留时 frozen 可 gate 数为 0）。
    reserved: set[int] = set()
    if min_gateable > 0:
        train_floor = min(min_gateable, train_size)
        frozen_floor = min(
            min_gateable * frozen_size // max(train_size, 1), frozen_size
        )
        for index, item in enumerate(ordered):
            if item.stateful:
                continue
            if len(train) < train_floor:
                train.append(item)
                reserved.add(index)
            elif len(frozen) < frozen_floor and can_freeze(item):
                frozen.append(item)
                reserved.add(index)
            else:
                break

    for i, item in enumerate(ordered):
        if i in reserved:
            continue
        if len(train) < train_size and (i % 2 == 0 or len(frozen) >= frozen_size):
            train.append(item)
        elif len(frozen) < frozen_size and can_freeze(item):
            frozen.append(item)
        if len(train) >= train_size and len(frozen) >= frozen_size:
            break

    _persist_exam_set(data_dir, train, frozen)
    return train, frozen


def training_run_ids(data_dir: str | Path, run_ids: list[str]) -> list[str]:
    """Exclude frozen tasks and descendants, even when explicitly requested."""
    frozen = load_exam_items(exam_frozen_path(data_dir))
    if not frozen:
        return run_ids
    excluded = {item.source_run for item in frozen}
    tasks = {" ".join(item.task.casefold().split()) for item in frozen}
    runs = {}
    root = Path(data_dir) / "runs"
    for path in root.iterdir() if root.exists() else []:
        if is_valid_run_dir(path):
            run = TraceRecorder(path).read_run()
            if run:
                runs[path.name] = run
                if " ".join(run.task.casefold().split()) in tasks:
                    excluded.add(path.name)
    changed = True
    while changed:
        old = len(excluded)
        for rid, run in runs.items():
            if run.parent_id in excluded:
                excluded.add(rid)
        changed = len(excluded) != old
    return [rid for rid in run_ids if rid not in excluded]


def _persist_exam_set(data_dir, train, frozen):
    from sn_agent.evolver.control_store import atomic_json, write_document
    payload = {"train": [asdict(item) for item in train], "frozen": [asdict(item) for item in frozen]}
    version = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    archive = Path(data_dir) / "evolver" / "exam_sets" / f"{version}.json"
    if not archive.exists():
        atomic_json(archive, payload)
    # Publish both memberships together. JSONL files are compatibility exports;
    # readers use this committed partition even if export is interrupted.
    write_document(data_dir, "exam_partition", {**payload, "version": version},
                   export=Path(data_dir) / "evolver" / "exam_manifest.json")
    _write_items(exam_train_path(data_dir), train)
    _write_items(exam_frozen_path(data_dir), frozen)
