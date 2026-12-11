"""中断/未终结 run 的元信息修复（进化闭环鲁棒性）。

真实实证：被中断的 run（消息历史回滚）其 ``session.json`` 只是残桩——无 ``task``、
无 ``task_type``、``status`` 停在 "running"。进化闭环据此判分/归因/部署都会偏：judge
拿空 task 判出无意义 verdict，弱点归到 "general" → 沉淀的 skill 部署到错坐标。

修复策略（通用、幂等、只填空缺，不覆盖已有值）：
- ``task``：优先从**已脱敏**的 transcript 首个 user 消息恢复；退回 goal_state 根目标。
- ``task_type``：有 task 且类型缺省/general 时，用 taxonomy 关键词分类重定。
- ``status``："running" → "interrupted"（离线看，未终结的 run 就是失败样本）。

只在确有改动时写回 session.json（读原 dict 只更新对应键，未知字段零丢失）。放在
eval 层：judge_runs（eval）与 run_evolution（evolver→eval）都能复用，无循环依赖。
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from sn_agent.eval.taxonomy import classify, normalize
from sn_agent.runtime.trace import RunTrace, TraceRecorder
from sn_agent.utils.redaction import redact_secrets


def _task_from_transcript(run_dir: Path, data_root: Path) -> str:
    """从 transcript 首个 user 消息恢复任务文本（transcript 落盘时已脱敏）。"""
    path = Path(data_root) / "transcripts" / f"session-{run_dir.name}.log"
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if not line.rstrip().endswith("] user:"):
            continue
        body: list[str] = []
        for nxt in lines[index + 1:]:
            if not nxt.strip():
                break
            body.append(nxt)
        if body:
            return "\n".join(body).strip()
    return ""


def _task_from_goal_state(run_dir: Path) -> str:
    """退路：从 goal_state.json 的根目标恢复任务文本（脱敏）。"""
    path = run_dir / "goal_state.json"
    if not path.exists():
        return ""
    try:
        tree = (json.loads(path.read_text(encoding="utf-8")) or {}).get("tree") or {}
    except (json.JSONDecodeError, ValueError):
        return ""
    if not isinstance(tree, dict):
        return ""
    for key in ("goal", "description", "text", "name", "task"):
        value = tree.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def recover_run_meta(run_dir: str | Path, data_root: str | Path) -> RunTrace | None:
    """修复并（必要时）写回中断 run 的 task/task_type/status，返回修复后的 RunTrace。

    幂等：session.json 已完整 → 不读 transcript、不写盘。无法读取的 run 返回 None。
    """
    run_dir = Path(run_dir)
    recorder = TraceRecorder(run_dir)
    run = recorder.read_run()
    if run is None:
        return None

    changed = False
    if not run.task:
        task = _task_from_transcript(run_dir, data_root) or _task_from_goal_state(run_dir)
        task = redact_secrets(task).strip() if task else ""  # 双保险：凭据绝不入 task
        if task:
            run = replace(run, task=task)
            changed = True
    if run.task and normalize(run.task_type) == "general":
        classified = classify(run.task)
        if classified != run.task_type:
            run = replace(run, task_type=classified)
            changed = True
    if run.status == "running":
        run = replace(run, status="interrupted")
        changed = True

    if changed:
        raw = json.loads(recorder.session_path.read_text(encoding="utf-8"))
        raw.update(task=run.task, task_type=run.task_type, status=run.status)
        recorder.write_session_meta(raw)
    return run
