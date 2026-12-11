"""Run-end metrics attributed to the release actually loaded by the session.

Progress, completion and runtime health remain independent. Regression comparisons
use matching task/evaluator populations; rollback affects only the assessed channel.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger

from sn_agent.eval.outcomes import completion_assessment, completion_verdict
from sn_agent.evolver.deployer import _read_state, channel_version
from sn_agent.evolver.stall_detector import analyze_steps
from sn_agent.evolver.version_manager import VersionManager


def run_metrics_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "evolver" / "run_metrics.jsonl"


def _read_ledger(data_dir: str | Path) -> list[dict[str, Any]]:
    path = run_metrics_path(data_dir)
    if not path.exists():
        return []
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            lines.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    # Old ledger rows copied judge_verdict without its source. Recover that
    # source only from the matching run turn, in memory, never rewrite history.
    # An untraceable legacy "pass" must not become a successful baseline.
    sessions: dict[str, dict[str, Any]] = {}
    for row in lines:
        if "judge_scope" in row:
            continue
        run_id = str(row.get("run_id") or "")
        if run_id and Path(run_id).name == run_id and run_id not in {".", ".."}:
            if run_id not in sessions:
                try:
                    raw = json.loads((Path(data_dir) / "runs" / run_id / "session.json").read_text(encoding="utf-8"))
                    sessions[run_id] = raw if isinstance(raw, dict) else {}
                except (OSError, ValueError):
                    sessions[run_id] = {}
            session = sessions[run_id]
            same_turn = (
                row.get("turns") is not None and row["turns"] == session.get("turns")
            ) or (
                row.get("finished_at") and row["finished_at"] == session.get("finished_at")
            )
            if session and same_turn:
                row["judge_verdict"] = completion_assessment(session)
                row["task_outcome"] = session.get("task_outcome")
                row["judge_scope"] = "completion"
                continue
        if not row.get("judge_version"):
            row["judge_verdict"] = None
            row["judge_scope"] = "unknown"
    return lines


def record_run_metrics(run_id: str, data_dir: str | Path) -> dict[str, Any] | None:
    """run 收尾落一条指标账本（幂等键：run_id + turns）。

    REPL 多轮会话共享 run_id，每轮 turns 递增——按轮记样本，``stalled`` 只看
    本轮新增 steps（否则前轮的停滞会污染后续每一轮）。返回写入的记录；
    run 不存在/未结束/本轮已记录时返回 None。
    """
    data_dir = Path(data_dir)
    session_path = data_dir / "runs" / run_id / "session.json"
    if not session_path.exists():
        return None
    try:
        session = json.loads(session_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not session.get("finished_at"):
        return None
    turns = session.get("turns")
    previous = [line for line in _read_ledger(data_dir) if line.get("run_id") == run_id]
    if any(line.get("turns") == turns for line in previous):
        return None

    from sn_agent.runtime.trace import TraceRecorder

    steps = TraceRecorder(data_dir / "runs" / run_id).read_steps()
    prev_steps = max((line.get("steps") or 0 for line in previous), default=0)
    turn_steps = [s for s in steps if s.step > prev_steps]
    record = {
        "run_id": run_id,
        "turns": turns,
        "task_type": session.get("task_type"),
        "stable_version": session.get("release_version"),
        "release_hash": session.get("release_hash"),
        "progress_version": session.get("progress_version"),
        "turn_steps": len(turn_steps),
        "status": session.get("status"),
        "steps": session.get("steps", len(steps)),
        "stalled": analyze_steps(turn_steps).is_stalled(),
        # Completion and fitness are independent; progress pass is not success.
        "judge_verdict": completion_assessment(session),
        "judge_scope": "completion",
        "task_outcome": session.get("task_outcome"),
        "progress_score": session.get("progress_score"),
        "progress_verdict": session.get("progress_verdict"),
        # P2⑦ 真进度信号：agent 声明并回填到 goal 树的已完成子目标数（累计）
        "subgoals": _new_verified_subgoals(turn_steps, [s for s in steps if s.step <= prev_steps]),
        "finished_at": session.get("finished_at"),
    }
    path = run_metrics_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def _new_verified_subgoals(steps, prior_steps=None) -> int | None:
    from sn_agent.eval.progress import verified_subgoals
    signal = verified_subgoals(steps, 1, prior_steps=prior_steps)
    return int(signal.value) if signal and signal.has_signal else None


def _completed_subgoals(run_dir: Path) -> int:
    """从 goal_state.json 数已完成的声明子目标（P2⑦ 回填的 follows 子节点，累计）。"""
    path = Path(run_dir) / "goal_state.json"
    if not path.exists():
        return 0
    try:
        nodes = ((json.loads(path.read_text(encoding="utf-8")) or {})
                 .get("tree") or {}).get("nodes") or []
    except (json.JSONDecodeError, OSError):
        return 0
    return sum(1 for n in nodes
               if n.get("relation") == "follows" and n.get("status") == "completed")


def _side_metrics(lines: list[dict[str, Any]]) -> dict[str, float]:
    n = len(lines)
    metrics = {
        "outcome_coverage": sum(completion_verdict(r) in {"pass", "fail"} for r in lines) / n,
        "normal_exit_rate": sum(r.get("status") == "completed" for r in lines) / n,
        "stall_rate": sum(1 for r in lines if r.get("stalled")) / n,
    }
    observed_subgoals = [r["subgoals"] for r in lines if r.get("subgoals") is not None]
    if observed_subgoals:
        metrics["avg_subgoals"] = sum(observed_subgoals) / len(observed_subgoals)
    # 客观判分通过率：只在有判分样本时给出，避免「无判分」被当成 0 分误触发回滚。
    judged = [r for r in lines if completion_assessment(r) in ("pass", "fail")]
    if judged:
        metrics["success_rate"] = sum(completion_verdict(r) == "pass" for r in judged) / len(judged)
        metrics["pass_rate"] = sum(
            1 for r in judged if completion_verdict(r) == "pass"
        ) / len(judged)
    return metrics


def version_report(data_dir: str | Path) -> dict[str, Any]:
    """版本-指标面板数据（P3⑪）：把部署时间线与各版本真实运行指标 join 起来。

    ``releases.json`` 的 history 给"每个版本部署了什么"，``run_metrics.jsonl`` 给
    "该版本上跑了多少 run、成功率/停滞率如何"。无运行样本的版本指标为 None（优雅降级）。
    纯函数，供 CLI 渲染与测试复用。
    """
    data_dir = Path(data_dir)
    _vm, history = _read_state(data_dir)
    ledger = _read_ledger(data_dir)
    by_version: dict[str, list[dict[str, Any]]] = {}
    for rec in ledger:
        by_version.setdefault(rec.get("stable_version"), []).append(rec)
    stable = channel_version(data_dir, "stable")
    shadow = channel_version(data_dir, "shadow")

    rows: list[dict[str, Any]] = []
    for entry in history:
        version = entry.get("version_after")
        runs = by_version.get(version, [])
        metrics = _side_metrics(runs) if runs else None
        rows.append({
            "version": version,
            "candidate_id": entry.get("candidate_id"),
            "asset_kind": entry.get("asset_kind"),
            "content": entry.get("content") or "",
            "deployed_success_rate": (entry.get("metrics_at_deploy") or {}).get("success_rate"),
            "n_runs": len(runs),
            "success_rate": metrics.get("success_rate") if metrics else None,
            "stall_rate": metrics["stall_rate"] if metrics else None,
            "avg_subgoals": metrics.get("avg_subgoals") if metrics else None,
            "is_stable": version == stable,
            "is_shadow": version == shadow,
        })
    rows.reverse()  # 最新在上
    return {"rows": rows, "stable": stable, "shadow": shadow, "total_deploys": len(history)}


def check_regression(
    data_dir: str | Path,
    *,
    min_runs: int = 2,
    window: int = 5,
    tolerance: float = 0.25,
) -> dict[str, Any] | None:
    """对最近一次部署做线上指标回归判定；触发即自动回滚。

    返回判定结果 dict（含 rolled_back/reasons/before/after）；
    无部署、stable 未指向该部署、或两侧样本不足时返回 None（证据不足不动作）。
    """
    data_dir = Path(data_dir)
    _, history = _read_state(data_dir)
    if not history:
        return None
    stable = channel_version(data_dir, "stable")
    entry = next((item for item in reversed(history) if item.get("version_after") == stable), {})
    version_before = entry.get("previous_channels", {}).get("stable")
    version_after = entry.get("version_after")
    if not version_before or not version_after:
        return None
    # 哨兵只守 stable：该部署未晋级 stable（或已被回滚）则无事可做
    if channel_version(data_dir, "stable") != version_after:
        return None

    ledger = _read_ledger(data_dir)
    baseline = [r for r in ledger if r.get("stable_version") == version_before][-window:]
    post = [r for r in ledger if r.get("stable_version") == version_after][-window:]
    # A task family and evaluator form one comparison population.
    if post:
        family, evaluator = post[-1].get("task_type"), post[-1].get("progress_version")
        baseline = [r for r in baseline if (r.get("task_type"), r.get("progress_version")) == (family, evaluator)]
        post = [r for r in post if (r.get("task_type"), r.get("progress_version")) == (family, evaluator)]
    if len(baseline) < min_runs or len(post) < min_runs:
        return None

    before, after = _side_metrics(baseline), _side_metrics(post)
    need, reasons = VersionManager().should_rollback(before, after, tolerance=tolerance)
    result = {
        "version_before": version_before,
        "version_after": version_after,
        "baseline_runs": len(baseline),
        "post_runs": len(post),
        "before": before,
        "after": after,
        "rolled_back": False,
        "reasons": reasons,
    }
    if need:
        from sn_agent.evolver.deployer import rollback_channel

        rollback_channel(data_dir, "stable", expected_version=version_after)
        result["rolled_back"] = True
        logger.warning(
            "回归哨兵触发自动回滚 {} → {}：{}",
            version_after, version_before, "；".join(reasons),
        )
    return result


def metric_discrimination(data_dir: str | Path) -> dict[str, dict[str, Any]]:
    """各候选指标在当前样本上的区分度，用来判断考卷还测不测得出差别。

    存在的理由（实测）：94 条 run 样本里 ``status`` 有 86 条 completed、
    ``judge_verdict`` 13 条 pass 且**零条 fail**——二元指标全部触顶，再怎么进化
    也测不出提升。同一批样本里 ``steps`` 有 68 个不同取值、``subgoals`` 有 31 个，
    连续量仍有充足区分度。

    返回 ``{指标名: {"distinct": 不同取值数, "min":…, "max":…, "saturated": bool}}``。
    ``saturated`` 表示该指标已无区分能力（取值单一），换考卷或换指标才有意义。
    """
    ledger = _read_ledger(data_dir)
    if not ledger:
        return {}

    def _stat(values: list[float]) -> dict[str, Any]:
        clean = [v for v in values if v is not None]
        if not clean:
            return {"samples": 0, "distinct": 0, "saturated": True}
        return {
            "samples": len(clean),
            "distinct": len(set(clean)),
            "min": min(clean),
            "max": max(clean),
            "saturated": len(set(clean)) <= 1,
        }

    judged = [r for r in ledger if completion_assessment(r) in ("pass", "fail")]
    return {
        "success_rate": _stat(
            [1.0 if completion_verdict(r) == "pass" else 0.0 for r in judged]
        ),
        "pass_rate": _stat(
            [1.0 if completion_verdict(r) == "pass" else 0.0 for r in judged]
        ),
        "stall_rate": _stat([1.0 if r.get("stalled") else 0.0 for r in ledger]),
        "steps": _stat([r.get("steps") for r in ledger]),
        "subgoals": _stat([r.get("subgoals") for r in ledger]),
    }


def check_stagnation(
    data_dir: str | Path,
    *,
    min_deploys: int = 5,
    min_runs_per_version: int = 2,
    epsilon: float = 0.02,
    metric: str = "success_rate",
) -> dict[str, Any] | None:
    """部署级平台期判定：连续多次部署都没把最好成绩往前推，说明当前搜索方向已榨干。

    与 ``check_regression`` 互为 Guard 的两半——那个防「改坏了」，这个防「原地打转」。
    只有回滚没有平台期检测时，系统会在局部最优上无限微调却无人察觉（实证：已接受
    216 条规则，但没有任何机制会指出「最近这些都没用」）。

    判据：按部署顺序取每个版本的 ``success_rate``（样本不足的版本跳过，不算数），
    走一遍找最后一次「最好成绩前进超过 epsilon」的位置，其后的评估版本数即
    ``deploys_since_gain``；达到 ``min_deploys`` 即判定平台期。

    区分两种「不涨」——二者的处方完全相反，混为一谈会把人引向错误动作：
    - **平台期**：成绩卡在天花板以下不动，说明当前搜索方向已榨干，该换弱点来源。
    - **指标触顶**：``success_rate`` 已到 1.0，再涨在数学上就不可能。此时信号恒为真、
      退化成噪声；真正该做的是换更难的考卷，而不是调搜索策略。
      （实证：真实账本里 11 个有样本的版本，最好成绩自 0.1.1 起就是 1.0。）

    诚实边界：
    - 只用 ``success_rate`` 单指标，保证跨版本可比；其余指标仅随信号带出供参考。
    - 样本不足的版本被跳过而非记为 0，避免「没跑过」被误判成「没进步」。
    - 这是**检测**，不含「怎么扩大搜索」的动作——扩大哪一维需要显式决定。
    """
    data_dir = Path(data_dir)
    _, history = _read_state(data_dir)
    if not history:
        return None

    ledger = _read_ledger(data_dir)
    by_version: dict[str, list[dict[str, Any]]] = {}
    for rec in ledger:
        by_version.setdefault(rec.get("stable_version"), []).append(rec)

    evaluated: list[dict[str, Any]] = []
    for entry in history:
        version = entry.get("version_after")
        runs = by_version.get(version, [])
        if len(runs) < min_runs_per_version:
            continue  # 无证据的版本不参与判定
        metrics = _side_metrics(runs)
        if metric not in metrics:
            continue  # 该版本没有此指标的样本（如无判分时的 pass_rate）
        evaluated.append({
            "version": version,
            "candidate_id": entry.get("candidate_id"),
            "n_runs": len(runs),
            "metric": metric,
            "value": metrics[metric],
            "success_rate": metrics["success_rate"],
            "stall_rate": metrics["stall_rate"],
        })
    if len(evaluated) < min_deploys:
        return None

    best = evaluated[0]["value"]
    best_index, best_version = 0, evaluated[0]["version"]
    for index, row in enumerate(evaluated[1:], start=1):
        if row["value"] > best + epsilon:
            best, best_index, best_version = row["value"], index, row["version"]
    deploys_since_gain = len(evaluated) - 1 - best_index
    if deploys_since_gain < min_deploys:
        return None

    # 比率类指标上界是 1.0；计数类（avg_subgoals 等）无固定上界，不谈触顶。
    is_ratio = metric.endswith("_rate")
    return {
        "stagnated": True,
        "metric": metric,
        # 触顶：成绩已达上界，"不涨"是必然而非搜索枯竭——处方是换更难的考卷
        "saturated": bool(is_ratio and best >= 1.0 - epsilon),
        "deploys_since_gain": deploys_since_gain,
        "best_value": best,
        "best_success_rate": best,   # 兼容既有调用方
        "best_version": best_version,
        "evaluated_deploys": len(evaluated),
        "recent": evaluated[-min_deploys:],
    }


def run_end_sentinel(run_id: str, data_dir: str | Path, config: Any = None) -> str | None:
    """run 收尾一站式：记账本 + 回归判定。失败不影响退出码（哨兵不可炸 run）。

    返回给终端的醒目消息（仅回滚时）；其余情况返回 None。
    """
    evolution_cfg = getattr(config, "evolution", None)
    if evolution_cfg is not None and not getattr(evolution_cfg, "enable", True):
        return None
    sentinel_cfg = getattr(evolution_cfg, "sentinel", None)
    if sentinel_cfg is not None and not sentinel_cfg.enable:
        return None
    kwargs: dict[str, Any] = {}
    if sentinel_cfg is not None:
        kwargs = {
            "min_runs": sentinel_cfg.min_runs,
            "window": sentinel_cfg.window,
            "tolerance": sentinel_cfg.tolerance,
        }
    try:
        record_run_metrics(run_id, data_dir)
        from sn_agent.evolver.canary import assess
        trial = assess(data_dir, min_runs=kwargs.get("min_runs", 2), tolerance=kwargs.get("tolerance", .25))
        if trial and trial["state"] == "rollback":
            return f"灰度版本 {trial['version']} 已回滚：{trial['reason_code']}"
        result = check_regression(data_dir, **kwargs)
    except Exception as exc:
        logger.warning("回归哨兵执行失败（run {}）：{}", run_id, exc)
        return None
    if result and result["rolled_back"]:
        return (
            f"⚠ 回归哨兵：部署 {result['version_after']} 相比 "
            f"{result['version_before']} 出现退化（{'；'.join(result['reasons'])}），"
            "已自动回滚"
        )
    return None
