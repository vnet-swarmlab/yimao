"""观察构建器（Phase 1 进化层 · P1.E1，设计文档 §5 / §11）。

从 run 级 trace（S0.3 的 ``session.json`` / RunTrace）构建近期观察批次，供
weakness_miner 消费。每条 Observation 汇总一次 run 的结果（task_type / 状态 /
pass-fail 结论 / 错误签名）。

    outcome 优先取评测 verdict（judge/人工）；正常结束但无评测时为 unknown。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from sn_agent.eval.outcomes import completion_verdict
from sn_agent.runtime.trace import TraceRecorder


def derive_outcome(status: str, verdict: str | None) -> str:
    """结论优先取 verdict；运行故障是 fail，正常结束/人工中断但未评测是 unknown。

    interrupted 是人工 /stop（环境事件），无评测时判 unknown 而非 fail——
    否则高中断场景（实证 21/33）把 task_type 失败率推高，催生 wk-tasktype-*
    伪规则。中断 run 若确有停滞，build_batch_from_runs 的停滞优先分支仍判 fail。
    """
    return completion_verdict({"status": status}, verdict_override=verdict)


@dataclass
class Observation:
    """一次 run 的观察摘要。"""

    task_id: str
    task_type: str
    status: str
    outcome: str  # pass / fail / unknown
    error_signature: str = ""
    # 白忙/停滞信号（方案②）：从 step 轨迹算的重复动作占比与主导动作 kind
    stalled: bool = False
    stall_ratio: float = 0.0
    stall_kind: str = ""
    stall_reason: str = ""
    semantic_no_progress_ratio: float = 0.0
    progress_recovery_count: int = 0
    n_steps: int = 0
    # 声明子目标停滞（PlanProgressMonitor 的离线版）：与动作级停滞互补
    plan_stalled: bool = False
    plan_flat_gap: int = 0
    plan_completed: int = 0
    # 数值成长停滞：环境反馈里被跟踪的数值指标（经验/等级等）无一在涨
    growth_stalled: bool = False
    growth_flat_keys: str = ""  # 逗号连接的平坦 key 列表


@dataclass
class ObservationBatch:
    """一批观察 + 聚合查询。"""

    observations: list[Observation] = field(default_factory=list)

    def by_task_type(self) -> dict[str, list[Observation]]:
        groups: dict[str, list[Observation]] = {}
        for obs in self.observations:
            groups.setdefault(obs.task_type, []).append(obs)
        return groups

    def failure_rate(self, task_type: str | None = None) -> float:
        items = [
            o for o in self.observations
            if (task_type is None or o.task_type == task_type)
            and o.outcome in ("pass", "fail")
        ]
        if not items:
            return 0.0
        return sum(1 for o in items if o.outcome == "fail") / len(items)


# 非能力事件标记：人工中断/进程被杀等环境事件，不是 agent 能力弱点。
# 实证：现库 20 条部署规则里 CancelledError×3、interrupted×2、exited with code -9×4
# 全是对这类事件的无效"修复"，挤占了规则配额（DEHO 上限 20）。
_NON_CAPABILITY_MARKERS = (
    "CancelledError",        # 人工 /stop 的 asyncio 尾迹
    "KeyboardInterrupt",     # 同族：人工 Ctrl-C
    "exited with code -9",   # kill -9 / OOM，环境事件
)


def _is_non_capability_event(text: str) -> bool:
    return any(marker in text for marker in _NON_CAPABILITY_MARKERS)


def _error_signature(run) -> str:
    """细粒度错误签名：优先工具错误（name:detail），其次终态 error，最后 status。

    非能力事件（人工中断、kill -9 等）返回 ""——不可归因为 agent 弱点,
    不进 recurring_error 聚合；该 run 若真有停滞，stall 类签名仍会捕获。
    """
    failed = getattr(run, "failed_tools", None) or []
    for top in failed:
        detail = str(top.get("detail", ""))
        if _is_non_capability_event(detail):
            continue  # 跳过环境事件，找下一个真实工具错误
        return f"tool:{top.get('name', '?')}:{detail[:60]}"
    error = getattr(run, "error", None)
    if error and not _is_non_capability_event(str(error)):
        return f"error:{str(error)[:80]}"
    if run.status == "interrupted" or (error and _is_non_capability_event(str(error))):
        return ""  # 人工中断：不可归因
    return run.status


def build_batch_from_runs(
    run_dirs: list[Path],
    verdicts: dict[str, str] | None = None,
) -> ObservationBatch:
    """从多个 run 目录读取 RunTrace，构建观察批次。无法读取的 run 跳过。

    结论优先级：显式传入 verdicts > run 自带 judge_verdict（judge_runs 写回）> status 兜底。
    """
    from sn_agent.evolver.stall_detector import (
        analyze_metric_growth,
        analyze_plan_progress,
        analyze_steps,
    )

    verdicts = verdicts or {}
    observations: list[Observation] = []
    for run_dir in run_dirs:
        recorder = TraceRecorder(Path(run_dir))
        run = recorder.read_run()
        if run is None:
            continue
        task_id = run.session_id or str(run_dir)
        steps = recorder.read_steps()
        stall = analyze_steps(steps)
        plan = analyze_plan_progress(steps)
        growth = analyze_metric_growth(steps)
        # 未正常收尾 + 客观停滞 → 判 fail，不被 judge 的宽松 pass 掩盖。真实实证：
        # ProgressJudge 只看「里程碑归一≥阈值」，把 590 步 thrash（里程碑略涨）判 pass，
        # 使按 outcome=fail 触发的 Rule1/2（高失败类型/复发错误）漏掉该失败样本。
        if run.status not in ("completed", "final_answer") and (
            stall.is_stalled() or plan.is_stalled()
        ):
            outcome = "fail"
        else:
            outcome = completion_verdict(run, verdict_override=verdicts.get(task_id))
        # 停滞时优先用「stall:主导动作」作错误签名——比粗粒度 status 更可归因
        if outcome == "fail":
            error_sig = (
                f"stall:{stall.reason or 'unknown'}:{stall.top_kind}"
                if stall.is_stalled()
                else _error_signature(run)
            )
        else:
            error_sig = ""
        observations.append(Observation(
            task_id=task_id,
            task_type=run.task_type or "general",
            status=run.status,
            outcome=outcome,
            error_signature=error_sig,
            stalled=stall.is_stalled(),
            stall_ratio=stall.repeated_ratio,
            stall_kind=stall.top_kind,
            stall_reason=stall.reason,
            semantic_no_progress_ratio=stall.semantic_no_progress_ratio,
            progress_recovery_count=len(getattr(run, "progress_recoveries", None) or []),
            n_steps=stall.n_steps,
            plan_stalled=plan.is_stalled(),
            plan_flat_gap=plan.max_flat_gap,
            plan_completed=plan.distinct_completed,
            growth_stalled=growth.is_stalled(),
            growth_flat_keys=",".join(growth.flat_keys),
        ))
    return ObservationBatch(observations)
