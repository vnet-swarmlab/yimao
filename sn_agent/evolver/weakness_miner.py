"""弱点挖掘器（Phase 1 进化层 · P1.E2，设计文档 §11）。

``mine(batch) -> weaknesses``：从观察批次定位**系统性**薄弱环节。

v0 启发式（简洁优先）：
- 按 task_type 聚合，失败率 ≥ 阈值且样本数 ≥ 下限 → 一个「高失败任务类型」弱点。
- 按 error_signature 聚合，重复出现 ≥ 下限 → 一个「重复错误」弱点。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sn_agent.evolver.observation_builder import ObservationBatch

DEFAULT_MIN_SAMPLES = 3
DEFAULT_FAILURE_THRESHOLD = 0.5


@dataclass
class Weakness:
    """一个系统性弱点。"""

    weakness_id: str
    category: str        # high_failure_task_type / recurring_error
    task_type: str
    signature: str
    failure_rate: float
    sample_count: int
    evidence: list[str] = field(default_factory=list)  # 相关 task_id / 线索


def mine(
    batch: ObservationBatch,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    failure_threshold: float = DEFAULT_FAILURE_THRESHOLD,
) -> list[Weakness]:
    """挖掘弱点。结果按 (category, task_type) 稳定排序。"""
    weaknesses: list[Weakness] = []

    # 1) 高失败任务类型
    for task_type, items in sorted(batch.by_task_type().items()):
        scored_items = [item for item in items if item.outcome in ("pass", "fail")]
        if len(scored_items) < min_samples:
            continue
        rate = batch.failure_rate(task_type)
        if rate >= failure_threshold:
            failed = [o.task_id for o in items if o.outcome == "fail"]
            weaknesses.append(Weakness(
                weakness_id=f"wk-tasktype-{task_type}",
                category="high_failure_task_type",
                task_type=task_type,
                signature=f"task_type={task_type}",
                failure_rate=rate,
                sample_count=len(scored_items),
                evidence=failed,
            ))

    # 2) 重复错误签名
    sig_groups: dict[str, list[str]] = {}
    for obs in batch.observations:
        if obs.outcome == "fail" and obs.error_signature:
            sig_groups.setdefault(obs.error_signature, []).append(obs.task_id)
    for sig, task_ids in sorted(sig_groups.items()):
        if len(task_ids) >= min_samples:
            weaknesses.append(Weakness(
                weakness_id=f"wk-error-{sig}",
                category="recurring_error",
                task_type="",
                signature=sig,
                failure_rate=1.0,
                sample_count=len(task_ids),
                evidence=task_ids,
            ))

    # 3) 单 run 白忙/停滞（方案②）：run 内反复重建同一件事即成弱点，
    #    不需要跨 run 攒够样本——一次刷屏就够可归因、可沉淀。
    #    按 (task_type, stall_kind) 归并；已被规则 2 覆盖的签名不重复产出。
    covered = {w.signature for w in weaknesses}
    stall_groups: dict[tuple[str, str, str], list[str]] = {}
    for obs in batch.observations:
        signature = f"stall:{obs.stall_reason or 'unknown'}:{obs.stall_kind}"
        if obs.stalled and signature not in covered:
            stall_groups.setdefault(
                (obs.task_type, obs.stall_reason or "unknown", obs.stall_kind), []
            ).append(obs.task_id)
    for (task_type, reason, kind), task_ids in sorted(stall_groups.items()):
        weaknesses.append(Weakness(
            weakness_id=f"wk-stall-{task_type}-{reason}-{kind}"[:80],
            category="intra_run_stall",
            task_type=task_type,
            signature=f"stall:{reason}:{kind}",
            failure_rate=1.0,
            sample_count=len(task_ids),
            evidence=task_ids,
        ))

    # 4) 声明子目标停滞（PlanProgressMonitor 的离线版）：agent 长期不推进自己 task_plan
    #    声明的子目标。与规则3的**动作级**停滞互补——即使动作不重复也能抓；两者签名不同，
    #    同一 run 若两者皆中，会各出一条弱点（一条讲复用产物，一条讲先拆最小可验证子目标）。
    #    与规则3一致，只看 plan_stalled、不看 verdict——白忙是客观事实，judge 误判为
    #    pass 也不该漏（真实实证：judge 曾把 590 步 thrash 判 pass）。
    plan_groups: dict[str, list[str]] = {}
    for obs in batch.observations:
        signature = f"stall:plan_no_progress:{obs.task_type}"
        if obs.plan_stalled and signature not in covered:
            plan_groups.setdefault(obs.task_type, []).append(obs.task_id)
    for task_type, task_ids in sorted(plan_groups.items()):
        weaknesses.append(Weakness(
            weakness_id=f"wk-plan-stall-{task_type}"[:80],
            category="intra_run_stall",
            task_type=task_type,
            signature=f"stall:plan_no_progress:{task_type}",
            failure_rate=1.0,
            sample_count=len(task_ids),
            evidence=task_ids,
        ))

    # 5) 数值成长停滞：环境反馈里跟踪到的数值指标（经验/等级/钱等）无一在涨。
    #    与规则3（动作重复）/规则4（子目标不推进）正交——动作各异、计划也在改写，
    #    但客观数值就是不涨（真实实证：158 步实战经验近乎平坦）。单 run 即产出。
    growth_groups: dict[str, list] = {}
    for obs in batch.observations:
        signature = f"stall:metric_no_growth:{obs.task_type}"
        if obs.growth_stalled and signature not in covered:
            growth_groups.setdefault(obs.task_type, []).append(obs)
    for task_type, items in sorted(growth_groups.items()):
        flat_keys = sorted({
            key for o in items for key in o.growth_flat_keys.split(",") if key
        })
        weaknesses.append(Weakness(
            weakness_id=f"wk-growth-stall-{task_type}"[:80],
            category="intra_run_stall",
            task_type=task_type,
            signature=f"stall:metric_no_growth:{task_type}",
            failure_rate=1.0,
            sample_count=len(items),
            evidence=[o.task_id for o in items] + flat_keys,
        ))

    return weaknesses


# ---- 正向经验挖掘（从成功轨迹学习）----
# 背景：进化此前只从失败学习（high_failure_task_type / recurring_error /
# intra_run_stall 三类触发全是负向），pass 的 run 对进化零贡献。人类专家的成长
# 恰恰主要来自「这次做对了，固化下来」。这里补上正向通道：把**高效达成**的
# 轨迹提炼成可复用套路（skill 候选），与弱点走同一条归因/生成/部署管线。
_EFFICIENCY_MIN_SUBGOALS = 2      # 至少完成这么多子目标才算「有实质产出」
_EFFICIENCY_TOP_RATIO = 0.5       # 效率排名前这个比例的成功样本才提炼
_STRENGTH_MIN_SAMPLES = 2         # 同 task_type 至少这么多高效样本才成模式


def mine_successes(
    batch: ObservationBatch,
    min_samples: int = _STRENGTH_MIN_SAMPLES,
) -> list[Weakness]:
    """从**高效成功**的轨迹提炼可复用套路，产出正向候选（复用 Weakness 载体）。

    判定「高效」用单位步数的子目标产出（plan_completed / n_steps），而不是单看
    pass——一个 800 步才完成 2 个子目标的 run 即便 pass 也不值得固化。
    只取每个 task_type 内效率排名靠前的一半，避免把平庸做法当经验推广。

    复用 ``Weakness`` 数据类是有意为之：正向候选走同一条 attribute→generate→
    gate→deploy 管线，无需为它复制一套编排。``failure_rate=0.0`` 且 category
    以 ``strength:`` 开头，下游可据此区分正负向。
    """
    by_type: dict[str, list] = {}
    for obs in batch.observations:
        if obs.outcome != "pass" or obs.stalled:
            continue
        if obs.plan_completed < _EFFICIENCY_MIN_SUBGOALS or obs.n_steps <= 0:
            continue
        by_type.setdefault(obs.task_type or "general", []).append(obs)

    out: list[Weakness] = []
    for task_type, items in sorted(by_type.items()):
        if len(items) < min_samples:
            continue
        # 单位步数子目标产出降序，取前一半（至少 min_samples 个）
        ranked = sorted(items, key=lambda o: o.plan_completed / o.n_steps, reverse=True)
        keep = max(min_samples, int(len(ranked) * _EFFICIENCY_TOP_RATIO))
        top = ranked[:keep]
        efficiency = sum(o.plan_completed / o.n_steps for o in top) / len(top)
        out.append(Weakness(
            weakness_id=f"wk-strength-{task_type}"[:80],
            category="strength_efficient_completion",
            task_type=task_type,
            signature=f"strength:efficient_completion:{task_type}",
            failure_rate=0.0,
            sample_count=len(top),
            # evidence 前半是 run_id（证据包据此读轨迹），末尾附一条效率摘要，
            # 让生成器知道「这批样本好在哪」而不只是「这批是好的」
            evidence=[o.task_id for o in top] + [
                f"平均效率 {efficiency:.4f} 子目标/步"
            ],
        ))
    return out
