"""把 validation gate 接到真实重跑（deploy 闭环的打分环节，设计文档 §11 / §12）。

``run_gate`` 构造一个真实的 ``score_fn``：在一组考卷任务上分别跑 baseline（不带候选）
与 candidate（带候选补丁文本），用客观打分器（scoring.SCORERS）给分，交给
``validation_gate.validate`` 做配对符号检验。

诚实边界：这里会**真跑** ``2 × 考卷数`` 次任务（各一遍 baseline / candidate），
分数来自真实执行结果，不伪造。候选补丁经 ``extra_system_rules`` 临时注入 system prompt，
不落盘（shadow 打分），是否部署由调用方据结论决定。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from sn_agent.eval.judge import EvalSample, Judge
from sn_agent.evolver.validation_gate import (
    DEFAULT_ALPHA,
    DEFAULT_MIN_EFFECT,
    ValidationResult,
    run_paired_validation,
)
from sn_agent.runtime.agent import TaskResult, run_task


def judge_task_score(judge: Judge, task: str, result: TaskResult) -> float | None:
    """用 judge 给一次任务执行判分：pass→score（缺省1.0），fail→0.0，error→None（降级）。"""
    return asyncio.run(_judge_task_score_async(judge, task, result))


async def _judge_task_score_async(
    judge: Judge, task: str, result: TaskResult
) -> float | None:
    candidate = (result.final_content or "").strip()
    if not candidate:
        return 0.0  # 无最终产出：判失败
    verdict = await judge.evaluate(EvalSample(
        task_id=result.session_id, task=task, candidate=candidate, run_dir=result.run_dir,
    ))
    if verdict.verdict == "pass":
        return verdict.score if verdict.score is not None else 1.0
    if verdict.verdict == "fail":
        return 0.0
    return None  # judge error：交由调用方降级


def run_gate(
    candidate_content: str,
    exam_tasks: list[str],
    *,
    config: object,
    data_dir: str | Path,
    scorer: Callable[[TaskResult], float],
    judge: Judge | None = None,
    min_effect: float = DEFAULT_MIN_EFFECT,
    alpha: float = DEFAULT_ALPHA,
    max_steps: int | None = None,
    min_cases: int = 1,
    require_distinct_tasks: bool = False,
    allow_judge_fallback: bool = False,
    baseline_release_stage: str = "stable",
    candidate_release_stage: str | None = None,
) -> ValidationResult:
    """在考卷任务上跑 baseline vs candidate 配对检验，返回验证结论。

    打分链（方案A）：``judge`` 提供时优先用 judge 判分（度量"做对"），judge 单样本
    error 时降级 ``scorer``（"做完"代理）；未提供 judge 则全程用 ``scorer``。
    ``exam_tasks`` 空则抛错。gate run 落在 ``<data_dir>/evolver/gate_runs/`` 下。
    """
    if not exam_tasks:
        raise ValueError("考卷为空：需要至少一个考卷任务才能给 gate 打分")
    if len(exam_tasks) < min_cases:
        raise ValueError(f"gate 至少需要 {min_cases} 条考卷，实际 {len(exam_tasks)} 条")
    if require_distinct_tasks and len({" ".join(task.casefold().split()) for task in exam_tasks}) != len(exam_tasks):
        raise ValueError("正式 gate 的考卷任务必须互不重复")

    # 每次 gate 使用独立命名空间，避免固定 session id 追加到旧 history.jsonl。
    gate_id = f"gate-{uuid.uuid4().hex}"
    gate_data_dir = Path(data_dir) / "evolver" / "gate_runs" / gate_id
    defaults = getattr(getattr(config, "agents"), "defaults")
    # 基线必须与当前稳定运行时一致，包括已部署 rules 与 workspace skills。
    from sn_agent.evolver.deployer import RELEASE_STAGES, channel_version

    baseline_release_stage = (
        channel_version(data_dir, baseline_release_stage) or "unreleased"
        if baseline_release_stage in RELEASE_STAGES else baseline_release_stage
    )
    if candidate_release_stage in RELEASE_STAGES:
        candidate_release_stage = channel_version(data_dir, candidate_release_stage) or "unreleased"
    source_workspace = Path(defaults.workspace).expanduser()
    sandbox = tempfile.TemporaryDirectory(prefix="evolution-gate-")
    sandbox_root = Path(sandbox.name)
    snapshot = sandbox_root / "snapshot"
    if source_workspace.is_dir():
        shutil.copytree(source_workspace, snapshot, symlinks=False,
                        ignore=shutil.ignore_patterns(".git", ".venv", "node_modules", "__pycache__", "gate_runs"))
    else:
        snapshot.mkdir()
    gate_workspace = sandbox_root / "cases"
    used_judge = 0
    used_fallback = 0
    execution_error: str | None = None

    async def score_one(seed: int, with_candidate: bool) -> float | None:
        nonlocal used_judge, used_fallback, execution_error
        tag = "c" if with_candidate else "b"
        case_workspace = gate_workspace / f"case-{seed}-{tag}"
        shutil.copytree(snapshot, case_workspace)
        result = await run_task(
            exam_tasks[seed],
            config=config,
            session_id=f"case-{seed}-{tag}",
            data_dir=gate_data_dir,
            assets_data_dir=data_dir,
            max_steps=max_steps,
            release_stage=(
                candidate_release_stage
                if with_candidate and candidate_release_stage is not None
                else baseline_release_stage
            ),
            extra_system_rules=(
                candidate_content
                if with_candidate and candidate_release_stage is None
                else None
            ),
            workspace=case_workspace,
            evaluation_mode=True,
        )
        if result.error:
            execution_error = (
                f"case-{seed}-{tag}: {result.stop_reason}: {result.error}"
            )[:500]
            return None
        if judge is not None:
            score = await _judge_task_score_async(judge, exam_tasks[seed], result)
            if score is not None:
                used_judge += 1
                return score
            if not allow_judge_fallback:
                return None
            used_fallback += 1
        from sn_agent.evolver.scoring import task_outcome_score
        if scorer is task_outcome_score and getattr(result, "task_outcome", None) not in {"succeeded", "failed"}:
            return None
        return scorer(result)

    async def run_cases():
        baseline_scores: list[float] = []
        candidate_scores: list[float] = []
        for seed in range(len(exam_tasks)):
            # 交错执行顺序，降低服务时序漂移对某一侧的系统偏置。
            order = (False, True) if seed % 2 == 0 else (True, False)
            pair: dict[bool, float] = {}
            for with_candidate in order:
                score = await score_one(seed, with_candidate)
                if score is None:
                    return None, None, seed
                pair[with_candidate] = score
            baseline_scores.append(pair[False])
            candidate_scores.append(pair[True])
        return baseline_scores, candidate_scores, None

    try:
        baseline_scores, candidate_scores, failed_seed = asyncio.run(run_cases())
    finally:
        sandbox.cleanup()
    if failed_seed is not None:
        if execution_error is not None:
            return ValidationResult(
                accepted=False,
                method="abstain_gate_execution_error",
                n_seeds=failed_seed,
                mean_delta=0.0,
                wins=0,
                losses=0,
                ties=0,
                p_value=1.0,
                detail=f"gate case 执行失败，基础设施错误不参与能力比较 | {execution_error}",
            )
        return ValidationResult(
            accepted=False,
            method="abstain_judge_error",
            n_seeds=failed_seed,
            mean_delta=0.0,
            wins=0,
            losses=0,
            ties=0,
            p_value=1.0,
            detail="judge 无法判分且未允许代理打分，gate 弃权",
        )
    assert baseline_scores is not None and candidate_scores is not None

    outcome = run_paired_validation(
        baseline_scores,
        candidate_scores,
        min_effect=min_effect,
        alpha=alpha,
    )
    if judge is not None:
        outcome.detail += f" | score_source=judge:{used_judge},fallback:{used_fallback}"
    outcome.detail += f" | gate_id={gate_id}"
    from sn_agent.evolver.scoring import completion_score
    uses_proxy = scorer is completion_score and (judge is None or used_fallback > 0)
    if candidate_release_stage is None or uses_proxy or (judge and judge.scope != "completion"):
        outcome.evidence_level = "diagnostic"
    gate_data_dir.mkdir(parents=True, exist_ok=True)
    (gate_data_dir / "scores.json").write_text(json.dumps({
        "baseline_version": baseline_release_stage, "candidate_version": candidate_release_stage,
        "baseline": baseline_scores, "candidate": candidate_scores,
        "unit": "task", "evidence_level": outcome.evidence_level,
    }, ensure_ascii=False), encoding="utf-8")
    return outcome


# ---- 两级 gate（方案B）：L1 离线 replay 便宜过滤 → L2 真跑配对 ----


def run_replay_gate(
    candidate_content: str,
    library,
    segment_ids: list[str],
    decider_factory: Callable[[str | None], Callable],
    *,
    min_effect: float = DEFAULT_MIN_EFFECT,
    alpha: float = DEFAULT_ALPHA,
    baseline_cache: dict[str, float] | None = None,
) -> ValidationResult:
    """L1 离线 replay gate：在录制 segment 上对照 baseline / candidate 的决策匹配率。

    ``decider_factory(candidate_content | None)`` 产出单步决策函数（None=不带候选规则）；
    每个 segment 得一对 match_rate，交配对符号检验。不真跑任务，成本 = 单步决策调用。

    ``baseline_cache``：baseline 决策器**不含候选内容**，回放结果与候选无关，整轮所有
    候选可共用。传入一个跨候选存活的 dict 即开启复用，成本减半（实测 16 个候选原本要
    重算 16 遍 baseline）。副作用是配对基线固定为一次采样而非逐候选重抽——对配对检验
    反而更干净（消掉基线侧噪声）。

    **按段缓存而非整批**：调用方可能带预算护栏，在 baseline 跑到一半时中断。若整批才
    写缓存，被中断的候选等于白跑、下个候选从零开始，缓存永远不会生效（实测两个候选
    连续各烧满 900s 预算、缓存全空）。逐段写入让部分进度跨候选累积。
    """
    if not segment_ids:
        raise ValueError("replay gate 需要至少一个录制 segment")
    fingerprints = {}
    for sid in segment_ids:
        replay = library.get(sid)
        payload = [getattr(step, "decision_context", step) for step in replay.steps]
        namespace = getattr(decider_factory, "cache_namespace", str(id(decider_factory)))
        fingerprints[sid] = hashlib.sha256(json.dumps([namespace, payload], sort_keys=True, default=str).encode()).hexdigest()
    baseline_decide = None
    baseline_scores: list[float] = []
    for sid in segment_ids:
        cached = baseline_cache.get(sid) if baseline_cache is not None else None
        if isinstance(cached, dict) and cached.get("fingerprint") == fingerprints[sid]:
            baseline_scores.append(cached["score"])
            continue
        if baseline_decide is None:
            baseline_decide = decider_factory(None)
        score = library.replay(sid, baseline_decide).match_rate
        if baseline_cache is not None:
            baseline_cache[sid] = {"fingerprint": fingerprints[sid], "score": score}
        baseline_scores.append(score)
    candidate_decide = decider_factory(candidate_content)
    candidate_scores = [library.replay(sid, candidate_decide).match_rate for sid in segment_ids]
    from sn_agent.evolver.validation_gate import run_paired_validation

    # match_rate 是连续量，用符号秩而非符号检验：n=6 时符号检验必须全胜才达显著
    # （实测两次线上门控全是 accepted=False），符号秩允许输一场小的。
    by_run = {}
    for sid, baseline, candidate in zip(segment_ids, baseline_scores, candidate_scores):
        by_run.setdefault(sid.split("/", 1)[0], []).append((baseline, candidate))
    baseline_scores = [sum(b for b, _ in pairs) / len(pairs) for pairs in by_run.values()]
    candidate_scores = [sum(c for _, c in pairs) / len(pairs) for pairs in by_run.values()]
    result = run_paired_validation(
        baseline_scores, candidate_scores, min_effect, alpha, test="wilcoxon"
    )
    result.method = "paired_wilcoxon_replay"
    result.evidence_level = "diagnostic"
    return result


def run_two_level_gate(
    candidate_content: str,
    exam_tasks: list[str],
    *,
    config: object,
    data_dir: str | Path,
    scorer: Callable[[TaskResult], float],
    judge: Judge | None = None,
    replay_library=None,
    replay_segment_ids: list[str] | None = None,
    decider_factory: Callable[[str | None], Callable] | None = None,
    stateful: bool = False,
    min_effect: float = DEFAULT_MIN_EFFECT,
    alpha: float = DEFAULT_ALPHA,
    max_steps: int | None = None,
    baseline_cache: dict[str, float] | None = None,
) -> tuple[ValidationResult, ValidationResult | None]:
    """两级 gate（任务无关）：L1 replay 明显退化即拒；否则 L2 真跑配对证明。

    ``stateful=True``（有副作用/有状态任务，通用属性，非某任务专属）：真跑配对不可靠
    （重跑会改变世界）。L1 replay 仅做行为诊断；没有可恢复环境时始终弃权，
    不凭动作匹配率批准晋级。

    返回 ``(最终结论, L1 结论 | None)``。
    """
    l1: ValidationResult | None = None
    has_replay = (
        replay_library is not None and replay_segment_ids and decider_factory is not None
    )
    if has_replay:
        l1 = run_replay_gate(
            candidate_content, replay_library, replay_segment_ids, decider_factory,
            min_effect=min_effect, alpha=alpha, baseline_cache=baseline_cache,
        )
        # 反向检验：候选显著更差 → 直接拒（两级共用的坏补丁过滤）
        if l1.losses > l1.wins and l1.p_value_reversed() <= alpha:
            rejected = replace(
                l1, accepted=False, decision="reject", method="two_level_rejected_at_replay",
                reason_code="replay_regression",
                detail=f"L1 replay 显著退化，拒绝进入真跑 | {l1.detail}",
            )
            return rejected, l1

    if stateful:
        # 有状态任务需要环境恢复适配器；仅有 replay 不足以证明效果。
        if l1 is None:
            return ValidationResult(
                accepted=False, method="abstain_stateful_no_replay",
                n_seeds=0, mean_delta=0.0, wins=0, losses=0, ties=0, p_value=1.0,
                detail="有状态任务且无 replay 数据：真跑配对不可靠，弃权（不放行）",
            ), None
        decision = replace(
            l1, accepted=False, decision="abstain", method="abstain_stateful_diagnostic_only",
            evidence_level="diagnostic", reason_code="state_reset_required",
            detail=f"动作匹配率不能证明任务效果；需要隔离环境评测 | {l1.detail}",
        )
        return decision, l1

    l2 = run_gate(
        candidate_content, exam_tasks,
        config=config, data_dir=data_dir, scorer=scorer, judge=judge,
        min_effect=min_effect, alpha=alpha, max_steps=max_steps,
    )
    return l2, l1
