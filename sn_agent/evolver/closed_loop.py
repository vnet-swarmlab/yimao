"""一键自进化闭环编排。

把现有分散命令串成可复用的闭环入口：

``run_task -> evaluate -> evolve -> gate -> optional deploy``。

本模块只编排已有可信环节，不绕过 validation gate；默认不落地补丁，调用方必须显式
``apply=True`` 才会部署已通过 gate 的候选。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sn_agent.eval.judge import Judge
from sn_agent.eval.judge_runs import judge_runs
from sn_agent.eval.records import (
    EvaluationRecord,
    append_evaluation_record,
    build_evaluation_record,
    read_evaluation_records,
)
from sn_agent.eval.taxonomy import classify as classify_task_type
from sn_agent.evolver import deployer
from sn_agent.evolver.attribution_engine import Attribution
from sn_agent.evolver.gate_runner import run_gate
from sn_agent.evolver.patch_generator import PatchCandidate
from sn_agent.evolver.pipeline import run_evolution
from sn_agent.evolver.scoring import completion_score
from sn_agent.evolver.validation_gate import ValidationResult
from sn_agent.runtime.agent import TaskResult, run_task


@dataclass
class CandidateLoopResult:
    """候选补丁在本次闭环中的 gate / deploy 结果。"""

    candidate: PatchCandidate
    applicable: bool
    gate: ValidationResult | None = None
    deployed_version: str | None = None
    skipped_reason: str = ""
    error: str | None = None  # 该候选 gate/deploy 阶段的异常（不中断批次，方案D）

    @property
    def accepted(self) -> bool:
        return bool(self.gate and self.gate.accepted)

    @property
    def deployed(self) -> bool:
        return self.deployed_version is not None


@dataclass
class EvolutionLoopResult:
    """一次闭环运行的摘要。"""

    task_result: TaskResult
    evaluation: EvaluationRecord
    evolution_summary: dict
    exam_tasks: list[str]
    candidates: list[CandidateLoopResult]

    @property
    def accepted_count(self) -> int:
        return sum(1 for c in self.candidates if c.accepted)

    @property
    def deployed_count(self) -> int:
        return sum(1 for c in self.candidates if c.deployed)


def load_exam_tasks(path: str | Path) -> list[str]:
    """从 JSONL / 文本文件读取考卷任务。JSON 行优先取 ``task`` 字段。"""
    tasks: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            tasks.append(obj["task"] if isinstance(obj, dict) else str(obj))
        except (json.JSONDecodeError, KeyError):
            tasks.append(line)
    return tasks


def build_exam_tasks(
    task: str,
    *,
    exam_tasks: list[str] | None = None,
    seeds: int = 5,
    data_dir: str | Path | None = None,
) -> list[str]:
    """构造 gate 考卷。优先级（方案B）：

    1. 显式 ``exam_tasks``；
    2. ``<data_dir>/evolver/exam_train.jsonl``（历史 runs 抽样构建，排除 stateful）；
    3. fallback：当前任务重复采样（弱配对——确定性任务全 tie 时 gate 不会通过）。
    """
    limit = max(seeds, 1)
    if exam_tasks:
        return exam_tasks[:limit]
    if data_dir is not None:
        from sn_agent.evolver.exam_set import exam_train_path, gateable_tasks, load_exam_items

        items = gateable_tasks(load_exam_items(exam_train_path(data_dir)))
        if items:
            return items[:limit]
    return [task for _ in range(limit)]


def _resolve_data_dir(config: object, data_dir: str | Path | None) -> Path:
    defaults = getattr(getattr(config, "agents"), "defaults")
    return Path(data_dir or defaults.data_dir).expanduser()


def run_evolution_loop(
    task: str,
    *,
    config: object,
    session_id: str | None = None,
    data_dir: str | Path | None = None,
    max_steps: int | None = None,
    verdict: str | None = None,
    min_samples: int = 1,
    content_fn: Callable[[Attribution, str], str] | None = None,
    exam_tasks: list[str] | None = None,
    seeds: int = 5,
    scorer: Callable[[TaskResult], float] = completion_score,
    judge: Judge | None = None,
    min_effect: float = 0.0,
    apply: bool = False,
    workspace: str | Path | None = None,
) -> EvolutionLoopResult:
    """跑一遍任务级自进化闭环。

    判分优先级（方案A）：人工 ``verdict`` > ``judge`` 自动判分（写回 session.json）>
    run status 兜底。``judge`` 同时接入 gate 打分链（"做对"优先于"做完"代理）。
    ``apply=False`` 时即使 gate 接受也只返回结果，不修改运行时资产。
    """
    resolved_data_dir = _resolve_data_dir(config, data_dir)
    defaults = getattr(getattr(config, "agents"), "defaults")
    resolved_workspace = Path(workspace or defaults.workspace).expanduser()
    if apply and judge is None and scorer is completion_score:
        raise ValueError("正式部署不能使用 completion 代理分；请启用 judge 或客观任务验证器")
    if apply and min_effect <= 0:
        raise ValueError("正式部署要求 min_effect > 0")

    task_result = asyncio.run(run_task(
        task,
        config=config,
        session_id=session_id,
        data_dir=resolved_data_dir,
        max_steps=max_steps,
        workspace=resolved_workspace,
    ))

    run_id = task_result.session_id
    verdicts = {run_id: verdict} if verdict in ("pass", "fail") else None
    if verdicts is None and judge is not None:
        # 自动判分并写回 session.json（judge_runs 幂等）
        verdicts = asyncio.run(judge_runs([run_id], resolved_data_dir, judge)) or None
    scored_verdict = (verdicts or {}).get(run_id)
    judge_records = read_evaluation_records(task_result.run_dir)
    evaluation = next(
        (
            record
            for record in reversed(judge_records)
            if judge is not None
            and verdict is None
            and record.evaluator_version == judge.version
            and record.scope == "completion"
        ),
        None,
    )
    if evaluation is None:
        evaluation = build_evaluation_record(
            run_id=run_id,
            task=task,
            task_type=classify_task_type(task),
            stop_reason=task_result.stop_reason,
            error=task_result.error,
            verdict=scored_verdict if scored_verdict in ("pass", "fail") else None,
            evaluator="human_or_external",
            evaluator_version="manual-v1",
        )
        append_evaluation_record(task_result.run_dir, evaluation)

    if evaluation.is_scored:
        evolution_summary = run_evolution(
            [run_id],
            resolved_data_dir,
            content_fn=content_fn,
            verdicts={run_id: evaluation.verdict},
            min_samples=min_samples,
        )
    else:
        evolution_summary = {
            "candidates_path": "",
            "observations": 0,
            "weaknesses": [],
            "attributions": [],
            "candidates": [],
            "proposed_release": None,
        }

    exam = build_exam_tasks(task, exam_tasks=exam_tasks, seeds=seeds, data_dir=resolved_data_dir)
    results: list[CandidateLoopResult] = []
    for raw in evolution_summary.get("candidates", []):
        candidate = PatchCandidate(**raw)
        if candidate.content_source == "placeholder":
            results.append(CandidateLoopResult(
                candidate=candidate,
                applicable=False,
                skipped_reason="placeholder candidate requires generated or reviewed content",
            ))
            continue
        if not deployer.is_applicable(candidate):
            results.append(CandidateLoopResult(
                candidate=candidate,
                applicable=False,
                skipped_reason=f"asset={candidate.target_asset_type} has no deploy channel",
            ))
            continue

        # 单候选容错（方案D）：一个候选的 gate/deploy 异常不中断整个批次
        try:
            gate = run_gate(
                candidate.content,
                exam,
                config=config,
                data_dir=resolved_data_dir,
                scorer=scorer,
                judge=judge,
                min_effect=min_effect,
                max_steps=max_steps,
                min_cases=5 if apply else 1,
                require_distinct_tasks=apply,
            )
            deployed_version = None
            if apply and gate.accepted:
                release = deployer.apply_candidate(
                    resolved_data_dir,
                    candidate,
                    gate,
                    workspace=resolved_workspace,
                )
                deployed_version = release.version
            results.append(CandidateLoopResult(
                candidate=candidate,
                applicable=True,
                gate=gate,
                deployed_version=deployed_version,
            ))
        except Exception as exc:
            results.append(CandidateLoopResult(
                candidate=candidate,
                applicable=True,
                error=f"{type(exc).__name__}: {exc}",
            ))

    return EvolutionLoopResult(
        task_result=task_result,
        evaluation=evaluation,
        evolution_summary=evolution_summary,
        exam_tasks=exam,
        candidates=results,
    )
