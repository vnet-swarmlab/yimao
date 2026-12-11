"""Optional Adapter（Phase 5，设计文档 §941 / §945）。

仅在 harness **成熟后**，用**高质量成功轨迹**训练轻量 adapter，并**通过与 harness 相同的
gate**（validation_gate 多 seed 配对检验）才上线。

本模块提供数据管线与门控骨架（不含实际训练）：
1. ``is_harness_mature``：训练前置——样本足量且成功率达标才允许训 adapter。
2. ``select_high_quality``：筛出成功、无工具错误、长度合理的轨迹。
3. ``build_adapter_dataset``：按单步时序（§4.2）还原 SFT 样本
   （输入=上一步 env+working_memory；输出=本步决策 JSON）。
4. ``gate_adapter``：复用 validation_gate，adapter 须过同样的多 seed 配对检验。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from sn_agent.evolver.validation_gate import ValidationResult, run_paired_validation
from sn_agent.runtime.trace import AgentStep


@dataclass(frozen=True)
class MaturityPolicy:
    min_runs: int = 100
    min_success_rate: float = 0.70


def is_harness_mature(
    total_runs: int,
    success_rate: float,
    policy: MaturityPolicy = MaturityPolicy(),
) -> tuple[bool, list[str]]:
    """返回 (是否成熟, 未达标原因)。仅成熟时才应训练 adapter。"""
    reasons: list[str] = []
    if total_runs < policy.min_runs:
        reasons.append(f"样本不足：{total_runs} < {policy.min_runs}")
    if success_rate < policy.min_success_rate:
        reasons.append(f"成功率不足：{success_rate:.2f} < {policy.min_success_rate}")
    return (not reasons, reasons)


@dataclass
class Trajectory:
    """一条完整轨迹。"""

    task_id: str
    task_type: str
    outcome: str  # pass / fail
    steps: list[AgentStep] = field(default_factory=list)
    had_tool_errors: bool = False


@dataclass
class TrainingExample:
    """一条 SFT 样本。"""

    prompt: str
    completion: str
    task_type: str
    source_task_id: str


def select_high_quality(
    trajectories: list[Trajectory],
    min_steps: int = 1,
    max_steps: int | None = None,
) -> list[Trajectory]:
    """筛出高质量成功轨迹：成功、无工具错误、步数在合理区间。"""
    kept: list[Trajectory] = []
    for traj in trajectories:
        if traj.outcome != "pass" or traj.had_tool_errors:
            continue
        n = len(traj.steps)
        if n < min_steps or (max_steps is not None and n > max_steps):
            continue
        kept.append(traj)
    return kept


def build_adapter_dataset(trajectories: list[Trajectory]) -> list[TrainingExample]:
    """按单步时序还原 SFT 样本（输入=上一步 env+wm；输出=本步决策）。"""
    examples: list[TrainingExample] = []
    for traj in trajectories:
        prev_env, prev_wm = "", ""
        for step in sorted(traj.steps, key=lambda s: s.step):
            prompt = f"[working_memory]\n{prev_wm}\n[environment]\n{prev_env}"
            completion = json.dumps(
                {
                    "working_memory": step.working_memory,
                    "reasoning": step.reasoning,
                    "action": step.action,
                },
                ensure_ascii=False,
            )
            examples.append(TrainingExample(prompt, completion, traj.task_type, traj.task_id))
            prev_env, prev_wm = step.environment_response, step.working_memory
    return examples


def gate_adapter(
    baseline_scores: list[float],
    adapter_scores: list[float],
    min_effect: float = 0.0,
    alpha: float = 0.05,
) -> ValidationResult:
    """adapter 过与 harness 相同的多 seed 配对 gate。"""
    result = run_paired_validation(baseline_scores, adapter_scores, min_effect, alpha)
    result.method = "paired_sign_test_adapter"
    return result
