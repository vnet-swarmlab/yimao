"""分支 merge/prune 策略（Phase 4，设计文档 §937）。

依据 branch metrics 决定分支去留：
- 样本不足 → keep（无证据不动）。
- 绝对成功率过低，或明显低于父分支 → **prune**（连子树一并删）。
- 不比父分支更好（无正收益）→ **merge**（回收，子分支上挂父分支）。
- 否则 keep。
"""

from __future__ import annotations

from dataclasses import dataclass

from sn_agent.harnesses.tree import HarnessBranch, HarnessTree


@dataclass(frozen=True)
class BranchPolicy:
    min_samples: int = 20
    prune_threshold: float = 0.30    # 绝对成功率低于此 → prune
    regression_margin: float = 0.05  # 低于父分支这么多 → prune
    merge_margin: float = 0.02       # 未高出父分支这么多 → merge


def evaluate_branch(
    branch: HarnessBranch,
    parent: HarnessBranch,
    policy: BranchPolicy = BranchPolicy(),
) -> str:
    """返回 "keep" / "merge" / "prune"。"""
    if branch.metrics.total < policy.min_samples:
        return "keep"
    br = branch.metrics.success_rate
    pr = parent.metrics.success_rate
    if br < policy.prune_threshold or br < pr - policy.regression_margin:
        return "prune"
    if br <= pr + policy.merge_margin:
        return "merge"
    return "keep"


def apply_policy(
    tree: HarnessTree,
    policy: BranchPolicy = BranchPolicy(),
) -> dict[str, str]:
    """对所有非 root 分支求动作。仅计算，不修改树（由调用方决定是否执行）。"""
    actions: dict[str, str] = {}
    for branch in tree.branches():
        if branch.branch_id == tree.root_id:
            continue
        parent = tree.get(branch.parent_id)
        actions[branch.branch_id] = evaluate_branch(branch, parent, policy)
    return actions
