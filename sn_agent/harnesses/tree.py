"""Harness Tree（Phase 4，设计文档 §11 / §937）。

子领域分支 + router：root harness 可派生子领域分支，router 把任务路由到最匹配的分支。
每个分支持有**独立的 FragmentStore**（Coord 规则随分支隔离——同一 Coord 在不同分支的
规则互不影响）。branch metrics 支撑 merge/prune 策略。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sn_agent.runtime.fragment_store import FragmentStore


@dataclass
class BranchMetrics:
    """分支运行指标。"""

    success: int = 0
    total: int = 0

    @property
    def success_rate(self) -> float:
        return self.success / self.total if self.total else 0.0

    def record(self, ok: bool) -> None:
        self.total += 1
        if ok:
            self.success += 1


@dataclass
class HarnessBranch:
    """一个（子领域）分支。"""

    branch_id: str
    parent_id: str | None
    domain: str  # 子领域标签（常为 task_type）
    version: str = "0.1.0"
    match_keywords: list[str] = field(default_factory=list)
    metrics: BranchMetrics = field(default_factory=BranchMetrics)
    fragment_store: FragmentStore = field(default_factory=FragmentStore)


class HarnessTreeError(Exception):
    """Harness Tree 非法操作。"""


class HarnessTree:
    """harness 分支树：单 root，Coord 规则按分支隔离。"""

    def __init__(self, root_domain: str = "root") -> None:
        self.root_id = "root"
        self._branches: dict[str, HarnessBranch] = {
            self.root_id: HarnessBranch(self.root_id, None, root_domain),
        }

    def add_branch(
        self,
        branch_id: str,
        domain: str,
        parent_id: str = "root",
        match_keywords: list[str] | None = None,
    ) -> HarnessBranch:
        if branch_id in self._branches:
            raise HarnessTreeError(f"分支已存在：{branch_id}")
        if parent_id not in self._branches:
            raise HarnessTreeError(f"父分支不存在：{parent_id}")
        branch = HarnessBranch(
            branch_id, parent_id, domain, match_keywords=list(match_keywords or []),
        )
        self._branches[branch_id] = branch
        return branch

    def get(self, branch_id: str) -> HarnessBranch:
        if branch_id not in self._branches:
            raise HarnessTreeError(f"分支不存在：{branch_id}")
        return self._branches[branch_id]

    def children(self, branch_id: str) -> list[HarnessBranch]:
        return [b for b in self._branches.values() if b.parent_id == branch_id]

    def branches(self) -> list[HarnessBranch]:
        return list(self._branches.values())

    def depth(self, branch_id: str) -> int:
        """分支到 root 的距离（root=0）。"""
        depth = 0
        cur = self._branches[branch_id].parent_id
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            depth += 1
            cur = self._branches[cur].parent_id
        return depth

    def remove_branch(self, branch_id: str, reparent_children: bool = False) -> None:
        """删除分支。reparent_children=True 时把子分支挂到父分支（merge 语义），
        否则连同子树一并删除（prune 语义）。root 不可删。"""
        if branch_id == self.root_id:
            raise HarnessTreeError("root 分支不可删除")
        branch = self.get(branch_id)
        kids = self.children(branch_id)
        if reparent_children:
            for kid in kids:
                kid.parent_id = branch.parent_id
        else:
            for kid in list(kids):
                self.remove_branch(kid.branch_id, reparent_children=False)
        del self._branches[branch_id]
