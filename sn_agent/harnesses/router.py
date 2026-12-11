"""分支 Router（Phase 4，设计文档 §937）。

把任务路由到最匹配的子领域分支：优先 task_type == 分支 domain，其次 match_keywords 命中；
同分下取更深（更专）的分支；无命中回退 root。
"""

from __future__ import annotations

from sn_agent.harnesses.tree import HarnessBranch, HarnessTree


class Router:
    """基于 domain / keyword 的分支路由器。"""

    def __init__(self, tree: HarnessTree) -> None:
        self.tree = tree

    def route(self, task_text: str, task_type: str | None = None) -> HarnessBranch:
        text = (task_text or "").lower()
        scored: list[tuple[int, int, str, HarnessBranch]] = []
        for branch in self.tree.branches():
            if branch.branch_id == self.tree.root_id:
                continue
            score = 0
            if task_type is not None and branch.domain == task_type:
                score += 2
            if any(kw.lower() in text for kw in branch.match_keywords):
                score += 1
            if score > 0:
                # 排序键：分数、深度（更专）、branch_id（稳定）
                scored.append((score, self.tree.depth(branch.branch_id), branch.branch_id, branch))
        if not scored:
            return self.tree.get(self.tree.root_id)
        scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        return scored[0][3]
