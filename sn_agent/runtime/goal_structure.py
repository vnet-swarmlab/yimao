"""goal_structure：面向决策的紧凑目标视图（Phase 1 · P1.G5，设计文档 §275 / §327）。

「双层目标表示」的短期层：从 goal_evolution_tree 投影出 Planner/决策可直接消费的紧凑
视图——顶层目标、焦点、active chain、开放子目标，并组合 completion_matcher 的完成条件
（→成功判据）与 feasibility_ledger 的可行性状态。

goal_structure 是权威 tree 的自然语言/结构化工作副本（B-2）：两者冲突以 tree 为准。
本模块只做**只读投影**，不改动 tree。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sn_agent.runtime.completion_matcher import CompletionCondition
from sn_agent.runtime.feasibility_ledger import FeasibilityLedger
from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree, GoalNode


def _describe_condition(cond: CompletionCondition) -> str:
    """把结构化完成条件概括为一行成功判据文本。"""
    parts: list[str] = []
    if cond.all_keywords:
        parts.append(f"须含全部 {cond.all_keywords}")
    if cond.any_keywords:
        parts.append(f"须含任一 {cond.any_keywords}")
    if cond.forbidden_keywords:
        parts.append(f"不得含 {cond.forbidden_keywords}")
    if cond.source:
        parts.append(f"来源={cond.source}")
    if cond.command_context:
        parts.append(f"命令含 {cond.command_context!r}")
    return "；".join(parts) if parts else "（无结构化判据）"


@dataclass
class GoalView:
    """单个目标在决策视图中的紧凑投影。"""

    goal_id: str
    description: str
    status: str
    relation: str | None = None
    evidence: list[str] = field(default_factory=list)
    feasibility: str | None = None
    success_criteria: str = ""
    verification_status: str = "unverified"


@dataclass
class GoalStructure:
    """面向决策的紧凑目标结构。"""

    top_goal: str
    focus_id: str | None
    focus_description: str | None
    active_chain: list[GoalView] = field(default_factory=list)
    open_subgoals: list[GoalView] = field(default_factory=list)

    def to_prompt_text(self, *, include_top: bool = True, include_focus: bool = True,
                       compact_chain: bool = False) -> str:
        """渲染为决策 prompt 可注入的紧凑文本。"""
        lines = [f"顶层目标：{self.top_goal}"] if include_top else []
        if self.focus_description and include_focus:
            lines.append(f"当前焦点 [{self.focus_id}]：{self.focus_description}")
        elif include_focus:
            lines.append("当前焦点：（无）")
        if self.active_chain:
            chain = " → ".join(f"[{v.goal_id}]" if compact_chain else v.description for v in self.active_chain)
            lines.append(f"active chain：{chain}")
        if self.open_subgoals:
            lines.append("开放子目标：")
            for v in self.open_subgoals:
                extra = []
                if v.feasibility and v.feasibility != "feasible":
                    extra.append(v.feasibility)
                if v.success_criteria and v.success_criteria != "（无结构化判据）":
                    extra.append(f"判据: {v.success_criteria}")
                if v.status == "completed":
                    extra.append(v.verification_status)
                suffix = f"（{'; '.join(extra)}）" if extra else ""
                lines.append(f"  - [{v.status}] {v.description}{suffix}")
        return "\n".join(lines)


def _view(
    node: GoalNode,
    conditions: dict[str, CompletionCondition] | None,
    ledger: FeasibilityLedger | None,
) -> GoalView:
    cond = (conditions or {}).get(node.goal_id)
    entry = ledger.get(node.goal_id) if ledger else None
    return GoalView(
        goal_id=node.goal_id,
        description=node.description,
        status=node.status,
        relation=node.relation,
        evidence=list(node.evidence),
        feasibility=entry.state if entry else None,
        success_criteria=_describe_condition(cond) if cond else "",
        verification_status=node.verification_status,
    )

def build_goal_structure(
    tree: GoalEvolutionTree,
    conditions: dict[str, CompletionCondition] | None = None,
    ledger: FeasibilityLedger | None = None,
) -> GoalStructure:
    """Build a read-only projection of the live plan tree."""
    assert isinstance(tree, GoalEvolutionTree)
    root = tree.get(tree.root_id)
    focus = tree.focus()
    return GoalStructure(
        top_goal=root.description,
        focus_id=focus.goal_id if focus else None,
        focus_description=focus.description if focus else None,
        active_chain=[_view(n, conditions, ledger) for n in tree.active_chain()],
        open_subgoals=[
            _view(n, conditions, ledger)
            for n in tree.open_goals()
            if n.goal_id != tree.root_id
        ],
    )
