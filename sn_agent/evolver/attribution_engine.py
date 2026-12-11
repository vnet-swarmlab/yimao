"""归因引擎（Phase 1 进化层 · P1.E3，设计文档 §11）。

``attribute(weaknesses) -> attributions``：把弱点归因到具体 harness 资产
（prompt 规则 / 工具 / 技能 / 目标策略）。

v0 启发式（简洁优先）：基于弱点签名的关键词规则映射到资产类型；无命中默认归到
prompt 规则（最通用、上线成本最低的可调资产）。可外部覆盖规则表。
"""

from __future__ import annotations

from dataclasses import dataclass

from sn_agent.evolver.weakness_miner import Weakness

ASSET_TYPES = ("prompt_rule", "tool", "skill", "goal_policy")

# 签名关键词 → 资产类型（按顺序匹配，先命中先归因）
_DEFAULT_RULES: tuple[tuple[str, str], ...] = (
    # 正向经验（进化②）：高效成功的做法应固化为**可复用套路**（skill）。
    # 必须排在最前——签名里含 task_type（如 interactive_env），否则会被下面
    # 的 task_type 关键词先命中而误归到 goal_policy。
    ("strength:", "skill"),
    # 工具成功但环境持续否定同一假设：应调整探索/目标策略，而不是继续造命令。
    ("semantic_no_progress", "goal_policy"),
    # 白忙/重复动作：反复重建同一件事 → 沉淀一条可复用流程/规则（skill）
    ("stall", "skill"),
    ("tool_error", "tool"),
    ("exec", "tool"),
    ("timeout", "tool"),
    ("max_iterations", "goal_policy"),
    ("empty", "prompt_rule"),
    ("interactive_env", "goal_policy"),
    ("coding", "skill"),
)


@dataclass
class Attribution:
    """把一个弱点归因到某类 harness 资产。"""

    weakness_id: str
    asset_type: str
    asset_hint: str
    confidence: float
    rationale: str
    task_type: str = ""
    weakness_category: str = ""
    weakness_signature: str = ""


def _match_asset(signature: str, task_type: str, rules) -> tuple[str, float, str]:
    hay = f"{signature} {task_type}".lower()
    for keyword, asset_type in rules:
        if keyword in hay:
            return asset_type, 0.7, f"签名/类型命中 {keyword!r} → {asset_type}"
    return "prompt_rule", 0.4, "无明确线索，默认归因到 prompt 规则"


def attribute(
    weaknesses: list[Weakness],
    rules: tuple[tuple[str, str], ...] = _DEFAULT_RULES,
) -> list[Attribution]:
    """对每个弱点产出一条归因。"""
    attributions: list[Attribution] = []
    for wk in weaknesses:
        asset_type, confidence, rationale = _match_asset(wk.signature, wk.task_type, rules)
        attributions.append(Attribution(
            weakness_id=wk.weakness_id,
            asset_type=asset_type,
            asset_hint=wk.task_type or wk.signature,
            confidence=confidence,
            rationale=rationale,
            task_type=wk.task_type,
            weakness_category=wk.category,
            weakness_signature=wk.signature,
        ))
    return attributions
