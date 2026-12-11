"""证据化完成判定 / milestone validator（Phase 1 · P1.G2，设计文档 §4.1 / §287）。

底线2：**完成必须由证据声明**——目标是否完成不是模型的主观判断，而是结构化完成条件
对环境证据的匹配。系统优先使用结构化条件：关键词、反馈来源、命令上下文（时间窗口留待
后续）。**没有可追溯的完成证据，就没有完成**：无任何结构化条件时一律判为未完成。

用法：completion 条件由目标系统（G4/G5）绑定到焦点目标；本模块只做匹配并产出可追溯
evidence，供 ``GoalEvolutionTree.complete(goal_id, evidence)`` 落地。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CompletionCondition:
    """一个目标的结构化完成条件（各项为空表示不约束该维度）。"""

    all_keywords: list[str] = field(default_factory=list)   # 必须全部出现
    any_keywords: list[str] = field(default_factory=list)   # 至少出现其一
    forbidden_keywords: list[str] = field(default_factory=list)  # 出现即判失败（负向守卫）
    source: str | None = None            # 要求的反馈来源
    command_context: str | None = None   # 要求触发该结果的命令包含此子串

    def is_empty(self) -> bool:
        """是否没有任何正向结构化条件（负向 forbidden 不算证据来源）。"""
        return not (
            self.all_keywords or self.any_keywords or self.source or self.command_context
        )


@dataclass
class Observation:
    """待判定的一次环境结果（证据来源）。"""

    text: str = ""
    source: str | None = None
    command: str | None = None
    timestamp: str | None = None


@dataclass
class Evidence:
    """判定结果：是否完成 + 可追溯理由。"""

    matched: bool
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return "；".join(self.reasons)


def check(condition: CompletionCondition, observation: Observation) -> Evidence:
    """结构化匹配。全部指定条件满足才判完成；无正向条件一律未完成（底线2）。"""
    text = observation.text or ""

    # 负向守卫优先：命中禁止关键词直接失败
    present = [k for k in condition.forbidden_keywords if k and k in text]
    if present:
        return Evidence(False, [f"命中禁止关键词: {present}"])

    if condition.is_empty():
        return Evidence(False, ["无结构化完成条件：无证据不算完成（底线2）"])

    reasons: list[str] = []

    if condition.all_keywords:
        missing = [k for k in condition.all_keywords if k not in text]
        if missing:
            return Evidence(False, [f"缺少必需关键词: {missing}"])
        reasons.append(f"全部关键词命中: {condition.all_keywords}")

    if condition.any_keywords:
        hit = [k for k in condition.any_keywords if k in text]
        if not hit:
            return Evidence(False, [f"未命中任一关键词: {condition.any_keywords}"])
        reasons.append(f"关键词命中: {hit}")

    if condition.source is not None:
        if observation.source != condition.source:
            return Evidence(
                False,
                [f"反馈来源不匹配: 期望 {condition.source!r} 实际 {observation.source!r}"],
            )
        reasons.append(f"反馈来源匹配: {condition.source}")

    if condition.command_context is not None:
        cmd = observation.command or ""
        if condition.command_context not in cmd:
            return Evidence(
                False,
                [f"命令上下文不匹配: 期望含 {condition.command_context!r} 实际 {cmd!r}"],
            )
        reasons.append(f"命令上下文匹配: {condition.command_context}")

    return Evidence(True, reasons)


def is_supported(condition: Any) -> bool:
    """Whether a compact runtime condition can be checked deterministically."""
    if not isinstance(condition, dict):
        return False
    kind = str(condition.get("kind") or "").strip().lower()
    if kind in {"text_confirms", "observed"}:
        return bool(condition.get("need_all"))
    if kind == "threshold":
        return bool(str(condition.get("field") or "").strip()) and condition.get("value") is not None
    if kind == "has_item":
        return bool(condition.get("item") or condition.get("need_all"))
    if kind == "location_is":
        return bool(str(condition.get("location") or "").strip())
    return False


def evaluate_completion(
    condition: Any, recent_steps: list[Any], *, state: dict[str, Any] | None = None,
) -> bool | None:
    """Evaluate a runtime completion condition without model judgment."""
    if not is_supported(condition):
        return None
    assert isinstance(condition, dict)
    kind = str(condition["kind"]).lower()
    state = state or {}
    if kind in {"text_confirms", "observed"}:
        terms = [str(term) for term in condition.get("need_all", []) if str(term)]
        steps = recent_steps[-max(1, int(condition.get("window", 1))):]
        for step in steps:
            result = str(step.get("result", "") if isinstance(step, dict) else getattr(step, "result", ""))
            command = str(step.get("command", "") if isinstance(step, dict) else getattr(step, "command", ""))
            allowed = [str(item) for item in condition.get("valid_after_commands", [])]
            if allowed and command.split(" ", 1)[0] not in allowed:
                continue
            if all(term in result for term in terms):
                return True
        return False
    if kind == "threshold":
        numbers = state.get("numbers") if isinstance(state.get("numbers"), dict) else {}
        raw = numbers.get(str(condition["field"]).lower())
        try:
            current, target = float(raw), float(condition["value"])
        except (TypeError, ValueError):
            return None
        return {">=": current >= target, ">": current > target, "<=": current <= target, "<": current < target, "==": current == target}.get(str(condition.get("op", ">=")), current >= target)
    if kind == "has_item":
        inventory = str(state.get("inventory") or "")
        terms = condition.get("item") or condition.get("need_all") or []
        terms = [terms] if isinstance(terms, str) else terms
        return all(str(term) in inventory for term in terms)
    location = str(state.get("location") or "")
    return str(condition["location"]) in location if location else None
