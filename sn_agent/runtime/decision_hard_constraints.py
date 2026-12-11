"""决策硬约束（Phase 3 · P3.5，设计文档 §371）。

当 Prompt 无法打破 LLM 行为惯性固化时，在 Decision 后处理层施加**字段互斥**等强制约束，
不依赖 LLM 遵守。示例（§371）：``navigate_to`` 非空时清除方向命令字段。
"""

from __future__ import annotations

from dataclasses import dataclass

_EMPTY = (None, "", [], {})


@dataclass(frozen=True)
class MutualExclusion:
    """字段互斥规则：primary 非空时，清除 clears 中的字段。"""

    primary: str
    clears: tuple[str, ...]


# 默认规则：导航目标存在时，清除低层方向命令（§371）
DEFAULT_RULES: tuple[MutualExclusion, ...] = (
    MutualExclusion("navigate_to", ("direction",)),
)


def apply_hard_constraints(
    fields: dict,
    rules: tuple[MutualExclusion, ...] = DEFAULT_RULES,
) -> dict:
    """返回施加互斥约束后的字段副本（不改原 dict）。"""
    result = dict(fields)
    for rule in rules:
        if result.get(rule.primary) not in _EMPTY:
            for field_name in rule.clears:
                result.pop(field_name, None)
    return result
