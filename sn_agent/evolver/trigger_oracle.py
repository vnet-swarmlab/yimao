"""Trigger Oracle：Rate₁ 分母降噪（Phase 3 · P3.7，《Decision Prompt 自动优化方法论》§7）。

某些规则只在特定条件下应被激活（如"连续失败时切换方向"在成功步骤不该计入分母）。
为规则定义 ``trigger_condition`` 谓词，oracle Rate₁ = 激活步数 / oracle 认为应激活的步数，
分母更精确。谓词字段（对齐文档）：
  {"obs_contains_any": [...], "recent_commands_not_contains": [...], "window": 3}
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class OracleCondition:
    """规则应被激活的场景谓词。"""

    obs_contains_any: list[str] = field(default_factory=list)
    recent_commands_not_contains: list[str] = field(default_factory=list)
    window: int = 3

    @classmethod
    def from_dict(cls, data: dict | None) -> "OracleCondition | None":
        if not data:
            return None
        return cls(
            obs_contains_any=list(data.get("obs_contains_any", [])),
            recent_commands_not_contains=list(data.get("recent_commands_not_contains", [])),
            window=int(data.get("window", 3)),
        )


def should_activate(
    condition: OracleCondition,
    obs: str,
    recent_commands: list[str],
) -> bool:
    """按谓词判断该步是否"应激活"（是否计入 Rate₁ 分母）。"""
    if condition.obs_contains_any:
        if not any(k in (obs or "") for k in condition.obs_contains_any):
            return False
    if condition.recent_commands_not_contains:
        window = recent_commands[-condition.window:] if condition.window > 0 else recent_commands
        for cmd in window:
            if any(bad in (cmd or "") for bad in condition.recent_commands_not_contains):
                return False
    return True
