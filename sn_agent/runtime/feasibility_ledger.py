"""Feasibility Ledger（Phase 1 · P1.G3，设计文档 §282）。

把失败从「一次性负反馈」转化为「未来调度依据」：记录被阻塞目标的可行性状态与
**触发条件**，持久化；condition watcher 在世界状态（金钱/等级/技能/位置等）变化时，
重新激活那些触发条件已满足的目标。

可行性状态：
- feasible：当前可行
- blocked_temporary：暂时阻塞（可因条件变化恢复）
- retry_conditioned：有明确重试条件
- needs_prerequisite：需要补齐前置
- unrecoverable：路径不可恢复（不再调度）
- obsolete：目标不再适用（不再调度）
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FEASIBILITY_STATES = (
    "feasible",
    "blocked_temporary",
    "retry_conditioned",
    "needs_prerequisite",
    "unrecoverable",
    "obsolete",
)
# 可被 condition watcher 重新激活的阻塞态
REACTIVATABLE_STATES = ("blocked_temporary", "retry_conditioned", "needs_prerequisite")


def _op_ge(a: Any, b: Any) -> bool:
    return a >= b


_OPS = {
    ">=": _op_ge,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    "<": lambda a, b: a < b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "has": lambda a, b: b in a,        # 成员/子串：b in a
    "not_has": lambda a, b: b not in a,
}


@dataclass
class Clause:
    """单个触发子句：world_state[var] <op> value。"""

    var: str
    op: str
    value: Any


@dataclass
class TriggerCondition:
    """触发条件：所有子句同时满足（AND）。无子句恒为 False（无法自动重激活）。"""

    clauses: list[Clause] = field(default_factory=list)

    def evaluate(self, world_state: dict[str, Any]) -> bool:
        if not self.clauses:
            return False
        for c in self.clauses:
            if c.var not in world_state:
                return False
            fn = _OPS.get(c.op)
            if fn is None:
                return False
            try:
                if not fn(world_state[c.var], c.value):
                    return False
            except TypeError:
                return False
        return True

    def to_dict(self) -> dict:
        return {"clauses": [asdict(c) for c in self.clauses]}

    @classmethod
    def from_dict(cls, data: dict) -> "TriggerCondition":
        return cls(clauses=[Clause(**c) for c in data.get("clauses", [])])


@dataclass
class LedgerEntry:
    """一条可行性记录。"""

    goal_id: str
    state: str
    reason: str = ""
    trigger: TriggerCondition | None = None

    def is_reactivatable(self) -> bool:
        return self.state in REACTIVATABLE_STATES and self.trigger is not None


class FeasibilityLedger:
    """可行性账本：记录阻塞目标与触发条件，随世界状态变化重激活。"""

    def __init__(self) -> None:
        self._entries: dict[str, LedgerEntry] = {}

    def record(
        self,
        goal_id: str,
        state: str,
        reason: str = "",
        trigger: TriggerCondition | None = None,
    ) -> None:
        """记录/更新一个目标的可行性状态。"""
        if state not in FEASIBILITY_STATES:
            raise ValueError(f"非法可行性状态：{state}")
        self._entries[goal_id] = LedgerEntry(goal_id, state, reason, trigger)

    def get(self, goal_id: str) -> LedgerEntry | None:
        return self._entries.get(goal_id)

    def entries(self) -> list[LedgerEntry]:
        return list(self._entries.values())

    def blocked_entries(self) -> list[LedgerEntry]:
        return [e for e in self._entries.values() if e.state in REACTIVATABLE_STATES]

    def on_world_change(self, world_state: dict[str, Any]) -> list[str]:
        """condition watcher：返回触发条件已满足、应被重新激活的 goal_id 列表。

        被重激活的条目状态置为 feasible（不再计入阻塞）。返回顺序按记录顺序稳定。
        """
        reactivated: list[str] = []
        for entry in self._entries.values():
            if entry.is_reactivatable() and entry.trigger.evaluate(world_state):
                entry.state = "feasible"
                reactivated.append(entry.goal_id)
        return reactivated

    def retire_unmet(
        self, world_state: dict[str, Any], reason: str = "",
    ) -> list[str]:
        """``on_world_change`` 的反向：可行条目的条件不再成立时退回阻塞。

        对象绑定变化需要的是这一半——外部目标对象换了之后，依赖旧对象的目标不能
        继续当作可行。退回 ``needs_prerequisite`` 而不是 ``obsolete``：对象换回来
        或重新核验通过时，``on_world_change`` 能把它们原样激活，不必重新规划。

        只处理声明了触发条件的条目。没声明依赖的目标与本次变化无关，不受影响。
        """
        retired: list[str] = []
        for entry in self._entries.values():
            if entry.state != "feasible" or entry.trigger is None:
                continue
            if not entry.trigger.evaluate(world_state):
                entry.state = "needs_prerequisite"
                entry.reason = reason or entry.reason
                retired.append(entry.goal_id)
        return retired

    # ---- 持久化（阻塞目标与触发条件）----

    def save(self, path) -> None:
        """落盘为 JSON（方案D：账本跨 run 持久化）。"""
        import json
        from pathlib import Path

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")

    @classmethod
    def load(cls, path) -> "FeasibilityLedger | None":
        """从 JSON 加载；文件不存在/损坏返回 None。"""
        import json
        from pathlib import Path

        p = Path(path)
        if not p.exists():
            return None
        try:
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, ValueError, KeyError):
            return None

    def to_dict(self) -> dict:
        out = []
        for e in self._entries.values():
            out.append({
                "goal_id": e.goal_id,
                "state": e.state,
                "reason": e.reason,
                "trigger": e.trigger.to_dict() if e.trigger else None,
            })
        return {"entries": out}

    @classmethod
    def from_dict(cls, data: dict) -> "FeasibilityLedger":
        ledger = cls()
        for raw in data.get("entries", []):
            trig = raw.get("trigger")
            ledger._entries[raw["goal_id"]] = LedgerEntry(
                goal_id=str(raw["goal_id"]),
                state=str(raw.get("state", "blocked_temporary")),
                reason=str(raw.get("reason", "")),
                trigger=TriggerCondition.from_dict(trig) if trig else None,
            )
        return ledger
