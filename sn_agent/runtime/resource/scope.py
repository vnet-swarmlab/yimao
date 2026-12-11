"""对象作用域协调：把一次观测变成「哪些目标失效、哪些证据出局」。

串起四件已有的东西，不新增第五套机制：

    适配器给出指纹 → BindingRegistry 判定绑定版本
                   → FeasibilityLedger 失效/恢复受影响目标
                   → out_of_scope 拦住转引旧对象的证据

没有任何适配器登记过绑定时，全链路静默：``observe`` 不会被调用，``out_of_scope``
返回的判据恒为空。普通开发、检索、一次性 shell 任务因此不多出任何门槛——这是
「宁可漏管，不可误锁」在实现上的落点。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from sn_agent.runtime.feasibility_ledger import FeasibilityLedger
from sn_agent.runtime.resource.binding import (
    STATE_CONFLICT,
    SUBJECT_CHANGED,
    BindingRegistry,
    ResourceBinding,
)


@dataclass(slots=True)
class ScopeEvent:
    """一次观测的后果。``retired``/``reactivated`` 是目标 id，供重新规划使用。"""

    event: str
    binding: ResourceBinding
    retired: list[str] = field(default_factory=list)
    reactivated: list[str] = field(default_factory=list)

    @property
    def requires_replanning(self) -> bool:
        return bool(self.retired or self.reactivated)

    @property
    def needs_adjudication(self) -> bool:
        """同指纹但实测矛盾：暂停相关验收、重新观测，不自动开新版本。"""
        return self.event == STATE_CONFLICT


class ResourceScope:
    """一个会话内全部有状态资源的作用域视图。"""

    def __init__(
        self, registry: BindingRegistry, ledger: FeasibilityLedger | None = None,
    ) -> None:
        self.registry = registry
        self.ledger = ledger

    def observe(
        self,
        resource_key: str,
        subject_fingerprint: str,
        *,
        incarnation: str = "",
        at_step: int = 0,
        reconnected: bool = False,
        suspect_reset: bool = False,
        verification_ref: str = "",
    ) -> ScopeEvent:
        event, binding = self.registry.observe(
            resource_key, subject_fingerprint,
            incarnation=incarnation, at_step=at_step, reconnected=reconnected,
            suspect_reset=suspect_reset, verification_ref=verification_ref,
        )
        if self.ledger is None or event != SUBJECT_CHANGED:
            return ScopeEvent(event, binding)
        # 换了对象才动目标：重连、普通状态变化都不触发重新规划。
        world = self.registry.world_state()
        retired = self.ledger.retire_unmet(world, reason="目标对象已更换，需重新核验")
        reactivated = self.ledger.on_world_change(world)
        return ScopeEvent(event, binding, retired=retired, reactivated=reactivated)

    def out_of_scope(self, resource_key: str) -> Callable[[list[int]], list[int]]:
        """产出可直接传给 ``verify_step_references`` 的判据。"""

        def predicate(step_numbers: list[int]) -> list[int]:
            return self.registry.out_of_scope_steps(resource_key, step_numbers)

        return predicate
