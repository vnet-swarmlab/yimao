"""已验证目标事件 → 轨迹 objective_progress 的领域无关桥。

产出写进 ``AgentStep.objective_progress`` / ``objective_event_ids`` /
``terminal_outcome``，消费方是停滞检测（``evolver/stall_detector``）、评测进度
提取（``eval/progress``）、OTel 导出、run 内记忆闭环和 runner 的终局判定。
它不计算任何分数。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ObjectiveProgressSignal:
    value: float | None = None
    confidence: float = 0.0
    source: str | None = None
    goal_ids: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    terminal_outcome: str | None = None


class ObjectiveProgressBridge:
    """把已验证的目标完成聚合成单调递增的事件计数。

    信号按步缓存，多个 hook 可以重复读取而不会重复消费或重复计数。
    缺失事件保持"未知"，不会被当成停滞。
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        minimum_confidence: float = 0.8,
        unverified_confidence: float = 0.4,
    ) -> None:
        self.enabled = enabled
        self.minimum_confidence = min(1.0, max(0.0, float(minimum_confidence)))
        self.unverified_confidence = min(
            1.0, max(0.0, float(unverified_confidence))
        )
        self._counted_goal_ids: set[str] = set()
        self._pending_by_step: dict[int, set[str]] = {}
        self._confidence_by_step: dict[int, float] = {}
        self._evidence_refs_by_step: dict[int, set[str]] = {}
        self._terminal_by_step: dict[int, tuple[str, float]] = {}
        self._cache: dict[int, ObjectiveProgressSignal] = {}
        self._baseline_emitted = False

    @property
    def value(self) -> float:
        return float(len(self._counted_goal_ids))

    def is_goal_verified(self, goal_id: str) -> bool:
        return goal_id in self._counted_goal_ids

    def seed(self, goal_ids: set[str] | list[str] | tuple[str, ...]) -> None:
        """恢复已验证目标，不因此产生新的进度事件。"""
        self._counted_goal_ids.update(str(item) for item in goal_ids if item)
        self._cache.clear()

    def mark_goal_completed(
        self,
        goal_id: str,
        *,
        step: int,
        confidence: float,
        evidence_refs: tuple[str, ...] | list[str] = (),
    ) -> bool:
        if not self.enabled or not goal_id or step < 1:
            return False
        confidence = min(1.0, max(0.0, float(confidence)))
        if confidence < self.minimum_confidence or goal_id in self._counted_goal_ids:
            return False
        self._counted_goal_ids.add(goal_id)
        self._pending_by_step.setdefault(step, set()).add(goal_id)
        self._confidence_by_step[step] = max(
            confidence, self._confidence_by_step.get(step, 0.0)
        )
        if evidence_refs:
            self._evidence_refs_by_step.setdefault(step, set()).update(
                str(item) for item in evidence_refs if item
            )
        self._cache.pop(step, None)
        return True

    def mark_terminal(
        self,
        outcome: str,
        *,
        step: int,
        confidence: float = 1.0,
    ) -> bool:
        if not self.enabled or outcome not in {"success", "failure"} or step < 1:
            return False
        confidence = min(1.0, max(0.0, float(confidence)))
        if confidence < self.minimum_confidence:
            return False
        self._terminal_by_step[step] = (outcome, confidence)
        self._cache.pop(step, None)
        return True

    def signal_for_step(self, step: int) -> ObjectiveProgressSignal:
        if not self.enabled or step < 1:
            return ObjectiveProgressSignal()
        cached = self._cache.get(step)
        if cached is not None:
            return cached

        goal_ids = tuple(sorted(self._pending_by_step.get(step, set())))
        terminal = self._terminal_by_step.get(step)
        if goal_ids:
            signal = ObjectiveProgressSignal(
                value=self.value,
                confidence=self._confidence_by_step.get(step, 1.0),
                source="verified_goal_completion",
                goal_ids=goal_ids,
                evidence_refs=tuple(
                    sorted(self._evidence_refs_by_step.get(step, set()))
                ),
                terminal_outcome=terminal[0] if terminal else None,
            )
            self._baseline_emitted = True
        elif terminal:
            signal = ObjectiveProgressSignal(
                value=None,
                confidence=terminal[1],
                source="verified_goal_terminal",
                terminal_outcome=terminal[0],
            )
        elif not self._baseline_emitted:
            signal = ObjectiveProgressSignal(
                value=self.value,
                confidence=1.0,
                source="verified_goal_completion",
            )
            self._baseline_emitted = True
        else:
            signal = ObjectiveProgressSignal()
        self._cache[step] = signal
        return signal


__all__ = ["ObjectiveProgressBridge", "ObjectiveProgressSignal"]
