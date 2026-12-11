"""Deterministic synchronization from ``task_plan`` state to the goal tree.

The bridge treats the plan as an execution-intent signal, never as completion
evidence on its own.  It keeps historical branches, focuses the single
``in_progress`` step, and returns a compact change set for runtime telemetry.

**当前生产路径不走这里。** Goal Agent 接管后，``AgentSession._install_goal_hook``
把 ``task_plan.on_update`` 置为 ``None``（"Goal alone changes tree state"），树状态
由 GoalAgent 独占；``sync()`` 在 ``sn_agent/`` 内已无调用方，只有测试在用。
判据：真实 run 的目标树里 ``follows`` 关系数为 0，而本桥只会建 ``follows`` 子节点。
保留本模块是为兼容与测试，不要据此认为「计划与目标树脱节」是缺陷——那是有意切断的。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from sn_agent.runtime.evidence_verifier import EvidenceVerification
from sn_agent.runtime.goal_decomposition_loop import GoalDecompositionLoop
from sn_agent.runtime.goal_evolution_tree import GoalNode
from sn_agent.utils.text_similarity import token_cosine


@dataclass(frozen=True, slots=True)
class PlanGoalCompletion:
    goal_id: str
    text: str
    evidence: str
    evidence_provided: bool
    evidence_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PlanGoalSyncResult:
    changed: bool
    focus_changed: bool
    previous_focus_id: str | None
    focus_id: str | None
    completed: tuple[PlanGoalCompletion, ...] = ()
    superseded_goal_ids: tuple[str, ...] = ()


class PlanGoalBridge:
    """Synchronize a full ``task_plan`` snapshot into one goal tree."""

    def __init__(
        self,
        loop: GoalDecompositionLoop,
        *,
        similarity_threshold: float = 0.85,
    ) -> None:
        self.loop = loop
        self.similarity_threshold = similarity_threshold
        self.goal_ids: dict[str, str] = {
            node.description: node.goal_id
            for node in loop.tree.children(loop.tree.root_id)
            if node.relation == "follows"
        }

    def sync(
        self,
        steps: list[dict[str, Any]],
        *,
        step_number: int,
        evidence_verifications: Mapping[int, EvidenceVerification] | None = None,
    ) -> PlanGoalSyncResult:
        tree = self.loop.tree
        previous_focus_id = tree.focused_goal_id
        changed = False
        completed: list[PlanGoalCompletion] = []
        current_goal_ids: set[str] = set()
        in_progress_goal_id: str | None = None
        reserved_goal_ids = {
            self.goal_ids[text]
            for item in steps
            if (text := str(item.get("step", "")).strip()) in self.goal_ids
        }

        verifications = evidence_verifications or {}
        for index, item in enumerate(steps):
            text = str(item.get("step", "")).strip()
            status = str(item.get("status", "")).strip()
            if not text or status not in {"pending", "in_progress", "completed", "blocked"}:
                continue
            goal_id = self._resolve_goal_id(
                text,
                require_open=status in {"pending", "in_progress"},
                excluded_ids=current_goal_ids | (reserved_goal_ids - {self.goal_ids.get(text)}),
            )
            if goal_id is None:
                goal_id = tree.add_goal(text, tree.root_id, "follows")
                changed = True
            self.goal_ids[text] = goal_id
            current_goal_ids.add(goal_id)
            node = tree.get(goal_id)

            if status == "completed":
                entry = self.loop.ledger.get(goal_id)
                if entry is not None and entry.state != "obsolete":
                    self.loop.ledger.record(goal_id, "obsolete", reason="plan step closed")
                    changed = True
                if node.status != "completed" or node.verification_status != "verified":
                    raw_evidence_value = item.get("evidence", "")
                    raw_evidence = (
                        raw_evidence_value.strip()
                        if isinstance(raw_evidence_value, str)
                        else ""
                    )
                    verification = verifications.get(index)
                    if verification is None or not verification.verified:
                        reason = (
                            verification.reason
                            if verification is not None
                            else "no evidence verification supplied"
                        )
                        claim = (
                            f"task_plan 未验证完成声明："
                            f"{raw_evidence or '未提供文字证据'}；{reason}"
                            f"（截至 step {step_number}）"
                        )
                        if node.status != "completed" or not node.evidence:
                            tree.set_status(goal_id, "completed", claim)
                            node.verification_status = "unverified"
                            changed = True
                        continue
                    refs = "、".join(verification.references)
                    evidence = (
                        f"{raw_evidence}（引用 {refs}；task_plan step {step_number}）"
                        if raw_evidence
                        else f"已验证轨迹引用 {refs}（task_plan step {step_number}）"
                    )
                    tree.set_status(goal_id, "completed", evidence)
                    node.verification_status = "verified"
                    completed.append(
                        PlanGoalCompletion(
                            goal_id=goal_id,
                            text=text,
                            evidence=evidence,
                            evidence_provided=bool(raw_evidence),
                            evidence_refs=verification.references,
                        )
                    )
                    changed = True
                continue

            if status == "blocked":
                if not node.is_terminal() and node.status != "blocked":
                    tree.set_status(goal_id, "blocked")
                    changed = True
                retry_when_value = item.get("retry_when", "")
                retry_when = (
                    retry_when_value.strip()
                    if isinstance(retry_when_value, str)
                    else ""
                )
                self.loop.ledger.record(
                    goal_id,
                    "retry_conditioned",
                    reason=retry_when or text,
                )
                continue

            # pending/in_progress are both open goal states; in_progress selects
            # the unique focus. A repeated terminal description creates a fresh
            # node in _resolve_goal_id rather than rewriting historical evidence.
            if node.status != "open":
                tree.set_status(goal_id, "open")
                node.verification_status = "unverified"
                changed = True
            entry = self.loop.ledger.get(goal_id)
            if entry is not None and entry.state != "feasible":
                self.loop.ledger.record(goal_id, "feasible", reason="plan step reopened")
                changed = True
            if status == "in_progress":
                in_progress_goal_id = goal_id

        superseded: list[str] = []
        for node in tree.children(tree.root_id):
            if (
                node.relation == "follows"
                and node.status in {"open", "blocked"}
                and node.goal_id not in current_goal_ids
            ):
                tree.set_status(node.goal_id, "superseded")
                if self.loop.ledger.get(node.goal_id) is not None:
                    self.loop.ledger.record(node.goal_id, "obsolete", reason="plan step superseded")
                superseded.append(node.goal_id)
                changed = True

        if in_progress_goal_id is not None:
            if tree.focused_goal_id != in_progress_goal_id:
                tree.set_focus(in_progress_goal_id)
                changed = True
        else:
            focus = tree.focus()
            if focus is None or focus.goal_id == tree.root_id or focus.status != "open":
                selected = self.loop.select_focus()
                if selected is None and not tree.get(tree.root_id).is_terminal():
                    tree.set_focus(tree.root_id)

        focus_id = tree.focused_goal_id
        return PlanGoalSyncResult(
            changed=changed,
            focus_changed=focus_id != previous_focus_id,
            previous_focus_id=previous_focus_id,
            focus_id=focus_id,
            completed=tuple(completed),
            superseded_goal_ids=tuple(superseded),
        )

    def _resolve_goal_id(
        self, text: str, *, require_open: bool, excluded_ids: set[str],
    ) -> str | None:
        tree = self.loop.tree
        exact = self.goal_ids.get(text)
        if exact is not None and exact not in excluded_ids:
            node = tree.get(exact)
            if not require_open or not node.is_terminal():
                return exact
        for node in self._plan_nodes():
            if node.goal_id in excluded_ids:
                continue
            if require_open and node.is_terminal():
                continue
            # Similar wording is useful for continuing an unverified plan,
            # but cannot transfer historical proof to a different claim.
            if node.is_terminal() and node.verification_status == "verified":
                continue
            if token_cosine(text, node.description) >= self.similarity_threshold:
                return node.goal_id
        return None

    def _plan_nodes(self) -> list[GoalNode]:
        tree = self.loop.tree
        return [
            node
            for node in tree.children(tree.root_id)
            if node.relation == "follows"
        ]
