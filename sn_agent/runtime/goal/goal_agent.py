"""Goal-side ownership of task dispatch, evidence review, and goal transitions."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable

from sn_agent.runtime.goal.action_handoff import (
    ActionTaskAuthorization,
    GoalBranchItem,
    HandoffCoordinator,
)
from sn_agent.runtime.goal.goal_decomposition_loop import GoalDecompositionLoop, SubGoalSpec
from sn_agent.runtime.goal.goal_evolution_tree import GoalEvolutionTree, normalize_goal_relation
from sn_agent.runtime.goal.goal_runtime import GoalRuntime
from sn_agent.runtime.goal.observation_store import StoredObservation


@dataclass(frozen=True, slots=True)
class InitialGoalPlan:
    """Auditable Goal Agent decision that creates the first actionable goal."""

    planning_summary: str
    subgoals: tuple[str, ...]
    raw_model_response: str | None = None
    expansions: tuple[GoalExpansion, ...] = ()


@dataclass(frozen=True, slots=True)
class GoalExpansion:
    """A model-proposed goal-tree growth based on the latest observation."""

    description: str
    parent_id: str
    relation: str = "follows"
    # A reflection may create several levels at once. ``local_id`` lets a
    # later expansion name an earlier expansion as its parent before the tree
    # allocator has assigned a persistent gN id.
    local_id: str | None = None
    # Exactly one newly created leaf may be nominated as the next Current Goal.
    is_current: bool = False
    resume_goal_id: str | None = None
    # A concrete future sibling, not a phase and not the nominated Current Goal.
    is_pending: bool = False


def _node_type(item: "GoalExpansion") -> str:
    # "pending" survives in the tree so a later review knows the leaf was planned before
    # the findings that should shape it (run 693ab8 fast-dispatched such a leaf as is).
    return "current" if item.is_current else "pending" if item.is_pending else "phase"


def validate_expansions(expansions: tuple[GoalExpansion, ...], existing_ids: set[str]) -> None:
    """Validate all model-created nodes before allocating any persistent IDs."""
    local_ids: set[str] = set()
    for item in expansions:
        if not item.description.strip() or not item.local_id:
            raise ValueError("new_subgoals requires non-empty description and local_id")
        if item.local_id in existing_ids | local_ids:
            raise ValueError("new_subgoals contains duplicate local_id")
        if item.parent_id not in existing_ids | local_ids:
            raise ValueError("new_subgoals references unknown parent_id")
        normalize_goal_relation(item.relation)
        if item.is_current and item.is_pending:
            raise ValueError("a goal cannot be both current and pending")
        if item.resume_goal_id is not None and (
            item.resume_goal_id != item.parent_id or item.resume_goal_id not in existing_ids
            or normalize_goal_relation(item.relation) != "requires"
        ):
            raise ValueError("resume_goal_id must reference the existing requires parent")
        local_ids.add(item.local_id)
    currents = [item for item in expansions if item.is_current]
    if len(currents) != 1:
        raise ValueError("new_subgoals must nominate exactly one goal_type=current")
    parent_ids = {item.parent_id for item in expansions}
    if currents[0].local_id in parent_ids:
        raise ValueError("goal_type=current must be a leaf")
    if any(item.is_pending and item.local_id in parent_ids for item in expansions):
        raise ValueError("goal_type=pending must be a concrete leaf; use phase for a parent")


@dataclass(frozen=True, slots=True)
class ParentGoalCompletion:
    goal_id: str
    reflection: str
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GoalDecision:
    """A Goal Agent reflection outcome; policy can be model-backed or deterministic."""

    kind: str
    reflection: str
    next_goal_id: str | None = None
    next_instruction: str | None = None
    expansions: tuple[GoalExpansion, ...] = ()
    current_goal_satisfied: bool | None = None
    completion_evidence_refs: tuple[str, ...] = ()
    raw_model_response: str | None = None
    user_question: str | None = None
    revised_root_goal: str | None = None
    action_advisory: str | None = None
    consultation_reply_kind: str | None = None
    discussion_summary: str = ""
    consultation_escalated: bool = False
    parent_completions: tuple[ParentGoalCompletion, ...] = ()
    requirement_completions: tuple = ()
    conflict_id: str | None = None
    conflict_resolution: str | None = None
    conflict_reason: str = ""
    conflict_overrides: tuple[str, ...] = ()

    @classmethod
    def completed(
        cls,
        reflection: str,
        *,
        next_goal_id: str | None = None,
        next_instruction: str | None = None,
        expansions: tuple[GoalExpansion, ...] = (),
        completion_evidence_refs: tuple[str, ...] = (),
        raw_model_response: str | None = None,
        action_advisory: str | None = None,
    ) -> "GoalDecision":
        return cls(
            "completed", reflection, next_goal_id, next_instruction, expansions,
            True, completion_evidence_refs, raw_model_response,
            action_advisory=action_advisory,
        )

    @classmethod
    def root_completed(
        cls,
        reflection: str,
        *,
        completion_evidence_refs: tuple[str, ...] = (),
        raw_model_response: str | None = None,
        action_advisory: str | None = None,
    ) -> "GoalDecision":
        return cls(
            "root_completed", reflection,
            current_goal_satisfied=True,
            completion_evidence_refs=completion_evidence_refs,
            raw_model_response=raw_model_response,
            action_advisory=action_advisory,
        )

    @classmethod
    def continue_goal(
        cls,
        reflection: str,
        *,
        next_goal_id: str | None = None,
        next_instruction: str,
        expansions: tuple[GoalExpansion, ...] = (),
        completion_evidence_refs: tuple[str, ...] = (),
        raw_model_response: str | None = None,
        action_advisory: str | None = None,
    ) -> "GoalDecision":
        return cls(
            "continue", reflection, next_goal_id, next_instruction, expansions,
            False, completion_evidence_refs, raw_model_response,
            action_advisory=action_advisory,
        )

    @classmethod
    def ask(
        cls,
        reflection: str,
        *,
        question: str | None = None,
        next_goal_id: str | None = None,
        next_instruction: str | None = None,
        expansions: tuple[GoalExpansion, ...] = (),
        current_goal_satisfied: bool | None = None,
        completion_evidence_refs: tuple[str, ...] = (),
        raw_model_response: str | None = None,
    ) -> "GoalDecision":
        return cls(
            "ask",
            reflection,
            next_goal_id,
            next_instruction,
            expansions,
            current_goal_satisfied=current_goal_satisfied,
            completion_evidence_refs=completion_evidence_refs,
            raw_model_response=raw_model_response,
            user_question=question,
        )

    @classmethod
    def blocked(cls, reflection: str, *, raw_model_response: str | None = None) -> "GoalDecision":
        return cls("blocked", reflection, current_goal_satisfied=False, raw_model_response=raw_model_response)


@dataclass(frozen=True, slots=True)
class GoalReview:
    kind: str
    reflection: str
    goal_id: str
    authorization: ActionTaskAuthorization | None = None
    next_goal_id: str | None = None
    next_instruction: str | None = None
    raw_model_response: str | None = None
    question: str | None = None
    action_advisory: str | None = None
    consultation_reply_kind: str | None = None
    discussion_summary: str = ""
    consultation_escalated: bool = False
    parent_completions: tuple[ParentGoalCompletion, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    conflict_id: str | None = None


GoalDecisionPolicy = Callable[[StoredObservation], GoalDecision]


class GoalAgent:
    """The only component permitted to mutate goals or grant action authority."""

    def __init__(
        self,
        runtime: GoalRuntime,
        handoff: HandoffCoordinator,
        *,
        state_path: str | Path | None = None,
        decide: GoalDecisionPolicy | None = None,
        root_completion_guard: Callable[[], str | None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.handoff = handoff
        self.state_path = Path(state_path) if state_path is not None else None
        self.decide = decide or (lambda _observation: GoalDecision.ask("需要进一步确认观察结果"))
        self.root_completion_guard = root_completion_guard

    @property
    def tree(self):
        return self.runtime.tree

    @classmethod
    def for_task(
        cls,
        task: str,
        *,
        run_dir: str | Path,
        handoff: HandoffCoordinator,
        decide: GoalDecisionPolicy | None = None,
    ) -> "GoalAgent":
        run_dir = Path(run_dir)
        runtime = GoalRuntime.from_loop(GoalDecompositionLoop(GoalEvolutionTree(task)))
        return cls(runtime, handoff, state_path=run_dir / "goal_state.json", decide=decide)

    def dispatch(
        self,
        goal: str,
        instruction: str,
        allowed_tools: Iterable[str] = (),
        *,
        evidence_requirements: Iterable[str] = (),
        budget: dict | None = None,
        user_guidance: str = "",
        goal_advisory: str = "",
        consultation_context: str = "",
    ) -> ActionTaskAuthorization:
        node = self._resolve_goal(goal)
        if node.goal_type == "phase":
            raise ValueError("phase must be refined into a current child before Action dispatch")
        node.goal_type = "current"  # a pending leaf becomes current once it is dispatched
        if any(child.resume_goal_id == node.goal_id and not child.is_terminal()
               for child in self.runtime.tree.children(node.goal_id)):
            raise ValueError("Current Goal must wait for its unfinished prerequisite")
        branch = tuple(
            GoalBranchItem(
                goal_id=item.goal_id,
                description=item.description,
                parent_id=item.parent_id,
                relation=item.relation,
                status=item.status,
            )
            for item in self.runtime.tree.active_chain(node.goal_id)
        )
        authorization = self.handoff.authorize(
            node.goal_id,
            instruction,
            root_goal=self.runtime.tree.get(self.runtime.tree.root_id).description,
            internal_task_policy=self.runtime.internal_task_policy,
            active_goal_branch=branch,
            goal_advisory=goal_advisory,
            consultation_context=consultation_context,
            user_guidance=user_guidance,
        )
        self.runtime.tree.set_focus(node.goal_id)
        self._save()
        return authorization

    def prepare_initial_goal(self, subgoals: Iterable[str] | InitialGoalPlan):
        """Install Goal Agent-generated initial subgoals; never invent template text."""
        root = self.runtime.tree.get(self.runtime.tree.root_id)
        if isinstance(subgoals, InitialGoalPlan):
            if subgoals.expansions:
                if self.runtime.tree.children(root.goal_id):
                    raise ValueError("initial hierarchy cannot replace an existing goal tree")
                validate_expansions(subgoals.expansions, {root.goal_id})
                if any(item.resume_goal_id for item in subgoals.expansions):
                    raise ValueError("initial planning has no Current Goal to resume")
                local_ids: dict[str, str] = {}
                focus_id = None
                for item in subgoals.expansions:
                    parent_id = local_ids.get(item.parent_id, item.parent_id)
                    goal_id = self.runtime.tree.add_goal(
                        item.description, parent_id, normalize_goal_relation(item.relation),
                    )
                    self.runtime.tree.get(goal_id).goal_type = _node_type(item)
                    local_ids[item.local_id] = goal_id
                    if item.is_current:
                        focus_id = goal_id
                self.runtime.tree.set_focus(focus_id)
                self._save()
                return self.runtime.tree.get(focus_id)
            subgoals = subgoals.subgoals
        descriptions = [str(item).strip() for item in subgoals if str(item).strip()]
        if not descriptions:
            raise ValueError("Goal Agent must generate at least one initial subgoal")
        if not self.runtime.tree.children(root.goal_id):
            self.runtime.loop.decompose(
                root.goal_id,
                [SubGoalSpec(description, relation="explores") for description in descriptions],
            )
        focus_id = self.runtime.loop.select_focus()
        if focus_id is None:
            raise ValueError("initial goal decomposition produced no actionable subgoal")
        self._save()
        return self.runtime.tree.get(focus_id)


    def _verified_decision_refs(self, decision, observation, *, allow_failed=False):
        """Recheck cited history within this run and the report's task epoch/cutoff."""
        from sn_agent.runtime.evidence_verifier import (
            CONTROL_TOOLS,
            observation_events,
            verify_step_references,
        )
        from sn_agent.runtime.goal.evidence_lookup import report_end_step
        from sn_agent.runtime.trace import TraceRecorder

        if self.state_path is None:
            return observation.verified_refs
        run_dir = self.state_path.parent
        if observation.extras.get("session_id", run_dir.name) != run_dir.name:
            return ()
        recorder = TraceRecorder(run_dir)
        end = report_end_step(observation)
        boundary = recorder.read_step(end) if end is not None else None
        # Legacy reports without a known epoch cannot safely extend their scope.
        if boundary is None or boundary.task_epoch is None:
            return observation.verified_refs
        allow_failed = allow_failed or "evidence_status" in decision.conflict_overrides
        candidates = [*observation.verified_refs, *decision.completion_evidence_refs]
        if allow_failed:
            candidates.extend(item.reference for item in observation.evidence)
        for item in (*decision.requirement_completions, *decision.parent_completions):
            candidates.extend(item.evidence_refs)
        def executed(ref):
            step = recorder.read_step(int(ref.split(":")[1]))
            return step is not None and step.failure_category != "policy_or_strategy" and all(
                event.get("name") not in CONTROL_TOOLS
                and str(event.get("status", "")).lower() not in {"rejected", "cancelled"}
                and str(event.get("observation", "")).strip()
                for event in observation_events(step))

        return tuple(
            ref for ref in dict.fromkeys(candidates)
            if (match := re.fullmatch(r"step:([1-9]\d*)", ref))
            and (verify_step_references(
                recorder, [int(match[1])], before_step=end + 1,
                task_epoch=boundary.task_epoch,
            ).verified or (allow_failed and executed(ref) and verify_step_references(
                recorder, [int(match[1])], before_step=end + 1,
                task_epoch=boundary.task_epoch, allow_failed=True,
            ).verified))
        )

    def validate_requirement_completions(self, decision, observation):
        from copy import deepcopy

        from sn_agent.runtime.trace import TraceRecorder

        requirements = deepcopy(self.runtime.requirements)
        if decision.requirement_completions:
            if self.state_path is None:
                raise ValueError("requirement acceptance requires a durable evidence store")
            requirements.accept(decision.requirement_completions,
                                verified_refs=self._verified_decision_refs(decision, observation),
                                recorder=TraceRecorder(self.state_path.parent),
                                allow_failed="evidence_status" in decision.conflict_overrides)
        return requirements

    def decision_conflicts(self, decision, observation):
        """Read-only preflight. Never normalize a disputed completion into continue."""
        if decision.kind == "ask":
            return []
        conflicts = []
        def add(code, reason, overridable):
            if code not in decision.conflict_overrides:
                conflicts.append({"code": code, "reason": reason, "overridable": overridable})

        completing = decision.kind in {"completed", "root_completed"} or decision.current_goal_satisfied is True
        if not (completing or decision.parent_completions or decision.requirement_completions):
            return []
        strict = set(self._verified_decision_refs(decision, observation))
        permissive = set(self._verified_decision_refs(decision, observation, allow_failed=True))
        current_refs = set(decision.completion_evidence_refs or tuple(item.reference for item in observation.evidence))
        refs = set(current_refs)
        for item in (*decision.parent_completions, *decision.requirement_completions):
            refs.update(item.evidence_refs)
        excluded = refs & (permissive - strict)
        if excluded:
            add("evidence_status", "证据来源可回读，但程序因失败状态排除这些回执：" + ", ".join(sorted(excluded)), True)
        if completing and not (current_refs & permissive):
            add("missing_completion_evidence", "完成决定没有可定位的本运行外部证据；需修正引用或补证，不能把模型报告作为外部回执。", False)
        node = self.runtime.tree.get(self.handoff.active_authorization.goal_id)
        if decision.kind == "root_completed" or (completing and node.goal_id == self.runtime.tree.root_id):
            # Evaluate semantic blockers before mutating the requirement projection.
            candidate = replace(decision, conflict_overrides=(*decision.conflict_overrides, "evidence_status"))
            try:
                pending = self.validate_requirement_completions(candidate, observation).pending_message()
            except ValueError as exc:
                add("requirement_validation", str(exc), False)
            else:
                if pending:
                    add("pending_requirements", pending + "；请逐项给出验收证据，不能降低用户要求。", False)
            if self.root_completion_guard is not None and (reason := self.root_completion_guard()):
                add("root_completion_guard", reason, True)
            closing = {self.runtime.tree.root_id, node.goal_id, *(item.goal_id for item in decision.parent_completions)}
            unfinished = [item.goal_id for item in self.runtime.tree.all_goals()
                          if item.status in {"open", "blocked"} and item.goal_id not in closing]
            if unfinished:
                # Overridable: when the user's result is already proven, branches planned for the
                # old route (another way to raise money) are moot. Upholding closes them; it used to
                # send Action to finish them first (run 17007d fished at step 318, ended at 417).
                add("unfinished_goals", "结束整轮会留下未处理目标：" + ", ".join(unfinished)
                    + "；若用户的最终结果已有证据覆盖、这些目标已不再需要，可维持原决定并说明，程序会将其关闭；"
                    "否则请继续处理。", True)
        return conflicts

    def receive_observation(
        self,
        observation: StoredObservation,
        *,
        decision: GoalDecision | None = None,
    ) -> GoalReview:
        authorization = self.handoff.active_authorization
        if authorization is None or observation.authorization_id != authorization.authorization_id:
            raise ValueError("observation does not belong to the active Current Goal")
        node = self.runtime.tree.get(authorization.goal_id)
        decision = decision or self.decide(observation)
        from sn_agent.runtime.goal.decision_conflict import GoalDecisionConflict
        if conflicts := self.decision_conflicts(decision, observation):
            raise GoalDecisionConflict(conflicts)
        # Ask-User is a separate control-flow boundary. The first ask freezes
        # the tree exactly as it is; status transitions and expansions are
        # reconsidered only after Goal receives the user's natural-language reply.
        if decision.kind == "ask":
            question = (decision.user_question or decision.reflection).strip()
            self._save()
            return GoalReview(
                "ask",
                decision.reflection,
                node.goal_id,
                raw_model_response=decision.raw_model_response,
                question=question,
            )
        requirements = self.validate_requirement_completions(decision, observation)
        existing_open_goal_ids = {
            item.goal_id
            for item in self.runtime.tree.all_goals()
            if item.status in {"open", "blocked"} and item.goal_id != node.goal_id
        }
        if any(item.local_id is not None for item in decision.expansions):
            validate_expansions(decision.expansions, {item.goal_id for item in self.runtime.tree.all_goals()})
        self.validate_parent_completions(decision, observation, node.goal_id)
        self.validate_prerequisites(decision, node.goal_id)
        self.runtime.requirements = requirements
        expanded_goal_ids: list[str] = []
        current_expanded_goal_ids: list[str] = []
        local_goal_ids: dict[str, str] = {}
        for expansion in decision.expansions:
            description = expansion.description.strip()
            if not description:
                continue
            parent_id = local_goal_ids.get(expansion.parent_id, expansion.parent_id)
            created_goal_id = self.runtime.tree.add_goal(
                description,
                parent_id=parent_id,
                relation=normalize_goal_relation(expansion.relation),
            )
            expanded_goal_ids.append(created_goal_id)
            if expansion.local_id:
                self.runtime.tree.get(created_goal_id).goal_type = _node_type(expansion)
                if expansion.resume_goal_id:
                    self.runtime.tree.get(created_goal_id).resume_goal_id = expansion.resume_goal_id
                    self.runtime.tree.set_status(parent_id, "blocked", decision.reflection)
                elif parent_id != self.runtime.tree.root_id:
                    self.runtime.tree.get(parent_id).goal_type = "phase"
                local_goal_ids[expansion.local_id] = created_goal_id
            if expansion.is_current:
                current_expanded_goal_ids.append(created_goal_id)

        def expanded_focus() -> str | None:
            candidates = current_expanded_goal_ids or list(reversed(expanded_goal_ids))
            return next((
                goal_id for goal_id in candidates
                if self.runtime.tree.get(goal_id).status == "open"
            ), None)
        if decision.revised_root_goal:
            # A user can replace the ultimate goal while answering an Ask.
            # Preserve old nodes for audit, retire their open branches, and
            # continue only from the new leaf nominated by the second review.
            self.runtime.tree.revise_root(decision.revised_root_goal, decision.reflection)
            from sn_agent.runtime.task_requirements import TaskRequirements

            self.runtime.requirements = TaskRequirements.from_text(decision.revised_root_goal)
            for goal_id in existing_open_goal_ids | {node.goal_id}:
                if goal_id != self.runtime.tree.root_id:
                    candidate = self.runtime.tree.get(goal_id)
                    if candidate.status in {"open", "blocked"}:
                        self.runtime.tree.set_status(goal_id, "superseded", decision.reflection)
            next_goal_id = expanded_focus()
            if next_goal_id is None:
                raise ValueError("a revised Root Goal requires a newly generated Current Goal")
            self.runtime.tree.set_focus(next_goal_id)
            self._save()
            return GoalReview(
                "continue",
                decision.reflection,
                node.goal_id,
                next_goal_id=next_goal_id,
                next_instruction=self.runtime.tree.get(next_goal_id).description,
                raw_model_response=decision.raw_model_response,
                action_advisory=decision.action_advisory,
            )
        effective_kind = decision.kind
        if decision.current_goal_satisfied is True and decision.kind == "continue":
            effective_kind = "completed"
        elif decision.current_goal_satisfied is False and decision.kind in {"completed", "root_completed"}:
            effective_kind = "continue" if decision.next_instruction else "ask"
        verified_refs = set(self._verified_decision_refs(decision, observation))
        claimed_refs = decision.completion_evidence_refs
        completion_refs = tuple(ref for ref in claimed_refs if ref in verified_refs)
        # Evidence is context for Goal judgment, not permission to dispatch the
        # next Current Goal. If the model formats references poorly, fall back
        # to the report's evidence that still passes the task/cutoff checks.
        if not claimed_refs:
            completion_refs = tuple(item.reference for item in observation.evidence if item.reference in verified_refs)
        if effective_kind in {"completed", "root_completed"}:
            evidence = decision.reflection
            if completion_refs:
                evidence += f"（引用 {'、'.join(completion_refs)}）"
            self.runtime.tree.complete(node.goal_id, evidence)
            node.verification_status = "verified" if completion_refs else "unverified"
            # Parent satisfaction is a separate Goal judgment, never inferred
            # from the number or status of the children generated so far.
            completions = {item.goal_id: item for item in decision.parent_completions}
            for ancestor in reversed(self.runtime.tree.active_chain(node.goal_id)[:-1]):
                if ancestor.goal_id in completions:
                    item = completions[ancestor.goal_id]
                    self.runtime.tree.complete(
                        ancestor.goal_id, f"{item.reflection}（引用 {'、'.join(item.evidence_refs)}）",
                    )
                    ancestor.verification_status = "verified"
            if effective_kind == "root_completed":
                if "unfinished_goals" in decision.conflict_overrides:
                    for item in self.runtime.tree.all_goals():
                        if item.status in {"open", "blocked"} and item.goal_id != self.runtime.tree.root_id:
                            self.runtime.tree.set_status(item.goal_id, "superseded", "根目标已完成，不再需要")
                root = self.runtime.tree.get(self.runtime.tree.root_id)
                if root.status != "completed":
                    self.runtime.tree.complete(root.goal_id, evidence)
                    root.verification_status = "verified" if completion_refs else "unverified"
                self.runtime.tree.focused_goal_id = None
                self._save()
                return GoalReview(
                    "completed_root", decision.reflection, node.goal_id,
                    raw_model_response=decision.raw_model_response,
                    parent_completions=decision.parent_completions,
                    evidence_refs=completion_refs,
                )
            if node.goal_id == self.runtime.tree.root_id:
                self.runtime.tree.focused_goal_id = None
                self._save()
                return GoalReview(
                    "completed", decision.reflection, node.goal_id,
                    raw_model_response=decision.raw_model_response,
                )
            next_goal_id = decision.next_goal_id
            next_goal_id = local_goal_ids.get(next_goal_id or "", next_goal_id)
            if next_goal_id == node.goal_id:
                next_goal_id = None
            if next_goal_id is not None and next_goal_id in existing_open_goal_ids:
                try:
                    candidate = self.runtime.tree.get(next_goal_id)
                    if candidate.status != "open" or candidate.goal_type == "phase":
                        next_goal_id = None
                except Exception:
                    next_goal_id = None
            else:
                # A model cannot predict IDs allocated to new_subgoals.  New
                # nodes are selected through expanded_goal_ids below.
                next_goal_id = None
            if next_goal_id is None:
                next_goal_id = expanded_focus()
            if next_goal_id is None and node.resume_goal_id:
                resumed = self.runtime.tree.get(node.resume_goal_id)
                if resumed.status == "open" and resumed.goal_type in {"current", "pending"}:
                    next_goal_id = resumed.goal_id
            if next_goal_id is None:
                next_goal_id = self.runtime.loop.select_focus(executable_only=True)
            if next_goal_id in {None, self.runtime.tree.root_id}:
                self._save()
                return GoalReview(
                    "ask",
                    f"{decision.reflection}；当前目标已完成，但没有生成可用的下一目标，"
                    "已停止设置 Current Goal 并等待重新规划",
                    node.goal_id,
                    raw_model_response=decision.raw_model_response,
                    parent_completions=decision.parent_completions,
                )
            self.runtime.tree.set_focus(next_goal_id)
            self._save()
            current_goal = self.runtime.tree.get(next_goal_id).description
            return GoalReview(
                "completed",
                decision.reflection,
                node.goal_id,
                next_goal_id=next_goal_id,
                next_instruction=current_goal,
                raw_model_response=decision.raw_model_response,
                action_advisory=decision.action_advisory,
                parent_completions=decision.parent_completions,
            )
        if effective_kind == "blocked":
            self.runtime.loop.block_focus(reason=decision.reflection)
            self._save()
            return GoalReview(
                "blocked", decision.reflection, node.goal_id,
                raw_model_response=decision.raw_model_response,
            )
        reflection = decision.reflection
        if effective_kind == "continue":
            if observation.verified_refs:
                progress = f"{reflection}（引用 {'、'.join(observation.verified_refs)}）"
                suspended = any(child.resume_goal_id == node.goal_id and not child.is_terminal()
                                for child in self.runtime.tree.children(node.goal_id))
                self.runtime.tree.set_status(node.goal_id, "blocked" if suspended else "open", progress)
            # A broad open phase may gain a concrete child when Action reports
            # a newly discovered rule/opportunity. Keep the phase open, but
            # move Current Goal to the nominated leaf instead of sending Action
            # back to the same broad wording.
            try:
                switch_id = self.stalled_switch_target(decision, observation, node.goal_id)
            except ValueError:
                switch_id = None  # the reviewer rejects this earlier; direct callers keep the goal
            next_goal_id = expanded_focus() or switch_id or node.goal_id
            self.runtime.tree.set_focus(next_goal_id)
            self._save()
            return GoalReview(
                "continue",
                reflection,
                node.goal_id,
                next_goal_id=next_goal_id,
                next_instruction=self.runtime.tree.get(next_goal_id).description,
                raw_model_response=decision.raw_model_response,
                action_advisory=decision.action_advisory,
            )
        self._save()
        return GoalReview(
            "ask", reflection, node.goal_id,
            next_goal_id=node.goal_id,
            next_instruction=node.description,
            raw_model_response=decision.raw_model_response,
        )

    def validate_prerequisites(self, decision: GoalDecision, current_id: str) -> None:
        tree = self.runtime.tree
        branch_ids = {node.goal_id for node in tree.active_chain(current_id)}
        closing = {item.goal_id for item in decision.parent_completions}
        if decision.current_goal_satisfied:
            closing.add(current_id)
        # learn6 diaoyu1: the fast review picked the waiting original goal but left its
        # prerequisite phase open, so the goal stayed blocked and the run stopped to ask.
        next_id = decision.next_goal_id
        if (decision.kind == "completed" and not decision.expansions and next_id
                and any(n.goal_id == next_id and n.status == "blocked" for n in tree.all_goals())
                and not self.can_resume_after(next_id, decision, current_id)):
            raise ValueError("next goal still waits on an open prerequisite; close that prerequisite "
                             "in parent_completions if this evidence satisfies it, or pick an open goal")
        if not decision.revised_root_goal:
            for goal_id in closing:
                target_id = tree.get(goal_id).resume_goal_id
                if not target_id or target_id in closing:
                    continue
                if decision.kind == "root_completed" and "unfinished_goals" not in decision.conflict_overrides:
                    raise ValueError("prerequisite completion cannot complete Root without accepting the original goal")
                # Further prerequisite work may stay below the original task;
                # an unrelated next task must not silently lose the return address.
                next_parent = decision.next_goal_id
                if decision.expansions:
                    by_local = {item.local_id: item for item in decision.expansions}
                    selected = next((item for item in decision.expansions if item.is_current), None)
                    next_parent = selected.parent_id if selected else None
                    visited = set()
                    while next_parent in by_local and next_parent not in visited:
                        visited.add(next_parent)
                        next_parent = by_local[next_parent].parent_id
                if next_parent is not None and target_id not in {
                    node.goal_id for node in tree.active_chain(next_parent)
                }:
                    raise ValueError("complete the prerequisite then resume its original goal or address its next condition")
        for item in decision.expansions:
            if not item.resume_goal_id:
                continue
            if (item.resume_goal_id not in branch_ids or item.resume_goal_id == tree.root_id
                    or item.parent_id != item.resume_goal_id or item.relation != "requires"):
                raise ValueError("resume_goal_id must be an active non-root requires ancestor or Current Goal")
            target = tree.get(item.resume_goal_id)
            if target.goal_type not in {"current", "pending"} or target.status not in {"open", "blocked"}:
                raise ValueError("resume_goal_id must reference a resumable current, not a phase or terminal goal")
            if target.goal_id in closing or decision.revised_root_goal:
                raise ValueError("cannot suspend a goal being completed or replaced")
            if decision.kind not in {"continue", "completed"}:
                raise ValueError("prerequisite creation requires continue or completed")

    def stalled_switch_target(
        self, decision: GoalDecision, observation: StoredObservation, current_id: str,
    ) -> str | None:
        """Where a stalled review moves focus on continue; None keeps the current goal.

        next_goal_id is otherwise ignored on continue. A stalled review may use it to
        leave the stuck goal for another open leaf; that goal stays open (it is not
        completed) so it can be picked up again later. Raises ValueError for a target
        that cannot be dispatched so the reviewer can repair it.
        """
        review = observation.extras.get("background_review")
        target_id = decision.next_goal_id
        if (
            decision.kind != "continue" or decision.expansions or not target_id
            or target_id == current_id or not isinstance(review, dict)
            or review.get("reason") != "stalled"
        ):
            return None
        tree = self.runtime.tree
        try:
            target = tree.get(target_id)
        except Exception:
            raise ValueError(f"next_goal_id {target_id!r} is not a goal in the tree") from None
        if target_id == tree.root_id or target.goal_type == "phase":
            raise ValueError("phase cannot be dispatched; select an open leaf goal or create a new current goal")
        if target.status != "open":
            raise ValueError("next Current Goal must be an open goal to leave a stalled goal")
        return target_id

    def can_resume_after(self, target_id: str, decision: GoalDecision, current_id: str) -> bool:
        """A Goal completion may release a waiting current, without authorizing it early."""
        closing = {item.goal_id for item in decision.parent_completions}
        if decision.current_goal_satisfied:
            closing.add(current_id)
        prerequisites = [child for child in self.runtime.tree.children(target_id)
                         if child.resume_goal_id == target_id and not child.is_terminal()]
        return bool(prerequisites) and all(child.goal_id in closing for child in prerequisites)

    def validate_parent_completions(
        self, decision: GoalDecision, observation: StoredObservation, current_id: str,
    ) -> None:
        """Reject unsupported ancestor closure before changing any tree state."""
        tree = self.runtime.tree
        ancestors = {node.goal_id: node for node in tree.active_chain(current_id)[:-1]
                     if node.goal_id != tree.root_id}
        claims = decision.parent_completions
        verified_refs = set(self._verified_decision_refs(decision, observation)) if claims else set()
        closing_ids = {item.goal_id for item in claims}
        if decision.current_goal_satisfied and decision.next_goal_id == current_id:
            raise ValueError(
                "cannot dispatch the Current Goal being completed; select another unfinished "
                "executable goal or create the next current goal under an unfinished parent. "
                "A next_instruction alone cannot reopen the completed goal."
            )
        if len(closing_ids) != len(claims):
            raise ValueError("parent_completions contains duplicate goal_id")
        if claims and (decision.current_goal_satisfied is not True
                       or decision.kind not in {"completed", "root_completed", "continue"}):
            raise ValueError("parent_completions requires a satisfied Current Goal")
        for item in claims:
            ancestor = ancestors.get(item.goal_id)
            if ancestor is None or ancestor.status not in {"open", "blocked"}:
                raise ValueError("parent_completions must reference an unfinished non-root ancestor")
            if not item.reflection.strip() or not item.evidence_refs:
                raise ValueError("parent_completions requires a judgment and evidence_refs")
            if not set(item.evidence_refs) <= verified_refs:
                raise ValueError("parent_completions evidence_refs must be verified task references before the report cutoff")
            if decision.kind != "root_completed" and any(
                child.status in {"open", "blocked"} and child.goal_id not in closing_ids | {current_id}
                for child in tree.children(item.goal_id)
            ):
                raise ValueError("parent_completions cannot leave unfinished child goals")
        if any(item.parent_id in closing_ids | {current_id}
               for item in decision.expansions) and claims:
            raise ValueError("cannot add new work beneath a goal being completed")
        if decision.next_goal_id in closing_ids:
            raise ValueError("cannot dispatch a parent being completed")
        if decision.kind == "root_completed" and "unfinished_goals" not in decision.conflict_overrides:
            open_phases = {goal_id for goal_id, node in ancestors.items()
                           if node.goal_type == "phase" and node.status in {"open", "blocked"}}
            if not open_phases <= closing_ids:
                raise ValueError("root_completed requires explicit completion of active phase ancestors")

    def receive_consultation(
        self,
        observation: StoredObservation,
        *,
        decision: GoalDecision | None = None,
    ) -> GoalReview:
        """Apply a consultation through the same validated transition as a handoff.

        The persisted escalation flag now identifies a formally reviewed
        consultation; no preliminary advisory/escalation call is required.
        """
        authorization = self.handoff.active_authorization
        if authorization is None or observation.authorization_id != authorization.authorization_id:
            raise ValueError("consultation does not belong to the active Current Goal")
        decision = decision or self.decide(observation)
        return replace(
            self.receive_observation(observation, decision=decision),
            consultation_escalated=True,
            consultation_reply_kind=decision.consultation_reply_kind or "suggestion",
            discussion_summary=decision.discussion_summary,
        )

    def _resolve_goal(self, goal: str):
        text = str(goal).strip()
        for node in self.runtime.tree.all_goals():
            if text in {node.goal_id, node.description}:
                return node
        if text:
            return self.runtime.tree.get(self.runtime.tree.root_id)
        return self.runtime.tree.focus() or self.runtime.tree.get(self.runtime.tree.root_id)

    def _save(self) -> None:
        if self.state_path is not None:
            self.runtime.save(self.state_path)
