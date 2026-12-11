"""Scoped Goal adjudication of program/Goal transition disagreements."""
from dataclasses import asdict, replace
from hashlib import sha256
import json


class GoalDecisionConflict(ValueError):
    def __init__(self, conflicts):
        self.conflicts = conflicts
        super().__init__("; ".join(item["reason"] for item in conflicts))


def decision_from_dict(data):
    from sn_agent.runtime.goal.goal_agent import GoalDecision, GoalExpansion, ParentGoalCompletion
    from sn_agent.runtime.task_requirements import RequirementCompletion

    data = dict(data)
    for key, cls in (("expansions", GoalExpansion), ("parent_completions", ParentGoalCompletion),
                     ("requirement_completions", RequirementCompletion)):
        data[key] = tuple(cls(**item) for item in data.get(key, ()))
    data["completion_evidence_refs"] = tuple(data.get("completion_evidence_refs", ()))
    data["conflict_overrides"] = ()
    return GoalDecision(**data)


def conflict_scope(goal, observation, decision):
    """Bind permission to one report, authorization, goal state and cited receipts."""
    from sn_agent.runtime.trace import TraceRecorder
    from sn_agent.runtime.goal.evidence_lookup import report_end_step
    import re

    value = {"report": observation.to_dict(), "authorization": goal.handoff.active_authorization.authorization_id,
             "runtime": goal.runtime.to_dict()}
    if goal.state_path is not None:
        recorder = TraceRecorder(goal.state_path.parent)
        end = report_end_step(observation)
        refs = [*(item.reference for item in observation.evidence), *decision.completion_evidence_refs]
        for item in (*decision.parent_completions, *decision.requirement_completions):
            refs.extend(item.evidence_refs)
        value["receipts"] = {}
        for ref in sorted(set(refs)):
            match = re.fullmatch(r"step:([1-9]\d*)", ref)
            step = recorder.read_step(int(match[1])) if match and end is not None and int(match[1]) <= end else None
            value["receipts"][ref] = asdict(step) if step is not None else None
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def adjudicated_decision(packet, resolution, reason, decision=None):
    if resolution not in {"uphold", "revise", "need_evidence"} or not str(reason or "").strip():
        raise ValueError("conflict review requires resolution and a non-empty reason")
    if resolution == "uphold":
        if any(not item["overridable"] for item in packet["conflicts"]):
            raise ValueError("invalid sources/transition structure must be corrected, not overridden")
        decision = decision_from_dict(packet["original_decision"])
        decision = replace(decision, conflict_overrides=tuple(item["code"] for item in packet["conflicts"]),
                           reflection=decision.reflection + "\n冲突复核：" + reason.strip())
    elif decision is None:
        raise ValueError("revise/need_evidence requires a complete replacement Goal decision")
    if resolution == "need_evidence" and (
        decision.kind not in {"continue", "ask"} or decision.current_goal_satisfied is True
        or decision.parent_completions or decision.expansions or decision.revised_root_goal
        or decision.next_goal_id not in {None, packet["goal_id"]}
    ):
        raise ValueError("need_evidence must keep the current goal open or ask for missing information")
    return replace(decision, conflict_id=packet["conflict_id"], conflict_resolution=resolution,
                   conflict_reason=reason.strip())


def make_packet(goal, observation, decision, conflicts):
    from sn_agent.runtime.evidence_verifier import _structured_tool_result
    from sn_agent.runtime.trace import TraceRecorder
    from sn_agent.runtime.goal.evidence_lookup import report_end_step
    import re

    scope = conflict_scope(goal, observation, decision)
    packet = {"conflict_id": scope, "report_id": observation.report_id, "status": "pending",
              "goal_id": goal.handoff.active_authorization.goal_id,
              "original_decision": asdict(replace(decision, conflict_overrides=())),
              "conflicts": conflicts, "evidence": []}
    if goal.state_path is not None:
        recorder = TraceRecorder(goal.state_path.parent)
        end = report_end_step(observation)
        boundary = recorder.read_step(end) if end is not None else None
        refs = list(decision.completion_evidence_refs or tuple(item.reference for item in observation.evidence))
        for item in (*decision.parent_completions, *decision.requirement_completions):
            refs.extend(item.evidence_refs)
        refs = list(dict.fromkeys(refs))
        packet["omitted_evidence_refs"] = refs[8:]
        for ref in refs[:8]:
            match = re.fullmatch(r"step:([1-9]\d*)", ref)
            step = recorder.read_step(int(match[1])) if match and end is not None and int(match[1]) <= end else None
            if step and boundary and step.task_epoch != boundary.task_epoch:
                step = None
            if step is None:
                packet["evidence"].append({"reference": ref, "available": False})
                continue
            value = _structured_tool_result(step.environment_response)
            text = str(value.get("output", step.environment_response) if value else step.environment_response)
            text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
            packet["evidence"].append({"reference": ref, "recorded_status": step.action_status,
                "failure_category": step.failure_category, "process_status": value.get("status") if value else None,
                "program_reasons": [event.get("detail", "") for event in (step.tool_events or [])],
                "excerpt": text[:3000], "truncated": len(text) > 3000})
    return packet
