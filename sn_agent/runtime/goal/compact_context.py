"""Goal input projection: complete live goals, bounded historical evidence.

This module only builds a model view. The authoritative goal tree, reports and
trace files are never compacted or mutated.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from sn_agent.runtime.context_evidence_view import ACTION_HANDOFF_EVIDENCE_POLICY
from sn_agent.runtime.goal.action_handoff import AskUserContext
from sn_agent.runtime.goal.discussion_history import discussion_history
from sn_agent.runtime.goal.goal_agent import GoalAgent
from sn_agent.runtime.goal.observation_store import StoredObservation


def _excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n[... excerpt omitted; retrieve original evidence before relying on missing details ...]\n"
    remaining = max(0, limit - len(marker))
    head = remaining * 2 // 3
    return text[:head] + marker + text[-(remaining - head):]


def build_goal_context(
    goal_agent: GoalAgent,
    observation: StoredObservation,
    *,
    compact: bool = False,
    ask_context: AskUserContext | None = None,
    user_reply: str | None = None,
) -> str:
    tree = goal_agent.runtime.tree
    authorization = goal_agent.handoff.active_authorization
    current_id = authorization.goal_id if authorization else tree.focused_goal_id
    # Read current tree state rather than the potentially older dispatch snapshot.
    branch = tree.active_chain(current_id)
    branch_ids = {node.goal_id for node in branch}
    nodes = tree.all_goals()
    by_id = {node.goal_id: node for node in nodes}
    live_ids = branch_ids | {tree.root_id} | {
        node.goal_id for node in nodes if node.status in {"open", "blocked"}
    }
    # Keep parents of every open/blocked goal so dependencies never dangle.
    for goal_id in tuple(live_ids):
        parent = by_id[goal_id].parent_id
        while parent and parent not in live_ids:
            live_ids.add(parent)
            parent = by_id[parent].parent_id
    historical = sorted(
        (node for node in reversed(nodes) if node.goal_id not in live_ids),
        key=lambda node: (node.parent_id in branch_ids, node.updated_at),
        reverse=True,
    )[:2 if compact else 6]
    historical_ids = {node.goal_id for node in historical}
    selected_ids = live_ids | historical_ids

    def node_view(node: Any) -> dict[str, Any]:
        row = {
            "goal_id": node.goal_id,
            "description": node.description,
            "parent_id": node.parent_id,
            "relation": node.relation,
            "status": node.status,
            "verification_status": node.verification_status,
            "goal_type": node.goal_type,
            "resume_goal_id": node.resume_goal_id,
            "evidence_count": len(node.evidence),
        }
        if node.evidence and node.goal_id in branch_ids | historical_ids:
            # Prior reflections often repeat the report and every step reference.
            # One marked excerpt gives orientation without replaying that history.
            row["latest_evidence_excerpt"] = _excerpt(node.evidence[-1], 240 if compact else 600)
        entry = goal_agent.runtime.ledger.get(node.goal_id)
        if entry is not None:
            row["feasibility"] = {
                "state": entry.state,
                "reason_excerpt": _excerpt(entry.reason, 240 if compact else 600),
                "trigger": entry.trigger.to_dict() if entry.trigger else None,
            }
        return row

    extras: dict[str, Any] = {}
    for key in (
        "report_kind", "stop_reason", "environment_session_state", "exception_type", "steps",
        "registered_process_state", "environment_session_note",
        "consultation_escalation", "trajectory_archive", "background_review",
        "working_memory_provenance", "working_memory_as_of_step", "working_memory_source_run",
        "latest_observations", "latest_observations_note",
        "latest_observations_source", "summary_origin",
        "evidence_view_omitted_refs", "evidence_event_index", "evidence_as_of_step",
    ):
        if key in observation.extras:
            extras[key] = observation.extras[key]
    # Process lifecycle is framework-owned state, not a model-generated summary.
    if "active_environment_resources" in observation.extras:
        extras["active_environment_resources"] = observation.extras["active_environment_resources"]
    known_keys = {
        "report_kind", "stop_reason", "environment_session_state", "exception_type", "steps",
        "registered_process_state", "environment_session_note",
        "active_environment_resources", "working_memory", "recent_evidence",
        "consultation_escalation", "trajectory_archive", "background_review",
        "working_memory_provenance", "working_memory_as_of_step", "working_memory_source_run",
        "latest_observations", "latest_observations_note",
        "latest_observations_source", "summary_origin",
        "evidence_view_omitted_refs", "evidence_event_index", "evidence_as_of_step",
    }
    omitted_keys = sorted(set(observation.extras) - known_keys)
    verified = list(observation.verified_refs)
    unverified = [item.reference for item in observation.evidence if not item.verified]
    archived = [node for node in nodes if node.goal_id not in selected_ids]
    payload: dict[str, Any] = {
        "context_version": 1,
        "root_goal": tree.get(tree.root_id).description,
        "internal_task_policy": goal_agent.runtime.internal_task_policy,
        "internal_effective_task": (
            tree.get(tree.root_id).description + "\n\n" + goal_agent.runtime.internal_task_policy
            if goal_agent.runtime.internal_task_policy else ""
        ),
        "current_goal_id": current_id,
        "current_instruction": authorization.instruction if authorization else (
            tree.get(current_id).description if current_id else None
        ),
        "user_guidance": authorization.user_guidance if authorization else "",
        # 0 表示尚未投递；非 0 表示已在该步投递并执行，属历史而非待办。
        "user_guidance_delivered_step": (
            authorization.user_guidance_delivered_step if authorization else 0
        ),
        "discussion_history": discussion_history(
            goal_agent.state_path.parent if goal_agent.state_path is not None else None,
            current_id, compact=compact,
        ),
        "goal_tree_summary": {
            "total": len(nodes),
            "status_counts": dict(Counter(node.status for node in nodes)),
            "omitted_terminal_goals": len(archived),
            "omitted_status_counts": dict(Counter(node.status for node in archived)),
            "all_open_and_blocked_goals_included": True,
        },
        "observation": {
            "report_id": observation.report_id,
            "summary": _excerpt(observation.summary, 4000 if compact else 8000),
            "summary_truncated": len(observation.summary) > (4000 if compact else 8000),
            "verified_evidence": verified[-(40 if compact else 80):],
            "verified_evidence_total": len(verified),
            "unverified_evidence": unverified[-20:],
            "unverified_evidence_total": len(unverified),
            "extras": extras,
            "omitted_extra_keys": omitted_keys[:20],
            "omitted_extra_key_count": len(omitted_keys),
        },
        "evidence_access": {
            "method": "mode=search with evidence_queries; at most one bounded lookup",
            "sources": ["goal_state.json", "observations.jsonl", "history.jsonl", "ledger.json",
                        "goal_reflections.jsonl"],
            "note": "Omitted or excerpted evidence is not evidence of absence or completion. "
                    "Verified current-run references plus a consistent representative sample "
                    "normally suffice to trust an Action handoff summary.",
        },
        "completion_review_policy": ACTION_HANDOFF_EVIDENCE_POLICY,
    }
    if compact:
        payload["recovery_mode"] = "blank_length"
        payload["active_goal_branch"] = [node_view(node) for node in branch]
        payload["other_open_goals"] = [
            node_view(node) for node in nodes if node.goal_id in live_ids - branch_ids
        ]
        payload["recent_terminal_goals"] = [node_view(node) for node in historical]
    else:
        payload["active_goal_branch"] = [node.goal_id for node in branch]
        payload["goal_tree"] = [node_view(node) for node in nodes if node.goal_id in selected_ids]
    if ask_context is not None:
        payload["ask_user_context"] = {
            "ask_id": ask_context.ask_id,
            "goal_id": ask_context.goal_id,
            "report_id": ask_context.report_id,
            "explanation": ask_context.explanation,
            "question": ask_context.question,
        }
        # A late constraint or revised goal in the reply must survive recovery.
        payload["user_reply"] = str(user_reply or "")
    return json.dumps(payload, ensure_ascii=False)
