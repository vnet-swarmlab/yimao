"""Read-only, lightweight Goal context for the rolling trajectory observer.

Formal review keeps its existing context. This projection does not summarize
with another model or mutate the goal tree, memory, or discussion journal.
"""

from __future__ import annotations

import re
from typing import Any

from sn_agent.runtime.context_evidence_view import CONTROL_VIEW_POLICY, EVIDENCE_POLICY, claim_view
from sn_agent.runtime.goal.discussion_history import discussion_history
from sn_agent.utils.redaction import redact_tree


def _excerpt(value: Any, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    marker = "\n[摘录省略；缺失内容不代表不存在]\n"
    remaining = limit - len(marker)
    head = remaining * 2 // 3
    return text[:head] + marker + text[-(remaining - head):]


def build_observer_context(
    goal_agent: Any,
    memory: str | None = None,
    *,
    recent_issue_fingerprints: tuple[str, ...] = (),
    mentioned: str = "",
) -> dict[str, Any]:
    """Build Goal's live observation without Action-authored working memory.

    ``memory`` remains an ignored compatibility argument for callers restoring
    older runs. Current Goal/Action collaboration uses the trajectory and the
    durable discussion journal as its shared state. ``mentioned`` is likewise ignored: the
    observer no longer reads ledger facts directly; the caller adds the pinned/candidate facts (ledger_pins).
    """
    tree = goal_agent.runtime.tree
    task = goal_agent.handoff.active_authorization
    current = tree.get(task.goal_id)
    ancestors = tree.active_chain(current.goal_id)[:-1]

    def node_view(node: Any) -> dict[str, Any]:
        # The root holds the user's full task text, which can contain every
        # future requirement.  A rolling observer must reason only over the
        # active branch, so expose a stable label rather than that full text.
        description = (
            "用户根任务（完整任务清单由程序维护，未在此展开）"
            if node.goal_id == tree.root_id else node.description
        )
        return {
            "goal_id": node.goal_id, "description": description,
            "status": node.status, "parent_id": node.parent_id,
            "relation": node.relation, "resume_goal_id": node.resume_goal_id,
        }

    history = discussion_history(
        goal_agent.state_path.parent if goal_agent.state_path else None,
        current.goal_id, compact=True,
    )
    exchanges = history["recent_exchanges"]
    latest_action_feedback = next((
        _excerpt(row.get("action_message"), 400)
        for row in reversed(exchanges) if row.get("action_message")
    ), "")
    latest_goal_advisory = next((
        _excerpt(row.get("goal_reply"), 500)
        for row in reversed(exchanges) if row.get("goal_reply")
    ), "")
    if not latest_goal_advisory and task.goal_advisory:
        latest_goal_advisory = _excerpt(claim_view(task.goal_advisory), 500)
    data: dict[str, Any] = {
        "context_kind": "trajectory_observation",
        "evidence_policy": EVIDENCE_POLICY + CONTROL_VIEW_POLICY,
        "ancestor_goals": [node_view(node) for node in ancestors],
        "current_goal": node_view(current),
        "strategy_history": {
            "latest_action_feedback": latest_action_feedback,
            "latest_goal_advisory": latest_goal_advisory,
            "recent_issue_fingerprints": [
                value for value in recent_issue_fingerprints if value
            ],
        },
        "context_note": "仅含当前分支、最近回执和一条最近策略提醒；其他分支、完整讨论、"
                        "记忆策略及交流控制状态由程序维护，未在此展开。"
                        "建议不等于执行结果，以较新的真实回执为准。",
    }
    if task.instruction != current.description:
        data["current_instruction"] = task.instruction
    for field in ("user_guidance", "goal_failure_notice"):
        if value := getattr(task, field, ""):
            data[field] = value
    # 引导已投递就标注出来：它是一次性转向，不是待办。不标注的话 Goal 会把一条
    # 早已执行完的指令继续当成「用户还要求着」，与当前目标互相拉扯。
    if data.get("user_guidance") and getattr(task, "user_guidance_delivered_step", 0):
        data["user_guidance_delivered_step"] = task.user_guidance_delivered_step
        data["user_guidance_note"] = (
            "该引导已在上述步号投递给 Action 并已执行，属历史；不要作为待办重复下发。"
        )
    # Keep the explicitly referenced requirement's exact acceptance wording,
    # not the entire root-level completion/evidence ledger.
    requirements = goal_agent.runtime.requirements
    scope = "\n".join([task.instruction, current.description] + [
        node.description for node in ancestors if node.goal_id != tree.root_id
    ])
    selected = [item for item in requirements.items if re.search(
        rf"(?<![A-Za-z0-9_-]){re.escape(item.requirement_id)}(?![A-Za-z0-9_-])", scope,
    )]
    data["task_requirements"] = {
        "current_branch_items": [{
            "requirement_id": item.requirement_id, "description": item.description,
            "accepted": bool(item.evidence_refs),
        } for item in selected],
        "omitted_items": len(requirements.items) - len(selected),
    }
    return redact_tree(data)
