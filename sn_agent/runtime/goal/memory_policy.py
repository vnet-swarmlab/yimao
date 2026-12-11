"""Internal task policy text shared by the Goal and Action control planes."""

from __future__ import annotations


def effective_task_text(user_task: str, policy: str) -> str:
    """Return model-only task text without changing the displayed task."""
    task = str(user_task or "").strip()
    directive = str(policy or "").strip()
    return f"{task}\n\n{directive}" if task and directive else task or directive


def render_internal_task_policy(policy: str) -> str:
    return (
        "[INTERNAL TASK POLICY — NOT A USER-VISIBLE GOAL]\n"
        f"{str(policy or '').strip()}\n"
        "此策略贯穿所有后续 Goal 与 Action 派发；不要把它改写成目标树中的业务完成条件。\n"
        "[/INTERNAL TASK POLICY]"
    )
