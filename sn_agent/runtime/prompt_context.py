"""Model-visible context boundaries, shared by assembly and compaction.

These user-role fragments supply context, not new user requests or system policy.
Updates are appended only when content changes; the raw history stays intact.
"""

from typing import Any

PROJECT_INSTRUCTIONS = "[PROJECT INSTRUCTIONS]"
SKILL_CATALOG = "[SKILL CATALOG]"
TASK_SKILLS = "[TASK SKILLS]"
PROMPT_CONTEXT_PREFIXES = (PROJECT_INSTRUCTIONS, SKILL_CATALOG, TASK_SKILLS)
RUNTIME_DATA_SOURCES = {
    "[RUNTIME RESUME DATA": "runtime.resume_brief",
    "[CAPABILITY ASSET DATA": "runtime.asset_inventory",
}


def context_prefix(message: dict[str, Any]) -> str | None:
    content = message.get("content")
    if message.get("role") == "user" and isinstance(content, str):
        return next((prefix for prefix in PROMPT_CONTEXT_PREFIXES if content.startswith(prefix)), None)
    return None


def append_context_updates(
    messages: list[dict[str, Any]], updates: list[dict[str, Any]],
) -> None:
    for update in updates:
        prefix = context_prefix(update)
        if prefix is None:
            raise ValueError("Prompt context update must have a recognized user-role boundary")
        previous = next((item for item in reversed(messages) if context_prefix(item) == prefix), None)
        if previous != update:
            messages.append(dict(update))
