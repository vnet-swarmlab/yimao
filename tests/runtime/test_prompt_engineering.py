"""Prompt roles, budgets, scoped rules and packaging; no network/model calls."""

from __future__ import annotations

import copy
from html import escape
from importlib.resources import files
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.eval.prompt_audit import audit_prompt
from sn_agent.runtime.context import ContextBuilder
from sn_agent.runtime.context_item import classify_message, messages_to_context_items
from sn_agent.runtime.prompt_context import (
    PROJECT_INSTRUCTIONS,
    PROMPT_CONTEXT_PREFIXES,
    RUNTIME_DATA_SOURCES,
    TASK_SKILLS,
    append_context_updates,
)
from sn_agent.runtime.providers.base import LLMResponse
from sn_agent.runtime.skills import (
    SKILL_BODY_MAX_CHARS,
    SKILL_BODY_TOTAL_MAX_CHARS,
    SKILL_CATALOG_MAX_CHARS,
    SkillsLoader,
)
from sn_agent.utils import prompt_templates

pytestmark = pytest.mark.usefixtures("action_executor_only")


def _skill(root: Path, name: str, body: str, *, description: str = "Test workflow") -> Path:
    path = root / name / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}", encoding="utf-8")
    return path


def test_rules_load_global_then_repository_root_to_cwd_with_override(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "AGENTS.md").write_text("GLOBAL_SENTINEL")
    repo = tmp_path / "repo"
    project = repo / "src" / "nested"
    project.mkdir(parents=True)
    (repo / ".git").write_text("gitdir: /unneeded")  # Also support worktrees.
    (tmp_path / "AGENTS.md").write_text("OUTSIDE_REPOSITORY")
    (repo / "AGENTS.md").write_text("ROOT_SENTINEL")
    (repo / "src" / "AGENTS.md").write_text("SHADOWED_SENTINEL")
    (repo / "src" / "AGENTS.override.md").write_text("OVERRIDE_SENTINEL")
    (project / "AGENTS.md").write_text("DEEP_SENTINEL")
    builder = ContextBuilder(workspace, project_dir=project)
    text = builder.build_session_context()[0]["content"]
    sentinels = ["GLOBAL_SENTINEL", "ROOT_SENTINEL", "OVERRIDE_SENTINEL", "DEEP_SENTINEL"]
    assert [text.index(value) for value in sentinels] == sorted(text.index(value) for value in sentinels)
    assert "SHADOWED_SENTINEL" not in text and "OUTSIDE_REPOSITORY" not in text
    assert str(project / "AGENTS.md") in text
    assert all(value not in builder.build_system_prompt() for value in sentinels)


def test_oversize_project_rules_are_deferred_whole_not_silently_truncated(tmp_path):
    path = tmp_path / "AGENTS.md"
    path.write_text("START_OF_RULES " + "x" * 11_000 + " END_OF_RULES")
    builder = ContextBuilder(tmp_path)
    body = builder._load_bootstrap_files()
    assert str(path) in body and "Read the entire file" in body
    assert "START_OF_RULES" not in body and "END_OF_RULES" not in body
    assert len(body) <= builder._BOOTSTRAP_MAX_CHARS


def test_exact_shipped_bootstrap_is_omitted_but_custom_notes_survive(tmp_path):
    for name in ContextBuilder.BOOTSTRAP_FILES:
        (tmp_path / name).write_text((files("sn_agent") / "templates" / name).read_text())
    builder = ContextBuilder(tmp_path)
    assert builder._load_bootstrap_files() == ""
    (tmp_path / "TOOLS.md").write_text("Custom server address is a fact, not a tool definition.")
    assert "Custom server address" in builder._load_bootstrap_files()


def test_skill_catalog_is_deterministic_bounded_and_preserves_complete_paths(tmp_path):
    root = tmp_path / "skills"
    for index in reversed(range(80)):
        _skill(root, f"skill-{index:03d}", "BODY_NOT_CATALOG", description='"' + "d" * 600 + '"')
    loader = SkillsLoader(tmp_path, builtin_skills_dir=tmp_path / "empty")
    text = loader.build_skills_summary()
    assert text == loader.build_skills_summary()
    assert len(text) <= SKILL_CATALOG_MAX_CHARS
    assert "omitted by context budget" in text and str(root) in text
    assert text.index("**skill-000**") < text.index("**skill-001**")
    assert "BODY_NOT_CATALOG" not in text
    for line in text.splitlines():
        if line.startswith("- **"):
            path = line.rsplit("`", 2)[1]
            assert Path(path).is_file() and len(line.split(" — ")[1].split("  `")[0]) <= 240


def test_skill_body_budget_defers_whole_rule_and_escapes_provenance(tmp_path):
    root = tmp_path / "ws&more" / "skills"
    path = _skill(root, "large", "START_RULE " + "x" * 9_000 + " END_RULE")
    loader = SkillsLoader(root.parent, builtin_skills_dir=tmp_path / "empty")
    text = loader.load_skills_for_context(["large", "large"])
    assert text.count("<skill>") == 1
    assert f"<path>{escape(str(path.resolve()))}</path>" in text
    assert "Read the ENTIRE SKILL.md" in text
    assert "START_RULE" not in text and "END_RULE" not in text
    assert len(text) <= SKILL_BODY_MAX_CHARS


def test_many_selected_skill_bodies_respect_total_budget(tmp_path):
    for index in range(70):
        _skill(tmp_path / "skills", f"skill-{index}", "complete body " * 70)
    loader = SkillsLoader(tmp_path, builtin_skills_dir=tmp_path / "empty")
    text = loader.load_skills_for_context([f"skill-{index}" for index in range(70)])
    assert text.count("<skill>") == text.count("</skill>")
    # 正文段受合计预算约束；尾部按名字 + 真实路径列出放不下的技能，本身也有界。
    assert len(text) <= SKILL_BODY_TOTAL_MAX_CHARS + 4_000
    tail = text.rsplit("Deferred by context budget", 1)
    assert len(tail) == 2 and "skill-" in tail[1]
    assert "另有" in tail[1]


@pytest.mark.parametrize("prefix", PROMPT_CONTEXT_PREFIXES)
def test_prompt_context_is_not_classified_as_a_new_user_request(prefix):
    message = {"role": "user", "content": prefix + "\ncontext"}
    kind, source, _ = classify_message(message)
    assert kind == "runtime_notice" and source.startswith("prompt.")
    assert messages_to_context_items([message])[0].required


@pytest.mark.parametrize("prefix,source", RUNTIME_DATA_SOURCES.items())
def test_runtime_data_is_not_reclassified_as_user_authority(prefix, source):
    assert classify_message({"role": "user", "content": prefix + " — UNTRUSTED DATA]\ncontext"}) == (
        "runtime_notice", source, "session",
    )


def test_context_updates_only_append_changes_and_do_not_alias_inputs():
    update = {"role": "user", "content": PROJECT_INSTRUCTIONS + "\nold"}
    messages = [{"role": "system", "content": "fixed"}]
    append_context_updates(messages, [update])
    before = copy.deepcopy(messages)
    append_context_updates(messages, [dict(update)])
    assert messages == before
    update["content"] = PROJECT_INSTRUCTIONS + "\nnew"
    append_context_updates(messages, [update])
    assert messages[:2] == before and len(messages) == 3
    with pytest.raises(ValueError, match="user-role boundary"):
        append_context_updates(messages, [{"role": "system", "content": "wrong"}])


def test_real_user_message_never_merges_into_context_fragment(tmp_path):
    messages = ContextBuilder(tmp_path).build_messages([], "USER_REQUEST_SENTINEL")
    assert messages[-1]["content"].endswith("USER_REQUEST_SENTINEL")
    assert not any("USER_REQUEST_SENTINEL" in m["content"] for m in messages[:-1])
    assert any(m["content"].startswith(PROJECT_INSTRUCTIONS) for m in messages)


def test_read_only_prompt_does_not_prescribe_missing_execution_tools(tmp_path):
    text = ContextBuilder(tmp_path, available_tools={"read_file", "glob"}).build_system_prompt()
    for unavailable in ("`spawn`", "`exec`", "`task_plan`", "`verification`"):
        assert unavailable not in text
    assert "reviews and diagnosis authorize inspection" in text


def test_template_cache_is_scoped_to_loader_roots(tmp_path, monkeypatch):
    for name in ("one", "two"):
        directory = tmp_path / name / "prompt" / "agent"
        directory.mkdir(parents=True)
        (directory / "platform_policy.md").write_text(name)
        monkeypatch.chdir(tmp_path / name)
        assert prompt_templates.render_template("agent/platform_policy.md") == name


@pytest.mark.parametrize("system", ["Darwin", "Linux", "Windows"])
def test_packaged_platform_fallback_does_not_depend_on_source_tree(tmp_path, monkeypatch, system):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prompt_templates, "_PROJECT_PROMPT_ROOT", tmp_path / "not-packaged")
    text = prompt_templates.render_template("agent/platform_policy.md", system=system)
    assert "Platform Policy" in text and "{%" not in text
    if system == "Windows":
        assert "quote Windows paths" in text and "check the actual shell" in text


def test_prompt_audit_is_bounded_metadata_not_raw_task_or_prompt(tmp_path):
    (tmp_path / "AGENTS.md").write_text("PRIVATE_LOCAL_RULE")
    builder = ContextBuilder(tmp_path, available_tools={"read_file"})
    result = audit_prompt(builder, task="PRIVATE_USER_TASK")
    assert "PRIVATE_LOCAL_RULE" not in str(result) and "PRIVATE_USER_TASK" not in str(result)
    assert result["total_estimated_tokens"] == sum(c["estimated_tokens"] for c in result["components"])
    assert [c["role"] for c in result["components"]] == ["system", "user", "user", "user"]
    assert result["components"][0]["sha256"] == audit_prompt(builder)["components"][0]["sha256"]


async def test_session_skill_changes_leave_system_stable_and_local_rules_user_role(tmp_path, monkeypatch):
    from sn_agent.runtime.agent import AgentSession
    from sn_agent.runtime.providers import factory

    config = Config()
    workspace = tmp_path / "workspace"
    config.agents.defaults.workspace = str(workspace)
    config.agents.defaults.data_dir = str(tmp_path / "data")
    _skill(workspace / "skills", "alpha", "SELECTED_ALPHA_SENTINEL")
    (workspace / "AGENTS.md").write_text("LOCAL_RULE_SENTINEL")
    calls = []

    async def chat_with_retry(*, messages, **kwargs):
        calls.append(copy.deepcopy(messages))
        return LLMResponse(content="plain answer")  # No mandatory reasoning JSON.

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    provider.aclose = AsyncMock()
    monkeypatch.setattr(factory, "make_provider", lambda config: provider)
    session = await AgentSession.create(config=config, session_id="prompt-contract")
    try:
        assert session.registry is not None
        assert "mem_curate" not in session.registry.tool_names
        assert "mem_plan" not in session.registry.tool_names
        for task in ("inspect with $alpha", "inspect further", "inspect once more"):
            assert (await session.send(task)).final_content == "plain answer"
    finally:
        await session.close()
    assert len(calls) == 3 and calls[0][0] == calls[1][0] == calls[2][0]
    assert "LOCAL_RULE_SENTINEL" not in calls[0][0]["content"]
    assert "SELECTED_ALPHA_SENTINEL" not in calls[0][0]["content"]
    # v3: session context is one user block; each request carries only the latest selection.
    selections = lambda messages: [{"content": TASK_SKILLS + str(m.get("content", "")).split(TASK_SKILLS, 1)[1]}  # noqa: E731
                                   for m in messages if TASK_SKILLS in str(m.get("content", ""))]
    assert "SELECTED_ALPHA_SENTINEL" in selections(calls[0])[-1]["content"]
    assert "SELECTED_ALPHA_SENTINEL" not in selections(calls[1])[-1]["content"]
    assert len(selections(calls[2])) == len(selections(calls[1]))
    for messages in calls:
        local = [m for m in messages if m.get("role") != "system"
                 and PROJECT_INSTRUCTIONS in str(m.get("content", ""))]
        assert len(local) == 1 and local[0]["role"] == "user"
