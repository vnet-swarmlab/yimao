"""Tests for cache-friendly prompt construction."""

from __future__ import annotations

import datetime as datetime_module
from datetime import datetime as real_datetime
from importlib.resources import files as pkg_files
from pathlib import Path

from sn_agent.runtime.context import ContextBuilder


class _FakeDatetime(real_datetime):
    current = real_datetime(2026, 2, 24, 13, 59)

    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        return cls.current


def _make_workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    return workspace


def test_bootstrap_files_are_backed_by_templates() -> None:
    template_dir = pkg_files("sn_agent") / "templates"

    for filename in ContextBuilder.BOOTSTRAP_FILES:
        assert (template_dir / filename).is_file(), f"missing bootstrap template: {filename}"


def test_system_prompt_stays_stable_when_clock_changes(tmp_path, monkeypatch) -> None:
    """System prompt should not change just because wall clock minute changes."""
    monkeypatch.setattr(datetime_module, "datetime", _FakeDatetime)

    workspace = _make_workspace(tmp_path)
    builder = ContextBuilder(workspace)

    _FakeDatetime.current = real_datetime(2026, 2, 24, 13, 59)
    prompt1 = builder.build_system_prompt()

    _FakeDatetime.current = real_datetime(2026, 2, 24, 14, 0)
    prompt2 = builder.build_system_prompt()

    assert prompt1 == prompt2


def test_system_prompt_omits_removed_long_term_memory_contract(tmp_path) -> None:
    """system prompt 不指向已移除的长期记忆或 Dream 幽灵文件。"""
    workspace = _make_workspace(tmp_path)
    builder = ContextBuilder(workspace)

    prompt = builder.build_system_prompt()

    # 工作记忆不进入 Action 提示词。
    assert "[WORKING MEMORY]" not in prompt
    # 幽灵 Dream 文件不再被当作可读/可搜的记忆源
    assert "memory/MEMORY.md" not in prompt
    assert "Managed by Dream" not in prompt
    # 领域专用角色状态资产不得重新进入通用系统提示。
    assert "Active Character State Memories" not in prompt
    assert "character_state" + "_memory" not in prompt
    assert "M" + "UD" not in prompt


def test_tool_backed_skill_is_loaded_only_when_tool_is_registered(tmp_path) -> None:
    workspace = _make_workspace(tmp_path)
    skill_dir = workspace / "skills" / "remote_ops"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: remote_ops\n"
        "description: Operate a remote service.\n"
        'metadata: {"sn_agent":{"always":true,"requires":{"tools":["remote_action"]}}}\n'
        "---\n\n"
        "REMOTE_OPS_EXECUTABLE_BODY\n",
        encoding="utf-8",
    )

    builder = ContextBuilder(workspace, available_tools=set())
    unavailable = builder.build_turn_context("", skill_names=["remote_ops"])["content"]
    assert "REMOTE_OPS_EXECUTABLE_BODY" not in unavailable
    assert "unavailable: tool: remote_action" in str(builder.build_session_context())

    available = ContextBuilder(
        workspace,
        available_tools={"remote_action"},
    ).build_turn_context("", skill_names=["remote_ops"])["content"]
    assert "REMOTE_OPS_EXECUTABLE_BODY" in available
    assert "unavailable: tool: remote_action" not in available


def test_runtime_context_is_separate_untrusted_user_message(tmp_path) -> None:
    """Runtime metadata should be merged with the user message."""
    workspace = _make_workspace(tmp_path)
    builder = ContextBuilder(workspace)

    messages = builder.build_messages(
        history=[],
        current_message="Return exactly: OK",
        channel="cli",
        chat_id="direct",
    )

    assert messages[0]["role"] == "system"
    assert "## Current Session" not in messages[0]["content"]

    # Runtime context is now merged with user message into a single message
    assert messages[-1]["role"] == "user"
    user_content = messages[-1]["content"]
    assert isinstance(user_content, str)
    assert ContextBuilder._RUNTIME_CONTEXT_TAG in user_content
    assert "Current Time:" in user_content
    assert "Channel: cli" in user_content
    assert "Chat ID: direct" in user_content
    assert "Return exactly: OK" in user_content


def test_execution_rules_in_system_prompt(tmp_path) -> None:
    """New execution rules should appear in the system prompt."""
    workspace = _make_workspace(tmp_path)
    builder = ContextBuilder(workspace)

    prompt = builder.build_system_prompt()
    assert "Match the request" in prompt
    assert "reviews and diagnosis authorize inspection, not implementation" in prompt
    assert "tool-free response ends the turn" in prompt
    assert "Read before you write" in prompt
    assert "verify the result" in prompt


def test_root_prompt_policy_is_used_in_system_prompt(tmp_path) -> None:
    """Root prompt/ policy files should override bundled template lookup."""
    repo_root = Path(__file__).resolve().parents[2]
    assert (repo_root / "prompt" / "agent" / "platform_policy.md").is_file()

    workspace = _make_workspace(tmp_path)
    builder = ContextBuilder(workspace)

    prompt = builder.build_system_prompt()
    assert "## Platform Policy" in prompt
    assert "root `prompt/` files" not in prompt  # Agent must execute the task, not maintain its own prompt.


def test_channel_format_hint_telegram(tmp_path) -> None:
    """Telegram channel should get messaging-app format hint."""
    workspace = _make_workspace(tmp_path)
    builder = ContextBuilder(workspace)

    prompt = builder.build_system_prompt(channel="telegram")
    assert "Format Hint" in prompt
    assert "messaging app" in prompt


def test_channel_format_hint_whatsapp(tmp_path) -> None:
    """WhatsApp should get plain-text format hint."""
    workspace = _make_workspace(tmp_path)
    builder = ContextBuilder(workspace)

    prompt = builder.build_system_prompt(channel="whatsapp")
    assert "Format Hint" in prompt
    assert "plain text only" in prompt


def test_channel_format_hint_absent_for_unknown(tmp_path) -> None:
    """Unknown or None channel should not inject a format hint."""
    workspace = _make_workspace(tmp_path)
    builder = ContextBuilder(workspace)

    prompt = builder.build_system_prompt(channel=None)
    assert "Format Hint" not in prompt

    prompt2 = builder.build_system_prompt(channel="feishu")
    assert "Format Hint" not in prompt2


def test_build_messages_passes_channel_to_system_prompt(tmp_path) -> None:
    """build_messages should pass channel through to build_system_prompt."""
    workspace = _make_workspace(tmp_path)
    builder = ContextBuilder(workspace)

    messages = builder.build_messages(
        history=[], current_message="hi",
        channel="telegram", chat_id="123",
    )
    system = messages[0]["content"]
    assert "Format Hint" in system
    assert "messaging app" in system


def test_subagent_result_does_not_create_consecutive_assistant_messages(tmp_path) -> None:
    workspace = _make_workspace(tmp_path)
    builder = ContextBuilder(workspace)

    messages = builder.build_messages(
        history=[{"role": "assistant", "content": "previous result"}],
        current_message="subagent result",
        channel="cli",
        chat_id="direct",
        current_role="assistant",
    )

    for left, right in zip(messages, messages[1:]):
        assert not (left.get("role") == right.get("role") == "assistant")


def test_default_skills_are_discoverable_without_loading_their_bodies(tmp_path) -> None:
    workspace = _make_workspace(tmp_path)
    builder = ContextBuilder(workspace)

    prompt = builder.build_system_prompt()

    catalog = str(builder.build_session_context())
    assert "**memory**" not in catalog
    assert "**execution**" in catalog
    assert "<skill>" not in prompt
    assert "# Pi Task Memory" not in prompt + catalog
    assert "Reuse And Promotion Loop" not in prompt + catalog


def test_only_explicit_skills_load_into_user_context_without_rewriting_system(tmp_path) -> None:
    workspace = _make_workspace(tmp_path)
    release = tmp_path / "release"
    for idx in range(6):
        skill_dir = release / f"domain-{idx}"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            f"name: domain-{idx}\n"
            f"description: \"special workflow {idx}\"\n"
            "always: true\n"
            "---\n\n"
            f"BODY-{idx}\n",
            encoding="utf-8",
        )
    builder = ContextBuilder(workspace, additional_skill_roots=[release])
    base = builder.build_system_prompt()

    assert "BODY-0" not in base
    routed = builder.build_turn_context("use special workflow 5")
    assert routed["role"] == "user" and "BODY-" not in routed["content"]
    assert "special workflow 5" in str(builder.build_session_context())
    explicit = builder.build_turn_context("use $domain-1")["content"]
    assert "BODY-1" in explicit
    assert "BODY-5" not in explicit
    assert base == builder.build_system_prompt()
