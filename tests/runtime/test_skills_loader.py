"""Tests for sn_agent.runtime.skills.SkillsLoader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sn_agent.runtime.skills import SKILL_BODY_MAX_CHARS, SkillsLoader


def _write_skill(
    base: Path,
    name: str,
    *,
    metadata_json: dict | None = None,
    body: str = "# Skill\n",
) -> Path:
    """Create ``base / name / SKILL.md`` with optional sn_agent metadata JSON."""
    skill_dir = base / name
    skill_dir.mkdir(parents=True)
    lines = ["---"]
    if metadata_json is not None:
        payload = json.dumps({"sn_agent": metadata_json}, separators=(",", ":"))
        lines.append(f'metadata: {payload}')
    lines.extend(["---", "", body])
    path = skill_dir / "SKILL.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_list_skills_empty_when_skills_dir_missing(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    assert loader.list_skills(filter_unavailable=False) == []


def test_list_skills_empty_when_skills_dir_exists_but_empty(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    (workspace / "skills").mkdir(parents=True)
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    assert loader.list_skills(filter_unavailable=False) == []


def test_list_skills_workspace_entry_shape_and_source(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    skills_root = workspace / "skills"
    skills_root.mkdir(parents=True)
    skill_path = _write_skill(skills_root, "alpha", body="# Alpha")
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    entries = loader.list_skills(filter_unavailable=False)
    assert entries == [
        {"name": "alpha", "path": str(skill_path), "source": "workspace"},
    ]


def test_list_skills_skips_non_directories_and_missing_skill_md(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    skills_root = workspace / "skills"
    skills_root.mkdir(parents=True)
    (skills_root / "not_a_dir.txt").write_text("x", encoding="utf-8")
    (skills_root / "no_skill_md").mkdir()
    ok_path = _write_skill(skills_root, "ok", body="# Ok")
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    entries = loader.list_skills(filter_unavailable=False)
    names = {entry["name"] for entry in entries}
    assert names == {"ok"}
    assert entries[0]["path"] == str(ok_path)


def test_list_skills_workspace_shadows_builtin_same_name(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    ws_skills = workspace / "skills"
    ws_skills.mkdir(parents=True)
    ws_path = _write_skill(ws_skills, "dup", body="# Workspace wins")

    builtin = tmp_path / "builtin"
    _write_skill(builtin, "dup", body="# Builtin")

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    entries = loader.list_skills(filter_unavailable=False)
    assert len(entries) == 1
    assert entries[0]["source"] == "workspace"
    assert entries[0]["path"] == str(ws_path)


def test_list_skills_merges_workspace_and_builtin(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    ws_skills = workspace / "skills"
    ws_skills.mkdir(parents=True)
    ws_path = _write_skill(ws_skills, "ws_only", body="# W")
    builtin = tmp_path / "builtin"
    bi_path = _write_skill(builtin, "bi_only", body="# B")

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    entries = sorted(loader.list_skills(filter_unavailable=False), key=lambda item: item["name"])
    assert entries == [
        {"name": "bi_only", "path": str(bi_path), "source": "builtin"},
        {"name": "ws_only", "path": str(ws_path), "source": "workspace"},
    ]


def test_list_skills_builtin_omitted_when_dir_missing(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    ws_skills = workspace / "skills"
    ws_skills.mkdir(parents=True)
    ws_path = _write_skill(ws_skills, "solo", body="# S")
    missing_builtin = tmp_path / "no_such_builtin"

    loader = SkillsLoader(workspace, builtin_skills_dir=missing_builtin)
    entries = loader.list_skills(filter_unavailable=False)
    assert entries == [{"name": "solo", "path": str(ws_path), "source": "workspace"}]


def test_list_skills_filter_unavailable_excludes_unmet_bin_requirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    skills_root = workspace / "skills"
    skills_root.mkdir(parents=True)
    _write_skill(
        skills_root,
        "needs_bin",
        metadata_json={"requires": {"bins": ["sn_agent_test_fake_binary"]}},
    )
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    def fake_which(cmd: str) -> str | None:
        if cmd == "sn_agent_test_fake_binary":
            return None
        return "/usr/bin/true"

    monkeypatch.setattr("sn_agent.runtime.skills.shutil.which", fake_which)

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    assert loader.list_skills(filter_unavailable=True) == []


def test_list_skills_filter_unavailable_includes_when_bin_requirement_met(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    skills_root = workspace / "skills"
    skills_root.mkdir(parents=True)
    skill_path = _write_skill(
        skills_root,
        "has_bin",
        metadata_json={"requires": {"bins": ["sn_agent_test_fake_binary"]}},
    )
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    def fake_which(cmd: str) -> str | None:
        if cmd == "sn_agent_test_fake_binary":
            return "/fake/sn_agent_test_fake_binary"
        return None

    monkeypatch.setattr("sn_agent.runtime.skills.shutil.which", fake_which)

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    entries = loader.list_skills(filter_unavailable=True)
    assert entries == [
        {"name": "has_bin", "path": str(skill_path), "source": "workspace"},
    ]


def test_list_skills_filter_unavailable_false_keeps_unmet_requirements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    skills_root = workspace / "skills"
    skills_root.mkdir(parents=True)
    skill_path = _write_skill(
        skills_root,
        "blocked",
        metadata_json={"requires": {"bins": ["sn_agent_test_fake_binary"]}},
    )
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    monkeypatch.setattr("sn_agent.runtime.skills.shutil.which", lambda _cmd: None)

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    entries = loader.list_skills(filter_unavailable=False)
    assert entries == [
        {"name": "blocked", "path": str(skill_path), "source": "workspace"},
    ]


def test_tool_requirement_needs_registered_runtime_tool(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    skills_root = workspace / "skills"
    skills_root.mkdir(parents=True)
    skill_path = _write_skill(
        skills_root,
        "needs_tool",
        metadata_json={"requires": {"tools": ["remote_action"]}},
    )
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    assert loader.list_skills(filter_unavailable=True) == []
    assert loader.list_skills(filter_unavailable=True, available_tools=set()) == []
    assert loader.list_skills(
        filter_unavailable=True,
        available_tools={"remote_action"},
    ) == [{"name": "needs_tool", "path": str(skill_path), "source": "workspace"}]
    assert "unavailable: tool: remote_action" in loader.build_skills_summary(
        available_tools=set(),
    )


def test_list_skills_filter_unavailable_excludes_unmet_env_requirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    skills_root = workspace / "skills"
    skills_root.mkdir(parents=True)
    _write_skill(
        skills_root,
        "needs_env",
        metadata_json={"requires": {"env": ["SN_AGENT_SKILLS_TEST_ENV_VAR"]}},
    )
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    monkeypatch.delenv("SN_AGENT_SKILLS_TEST_ENV_VAR", raising=False)

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    assert loader.list_skills(filter_unavailable=True) == []


def test_list_skills_openclaw_metadata_parsed_for_requirements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    skills_root = workspace / "skills"
    skills_root.mkdir(parents=True)
    skill_dir = skills_root / "openclaw_skill"
    skill_dir.mkdir(parents=True)
    skill_path = skill_dir / "SKILL.md"
    oc_payload = json.dumps({"openclaw": {"requires": {"bins": ["sn_agent_oc_bin"]}}}, separators=(",", ":"))
    skill_path.write_text(
        "\n".join(["---", f"metadata: {oc_payload}", "---", "", "# OC"]),
        encoding="utf-8",
    )
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    monkeypatch.setattr("sn_agent.runtime.skills.shutil.which", lambda _cmd: None)

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    assert loader.list_skills(filter_unavailable=True) == []

    monkeypatch.setattr(
        "sn_agent.runtime.skills.shutil.which",
        lambda cmd: "/x" if cmd == "sn_agent_oc_bin" else None,
    )
    entries = loader.list_skills(filter_unavailable=True)
    assert entries == [
        {"name": "openclaw_skill", "path": str(skill_path), "source": "workspace"},
    ]


def test_disabled_skills_excluded_from_list(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    ws_skills = workspace / "skills"
    ws_skills.mkdir(parents=True)
    _write_skill(ws_skills, "alpha", body="# Alpha")
    beta_path = _write_skill(ws_skills, "beta", body="# Beta")
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin, disabled_skills={"alpha"})
    entries = loader.list_skills(filter_unavailable=False)
    assert len(entries) == 1
    assert entries[0]["name"] == "beta"
    assert entries[0]["path"] == str(beta_path)


def test_disabled_skills_empty_set_no_effect(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    ws_skills = workspace / "skills"
    ws_skills.mkdir(parents=True)
    _write_skill(ws_skills, "alpha", body="# Alpha")
    _write_skill(ws_skills, "beta", body="# Beta")
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin, disabled_skills=set())
    entries = loader.list_skills(filter_unavailable=False)
    assert len(entries) == 2


def test_disabled_skills_excluded_from_build_skills_summary(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    ws_skills = workspace / "skills"
    ws_skills.mkdir(parents=True)
    _write_skill(ws_skills, "alpha", body="# Alpha")
    _write_skill(ws_skills, "beta", body="# Beta")
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin, disabled_skills={"alpha"})
    summary = loader.build_skills_summary()
    assert "alpha" not in summary
    assert "beta" in summary


def test_disabled_skills_excluded_from_get_always_skills(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    ws_skills = workspace / "skills"
    ws_skills.mkdir(parents=True)
    _write_skill(ws_skills, "alpha", metadata_json={"always": True}, body="# Alpha")
    _write_skill(ws_skills, "beta", metadata_json={"always": True}, body="# Beta")
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin, disabled_skills={"alpha"})
    always = loader.get_always_skills()
    assert "alpha" not in always
    assert "beta" in always


def test_build_skills_summary_folded_description(tmp_path: Path) -> None:
    """description: > (YAML folded scalar) should be parsed correctly."""
    workspace = tmp_path / "ws"
    ws_skills = workspace / "skills"
    ws_skills.mkdir(parents=True)
    skill_dir = ws_skills / "pdf"
    skill_dir.mkdir(parents=True)
    skill_path = skill_dir / "SKILL.md"
    skill_path.write_text(
        "---\n"
        "name: pdf\n"
        "description: >\n"
        "  Use this skill when visual quality and design identity matter for a PDF.\n"
        "  CREATE (generate from scratch): \"make a PDF\".\n"
        "---\n\n# PDF Skill\n",
        encoding="utf-8",
    )
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    summary = loader.build_skills_summary()
    assert "pdf" in summary
    assert "visual quality" in summary


def test_build_skills_summary_literal_description(tmp_path: Path) -> None:
    """description: | (YAML literal scalar) should be parsed correctly."""
    workspace = tmp_path / "ws"
    ws_skills = workspace / "skills"
    ws_skills.mkdir(parents=True)
    skill_dir = ws_skills / "multi"
    skill_dir.mkdir(parents=True)
    skill_path = skill_dir / "SKILL.md"
    skill_path.write_text(
        "---\n"
        "name: multi\n"
        "description: |\n"
        "  Line one of description.\n"
        "  Line two of description.\n"
        "---\n\n# Multi\n",
        encoding="utf-8",
    )
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    meta = loader.get_skill_metadata("multi")
    assert meta is not None
    desc = meta.get("description")
    assert isinstance(desc, str)
    assert "Line one" in desc
    assert "Line two" in desc


def test_get_skill_metadata_handles_yaml_types(tmp_path: Path) -> None:
    """yaml.safe_load returns native types; always should be True, not 'true'."""
    workspace = tmp_path / "ws"
    ws_skills = workspace / "skills"
    ws_skills.mkdir(parents=True)
    skill_dir = ws_skills / "typed"
    skill_dir.mkdir(parents=True)
    payload = json.dumps({"sn_agent": {"requires": {"bins": ["gh"]}, "always": True}}, separators=(",", ":"))
    skill_path = skill_dir / "SKILL.md"
    skill_path.write_text(
        "---\n"
        "name: typed\n"
        f"metadata: {payload}\n"
        "always: true\n"
        "---\n\n# Typed\n",
        encoding="utf-8",
    )
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    meta = loader.get_skill_metadata("typed")
    assert meta is not None
    # YAML parsed 'true' to Python True
    assert meta.get("always") is True
    # metadata is a parsed dict, not a JSON string
    assert isinstance(meta.get("metadata"), dict)


def test_load_skills_for_context_includes_file_path(tmp_path: Path) -> None:
    """完整加载的 skill 头部标注真实路径（模型更新 skill 时不必猜路径）。"""
    workspace = tmp_path / "ws"
    skills_root = workspace / "skills"
    skills_root.mkdir(parents=True)
    skill_path = _write_skill(skills_root, "alpha", body="# Alpha 正文")
    builtin = tmp_path / "builtin"
    builtin.mkdir()

    loader = SkillsLoader(workspace, builtin_skills_dir=builtin)
    rendered = loader.load_skills_for_context(["alpha"])
    assert "<name>alpha</name>" in rendered
    assert f"<path>{skill_path.resolve()}</path>" in rendered
    assert "# Alpha 正文" in rendered


def test_find_skill_path_priority_and_missing(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    (workspace / "skills").mkdir(parents=True)
    ws_path = _write_skill(workspace / "skills", "dup", body="ws 版")
    extra = tmp_path / "extra"
    _write_skill(extra, "dup", body="extra 版")
    _write_skill(extra, "only-extra", body="仅 extra")

    loader = SkillsLoader(workspace, additional_skill_roots=[extra])
    assert loader.find_skill_path("dup") == ws_path          # workspace 优先
    assert loader.find_skill_path("only-extra") == extra / "only-extra" / "SKILL.md"
    assert loader.find_skill_path("missing") is None


def test_a_skill_without_declared_triggers_is_never_auto_selected(tmp_path: Path) -> None:
    """没有触发词就不进上下文——不从名字或描述做词法猜测。"""
    _write_skill(tmp_path / "skills", "database", body="DO NOT AUTOLOAD")
    loader = SkillsLoader(tmp_path, builtin_skills_dir=tmp_path / "empty")
    assert loader.triggered_skills("paint a waterfall") == []
    assert loader.triggered_skills("database") == []
    assert loader.explicit_skills("use $database") == ["database"]


@pytest.mark.parametrize("sidecar", [False, True])
def test_explicit_only_policy_respects_dependencies_and_disabled_skills(tmp_path, sidecar):
    path = _write_skill(
        tmp_path / "skills", "deploy",
        metadata_json={
            "always": True,
            "triggers": ["deploy"],
            "requires": {"tools": ["deploy_tool"]},
        },
    )
    policy = "policy:\n  allow_implicit_invocation: false\n"
    if sidecar:
        (path.parent / "agents").mkdir()
        (path.parent / "agents" / "openai.yaml").write_text(policy)
    else:
        path.write_text(path.read_text().replace("---\n", "---\n" + policy, 1))
    loader = SkillsLoader(tmp_path, builtin_skills_dir=tmp_path / "empty")
    available = {"deploy_tool"}
    # allow_implicit_invocation: false 同时关掉触发词与 always 两条隐式通道。
    assert loader.triggered_skills("deploy", available_tools=available) == []
    assert loader.get_always_skills(available_tools=available) == []
    assert loader.explicit_skills("use $deploy twice $deploy", available_tools=available) == ["deploy"]
    assert loader.explicit_skills("use $deploy", available_tools=set()) == []
    assert "explicit only: $deploy" in loader.build_skills_summary(available_tools=available)
    loader.disabled_skills.add("deploy")
    assert loader.explicit_skills("use $deploy", available_tools=available) == []


def test_explicit_skill_names_cannot_escape_catalog(tmp_path):
    loader = SkillsLoader(tmp_path, builtin_skills_dir=tmp_path / "empty")
    assert loader.explicit_skills("use $missing or $../outside") == []
    assert loader.find_skill_path("../outside") is None
    assert loader.find_skill_path("/tmp/outside") is None


def test_skill_bodies_do_not_depend_on_selection_order(tmp_path):
    """两个技能都放得下时，注入结果不该随顺序改变。

    单个上限与合计上限共用一个数时，第二个技能的正文会被第一个挤掉，
    而排在它后面的小技能反而进得去——同一次显式选择的结果取决于顺序。
    """
    workspace = tmp_path / "ws"
    skills = workspace / "skills"
    _write_skill(skills, "big", body="x" * 5_000)
    _write_skill(skills, "small", body="x" * 1_000)
    loader = SkillsLoader(workspace=workspace)

    forward = loader.load_skills_for_context(["big", "small"])
    reverse = loader.load_skills_for_context(["small", "big"])

    assert "Body not injected" not in forward
    assert "Body not injected" not in reverse
    assert forward.count("<skill>") == reverse.count("<skill>") == 2


def test_oversized_skill_degrades_to_a_readable_pointer(tmp_path):
    workspace = tmp_path / "ws"
    _write_skill(workspace / "skills", "huge", body="x" * (SKILL_BODY_MAX_CHARS + 1_000))
    loader = SkillsLoader(workspace=workspace)

    rendered = loader.load_skills_for_context(["huge"])

    assert "Body not injected" in rendered
    assert "<name>huge</name>" in rendered
    # 降级必须保留真实路径，否则显式请求等于没请求。
    assert str((workspace / "skills" / "huge" / "SKILL.md").resolve()) in rendered
    assert "x" * 1_000 not in rendered


def test_every_selected_skill_stays_visible_past_the_total_budget(tmp_path):
    workspace = tmp_path / "ws"
    skills = workspace / "skills"
    names = [f"s{index}" for index in range(6)]
    for name in names:
        _write_skill(skills, name, body="x" * (SKILL_BODY_MAX_CHARS - 500))
    loader = SkillsLoader(workspace=workspace)

    rendered = loader.load_skills_for_context(names)

    # 超出合计预算的技能退到尾表，但名字和真实路径不会从上下文里消失——
    # 显式请求过的技能必须仍然可寻址。
    for name in names:
        assert f"<name>{name}</name>" in rendered or f"- {name}: " in rendered
        assert str((skills / name / "SKILL.md").resolve()) in rendered
    assert "Deferred by context budget" in rendered


def test_declared_triggers_select_a_skill_without_a_dollar_mention(tmp_path):
    """自声明触发词与 $name 同权：显式，但不要求用户写出技能全名。"""
    workspace = tmp_path / "ws"
    _write_skill(
        workspace / "skills",
        "yhmud",
        metadata_json={"triggers": ["YHMUD", "炎黄群侠传", "还魂"]},
        body="MECHANICS",
    )
    _write_skill(workspace / "skills", "unrelated", body="OTHER")
    loader = SkillsLoader(workspace, builtin_skills_dir=tmp_path / "empty")

    assert loader.triggered_skills("帮我在 yhmud 里跑循环") == ["yhmud"]
    assert loader.triggered_skills("死了，怎么还魂") == ["yhmud"]
    # 大小写不敏感，且不从描述做词法猜测——无触发词的技能永远不会被拉进来。
    assert loader.triggered_skills("帮我写个脚本批量重命名文件") == []
    assert loader.triggered_skills("unrelated 的用法") == []


def test_triggers_respect_availability_and_implicit_policy(tmp_path):
    workspace = tmp_path / "ws"
    _write_skill(
        workspace / "skills",
        "gated",
        metadata_json={"triggers": ["deploy"], "requires": {"tools": ["absent"]}},
        body="BODY",
    )
    loader = SkillsLoader(workspace, builtin_skills_dir=tmp_path / "empty")

    assert loader.triggered_skills("deploy now", available_tools=set()) == []
    assert loader.triggered_skills("deploy now", available_tools={"absent"}) == ["gated"]


def test_malformed_triggers_never_raise_or_match(tmp_path):
    workspace = tmp_path / "ws"
    skills = workspace / "skills"
    _write_skill(skills, "listy", metadata_json={"triggers": "not-a-list"}, body="B")
    _write_skill(skills, "blanky", metadata_json={"triggers": ["", "   ", 7]}, body="B")
    loader = SkillsLoader(workspace, builtin_skills_dir=tmp_path / "empty")

    assert loader.triggered_skills("not-a-list") == []
    assert loader.triggered_skills("anything at all") == []
