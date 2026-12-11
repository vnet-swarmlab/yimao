"""Paths discovered in a separate script home must round-trip through tools."""

import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from sn_agent.runtime.asset_brief import build_script_inventory
from sn_agent.tools.implementations.filesystem import EditFileTool, ListDirTool, ReadFileTool
from sn_agent.tools.implementations.search import GlobTool, GrepTool
from sn_agent.tools.implementations.shell import ExecTool
from sn_agent.tools.implementations.skill import SkillTool


@pytest.fixture
def roots(tmp_path):
    project = tmp_path / "project"
    workspace = tmp_path / "script home 中文"
    for root, marker in ((project, "project_script"), (workspace, "workspace_script")):
        (root / "scripts").mkdir(parents=True)
        (root / "scripts" / "probe.py").write_text(f"# discovery_marker\nprint('{marker}')\n")
    return project, workspace


@pytest.mark.asyncio
async def test_inventory_paths_are_absolute_and_directly_readable(roots):
    project, workspace = roots
    inventory = build_script_inventory(workspace, project_dir=project)
    reader = ReadFileTool(workspace=project)
    paths = [line.removeprefix("  - ").split("：", 1)[0]
             for line in inventory.splitlines() if line.startswith("  - ")]
    assert set(paths) == {str(root / "scripts" / "probe.py") for root in roots}
    for path in paths:
        assert Path(path).is_absolute()
        assert "discovery_marker" in await reader.execute(path)


def test_inventory_normalizes_relative_roots_and_skill_locations(roots, tmp_path, monkeypatch):
    project, workspace = roots
    skill = tmp_path / "skills" / "probe" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: probe\n---\n")
    monkeypatch.chdir(tmp_path)
    inventory = build_script_inventory(
        Path(workspace.name), project_dir=Path(project.name), skills_root=Path("skills"),
    )
    assert str(workspace / "scripts" / "probe.py") in inventory
    assert str(project / "scripts" / "probe.py") in inventory
    assert str(skill) in inventory


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_type,pattern", [(GlobTool, "*.py"), (GrepTool, "discovery_marker")])
@pytest.mark.parametrize("search_project", [False, True])
async def test_search_paths_read_the_same_file_even_with_duplicate_names(roots, tool_type, pattern, search_project):
    project, workspace = roots
    root = project if search_project else workspace
    tool = tool_type(workspace=project)
    path = await tool.execute(pattern=pattern, path=str(root / "scripts"))
    expected = "scripts/probe.py" if search_project else str(workspace / "scripts" / "probe.py")
    assert path == expected
    content = await ReadFileTool(workspace=project).execute(path)
    assert ("project_script" if search_project else "workspace_script") in content
    assert ("workspace_script" if search_project else "project_script") not in content


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["files_with_matches", "content", "count"])
async def test_grep_external_file_modes_keep_absolute_path(roots, mode):
    project, workspace = roots
    path = workspace / "scripts" / "probe.py"
    result = await GrepTool(workspace=project).execute(
        "discovery_marker", path=str(path), output_mode=mode,
    )
    assert str(path) in result


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_type", [GlobTool, GrepTool])
async def test_tools_without_explicit_base_still_return_readable_paths(roots, tool_type, monkeypatch):
    project, workspace = roots
    monkeypatch.chdir(project)
    pattern = "*.py" if tool_type is GlobTool else "discovery_marker"
    path = await tool_type().execute(pattern, path=str(workspace / "scripts"))
    assert path == str(workspace / "scripts" / "probe.py")
    assert "workspace_script" in await ReadFileTool().execute(path)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_type", [ReadFileTool, EditFileTool, ListDirTool, GlobTool, GrepTool])
async def test_missing_path_error_reports_input_resolved_path_and_base(roots, tool_type):
    project, _ = roots
    tool = tool_type(workspace=project)
    kwargs = {"path": "scripts/missing"}
    if tool_type in (GlobTool, GrepTool):
        kwargs["pattern"] = "needle"
    if tool_type is EditFileTool:
        kwargs.update(old_text="old", new_text="new")
    error = await tool.execute(**kwargs)
    assert error.startswith("Error:")
    assert "scripts/missing" in error
    assert f"Resolved path: {project / 'scripts/missing'}" in error
    assert f"Relative path base: {project}" in error


@pytest.mark.asyncio
async def test_relative_read_never_falls_back_to_script_home(roots):
    project, workspace = roots
    (workspace / "scripts" / "workspace_only.py").write_text("# workspace_only\n")
    reader = ReadFileTool(workspace=project, extra_allowed_dirs=[workspace])
    error = await reader.execute("scripts/workspace_only.py")
    assert error.startswith("Error: File not found")
    assert str(project / "scripts" / "workspace_only.py") in error
    assert "workspace_only" in await reader.execute(str(workspace / "scripts" / "workspace_only.py"))


def test_promote_uses_project_relative_paths_and_explicit_asset_paths(roots, tmp_path):
    project, workspace = roots
    tool = SkillTool(tmp_path / "skills", workspace=workspace, project_dir=project)
    assert tool._resolve_script("scripts/probe.py") == project / "scripts" / "probe.py"
    assert tool._resolve_script(str(workspace / "scripts" / "probe.py")) == workspace / "scripts" / "probe.py"
    (workspace / "scripts" / "workspace_only.py").write_text("# workspace_only\n")
    assert tool._resolve_script("scripts/workspace_only.py") is None


def test_inventory_budget_never_slices_a_path(roots):
    project, workspace = roots
    script = workspace / "scripts" / "probe.py"
    full = build_script_inventory(workspace, project_dir=project)
    limit = full.index(str(script)) + len(str(script)) // 2
    inventory = build_script_inventory(workspace, project_dir=project, max_chars=limit)
    assert len(inventory) <= limit
    assert inventory.endswith("[/CAPABILITY ASSET DATA]")
    for line in inventory.splitlines():
        if line.startswith("  - "):
            assert Path(line.removeprefix("  - ").split("：", 1)[0]).is_file()


@pytest.mark.asyncio
async def test_discovered_script_executes_from_project_cwd_without_path_rewriting(roots):
    project, workspace = roots
    path = await GlobTool(workspace=project).execute("*.py", path=str(workspace / "scripts"))
    command = (subprocess.list2cmdline([sys.executable, path]) if sys.platform == "win32"
               else shlex.join([sys.executable, path]))
    tool = ExecTool(working_dir=str(project), extra_allowed_dirs=[str(workspace)])
    try:
        result = await tool.execute(command=command)
        assert result["exit_code"] == 0
        assert result["output"].strip() == "workspace_script"
    finally:
        await tool.aclose()


@pytest.mark.asyncio
async def test_project_symlink_does_not_change_search_path_base(roots, tmp_path):
    project, _ = roots
    alias = tmp_path / "project-link"
    try:
        alias.symlink_to(project, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks unavailable")
    path = await GlobTool(workspace=alias).execute("*.py", path="scripts")
    assert path == "scripts/probe.py"
    assert "project_script" in await ReadFileTool(workspace=alias).execute(path)


def test_promote_keeps_existing_directory_restrictions(roots, tmp_path):
    project, workspace = roots
    outside = tmp_path / "outside.py"
    outside.write_text("print('outside')\n")
    tool = SkillTool(tmp_path / "skills", workspace=workspace, project_dir=project)
    assert tool._resolve_script(str(outside)) is None


@pytest.mark.parametrize("budget", [0, 1, 24, 60, 100])
def test_tiny_inventory_budget_emits_no_partial_asset_entry(roots, budget):
    project, workspace = roots
    inventory = build_script_inventory(workspace, project_dir=project, max_chars=budget)
    assert len(inventory) <= budget
    assert "  - " not in inventory
