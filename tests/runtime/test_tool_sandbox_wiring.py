"""沙箱锚点贯通：restrict 模式下 workspace（scripts/skills 沉淀家）对各工具放行。"""

from __future__ import annotations

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.agent import _register_tools
from sn_agent.tools.registry import ToolRegistry


def _registry(tmp_path) -> tuple[ToolRegistry, object, object]:
    project = tmp_path / "project"
    workspace = tmp_path / "sn_home"
    project.mkdir()
    (workspace / "scripts").mkdir(parents=True)
    config = Config()
    config.tools.restrict_to_workspace = True
    registry = ToolRegistry()
    _register_tools(
        registry, config, project, workspace,
        data_root=tmp_path / "data", session_id="s1",
    )
    return registry, project, workspace


@pytest.mark.asyncio
async def test_list_and_glob_allowed_in_workspace(tmp_path):
    registry, _, workspace = _registry(tmp_path)
    (workspace / "scripts" / "probe.py").write_text("print(1)", encoding="utf-8")
    listing = await registry.get("list_dir").execute(path=str(workspace / "scripts"))
    assert "probe.py" in str(listing)
    matches = await registry.get("glob").execute(
        pattern="*.py", path=str(workspace / "scripts")
    )
    assert "probe.py" in str(matches)


@pytest.mark.asyncio
async def test_write_allowed_in_workspace_skills(tmp_path):
    registry, _, workspace = _registry(tmp_path)
    target = workspace / "skills" / "demo" / "SKILL.md"
    result = await registry.get("write_file").execute(
        path=str(target), content="---\ndescription: d\n---\nbody"
    )
    assert "Error" not in str(result)
    assert target.exists()


@pytest.mark.asyncio
async def test_write_still_blocked_outside_anchors(tmp_path):
    registry, _, _ = _registry(tmp_path)
    outside = tmp_path / "other" / "x.txt"
    result = await registry.get("write_file").execute(path=str(outside), content="x")
    assert "outside" in str(result).lower()


@pytest.mark.asyncio
async def test_exec_allowed_in_workspace(tmp_path):
    registry, _, workspace = _registry(tmp_path)
    result = await registry.get("exec").execute(
        command=f"ls {workspace / 'scripts'}"
    )
    assert "outside working dir" not in str(result)


@pytest.mark.asyncio
async def test_config_allowed_dirs_extend_anchors(tmp_path):
    """tools.allowedDirs 配置的目录对读、写、exec 三类工具同步放行。"""
    project = tmp_path / "project"
    workspace = tmp_path / "sn_home"
    extra = tmp_path / "extra_repo"
    project.mkdir()
    (workspace / "scripts").mkdir(parents=True)
    extra.mkdir()
    config = Config()
    config.tools.restrict_to_workspace = True
    config.tools.allowed_dirs = [str(extra)]
    registry = ToolRegistry()
    _register_tools(
        registry, config, project, workspace,
        data_root=tmp_path / "data", session_id="s1",
    )

    written = await registry.get("write_file").execute(
        path=str(extra / "note.txt"), content="x"
    )
    assert "Error" not in str(written)
    listing = await registry.get("list_dir").execute(path=str(extra))
    assert "note.txt" in str(listing)
    executed = await registry.get("exec").execute(command=f"ls {extra}")
    assert "outside working dir" not in str(executed)
    # 未配置的目录仍拦截：allowedDirs 不放开整体护栏
    blocked = await registry.get("write_file").execute(
        path=str(tmp_path / "other" / "y.txt"), content="y"
    )
    assert "outside" in str(blocked).lower()
