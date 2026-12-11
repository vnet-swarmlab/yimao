"""项目目录(cwd)与 sn_agent 家目录(workspace)分离时的 bootstrap 加载行为。

文件工具的操作根目录是项目目录，但 sn_agent 自身状态留在家目录。AGENTS.md
按全局偏好、仓库根到 cwd 的顺序加载；深层规则覆盖同范围的上层约定，TOOLS 留在家目录。
"""

from sn_agent.runtime.context import ContextBuilder


def test_agents_md_loaded_from_project_dir(tmp_path):
    workspace = tmp_path / "home"
    project = tmp_path / "project"
    workspace.mkdir()
    project.mkdir()
    (workspace / "AGENTS.md").write_text("home agents", encoding="utf-8")
    (workspace / "TOOLS.md").write_text("tool notes", encoding="utf-8")
    (project / "AGENTS.md").write_text("project conventions", encoding="utf-8")

    ctx = ContextBuilder(workspace, project_dir=project)
    bootstrap = ctx._load_bootstrap_files()

    assert "project conventions" in bootstrap   # 项目 AGENTS.md 生效
    assert bootstrap.index("home agents") < bootstrap.index("project conventions")
    assert "tool notes" in bootstrap             # TOOLS 仍来自家目录


def test_bootstrap_defaults_to_workspace_without_project_dir(tmp_path):
    workspace = tmp_path / "home"
    workspace.mkdir()
    (workspace / "AGENTS.md").write_text("home agents", encoding="utf-8")

    ctx = ContextBuilder(workspace)
    bootstrap = ctx._load_bootstrap_files()

    assert "home agents" in bootstrap            # project_dir 缺省==workspace，沿用旧行为


def test_falls_back_to_home_agents_when_project_has_none(tmp_path):
    workspace = tmp_path / "home"
    project = tmp_path / "project"
    workspace.mkdir()
    project.mkdir()
    (workspace / "AGENTS.md").write_text("home agents", encoding="utf-8")

    ctx = ContextBuilder(workspace, project_dir=project)
    bootstrap = ctx._load_bootstrap_files()

    assert "home agents" in bootstrap            # 项目无 AGENTS.md 时回退家目录


def test_identity_distinguishes_project_relative_paths_from_absolute_script_home(tmp_path):
    workspace = tmp_path / "home"
    project = tmp_path / "project"
    identity = ContextBuilder(workspace, project_dir=project)._get_identity()
    assert f"Your working directory is: {project}" in identity
    assert f"Temporary script directory (absolute): {workspace / 'scripts'}" in identity
    assert "`scripts/...` is project-relative" in identity
