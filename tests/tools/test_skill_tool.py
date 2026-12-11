"""自建 skill 工具：运行时造 + 本轮即用 + 下次自动加载（内核自扩展）。"""

from __future__ import annotations

from pathlib import Path

from sn_agent.runtime.skills import SkillsLoader
from sn_agent.tools.implementations.skill import SkillTool


def _tool(tmp_path: Path) -> tuple[SkillTool, Path]:
    skills_dir = tmp_path / "skills"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return SkillTool(skills_dir, workspace=workspace), skills_dir


async def test_create_echoes_body_for_same_turn_use(tmp_path):
    tool, _ = _tool(tmp_path)
    out = await tool.execute(
        action="create", name="远程连接规范",
        desc="连接远程服务时使用专用适配器",
        body="连接远程服务必须使用内置适配器，禁止裸连。",
    )
    # 结果回显正文 → 本轮上下文立即拥有
    assert "禁止裸连" in out and "远程连接规范" in out
    # 结果附真实文件路径 + 更新方式（防模型猜错路径 / 误用 edit_file）
    assert "SKILL.md" in out and "同名 create 即覆盖" in out


async def test_create_same_name_overwrites(tmp_path):
    tool, skills_dir = _tool(tmp_path)
    await tool.execute(action="create", name="打铁流程", desc="旧", body="旧版流程")
    await tool.execute(action="create", name="打铁流程", desc="新", body="新版流程")
    content = (skills_dir / "打铁流程" / "SKILL.md").read_text(encoding="utf-8")
    assert "新版流程" in content and "旧版流程" not in content


async def test_created_skill_loads_next_run(tmp_path):
    tool, skills_dir = _tool(tmp_path)
    await tool.execute(action="create", name="打铁流程",
                       desc="需要赚经验时用",
                       body="去扬州铁匠铺，配药后打铁，气血低于30先歇。", always=True)
    # 下次 run 的加载路径
    loader = SkillsLoader(tmp_path / "ws", additional_skill_roots=[skills_dir])
    assert "打铁流程" in [s["name"] for s in loader.list_skills()]
    assert "打铁流程" in loader.get_always_skills()          # always → 常驻
    assert "配药后打铁" in loader.load_skills_for_context(["打铁流程"])


async def test_non_always_not_in_always_set(tmp_path):
    tool, skills_dir = _tool(tmp_path)
    await tool.execute(action="create", name="临时技巧", desc="偶尔用",
                       body="某个一次性小窍门。", always=False)
    loader = SkillsLoader(tmp_path / "ws", additional_skill_roots=[skills_dir])
    assert "临时技巧" in [s["name"] for s in loader.list_skills()]  # 可见
    assert "临时技巧" not in loader.get_always_skills()             # 但不常驻


async def test_create_requires_all_fields(tmp_path):
    tool, _ = _tool(tmp_path)
    assert "非空" in await tool.execute(action="create", name="x", desc="y", body="")
    assert "非空" in await tool.execute(action="create", name="", desc="y", body="z")


async def test_create_rejects_frontmatter_breaking_body(tmp_path):
    tool, _ = _tool(tmp_path)
    out = await tool.execute(action="create", name="坏", desc="d", body="---\nx")
    assert "frontmatter" in out


async def test_list_reports_created_skills(tmp_path):
    tool, _ = _tool(tmp_path)
    assert "还没有" in await tool.execute(action="list")
    await tool.execute(action="create", name="甲", desc="说明A", body="正文")
    listed = await tool.execute(action="list")
    assert "甲" in listed and "说明A" in listed


async def test_unknown_action(tmp_path):
    tool, _ = _tool(tmp_path)
    assert "未知 action" in await tool.execute(action="delete")


async def test_promote_verified_script_to_reusable_skill(tmp_path):
    tool, skills_dir = _tool(tmp_path)
    script = tmp_path / "workspace" / "scripts" / "forge.py"
    script.parent.mkdir()
    script.write_text("import argparse\nprint('FORGED=20')\n", encoding="utf-8")
    out = await tool.execute(
        action="promote", name="打铁赚钱", desc="需要稳定赚钱时使用",
        script="scripts/forge.py", command="python scripts/forge.py --count {count}",
        preconditions="已登录；重新查询当前位置和体力。",
        verification="本次前后金钱增加且输出FORGED=20；以后比较执行前后金钱。",
    )
    skill = skills_dir / "打铁赚钱" / "SKILL.md"
    assert "成熟skill" in out
    assert skill.exists()
    assert "前置条件" in skill.read_text(encoding="utf-8")
    assert (skill.parent / "scripts" / "forge.py").exists()


async def test_promote_requires_evidence_and_rejects_secrets(tmp_path):
    tool, _ = _tool(tmp_path)
    script = tmp_path / "workspace" / "login.py"
    script.write_text('password = "secret"\n', encoding="utf-8")
    missing = await tool.execute(
        action="promote", name="x", desc="y", script=str(script), command="python login.py",
        preconditions="connected", verification="",
    )
    assert "没有客观成功证据" in missing
    secret = await tool.execute(
        action="promote", name="x", desc="y", script=str(script), command="python login.py",
        preconditions="connected", verification="login succeeded",
    )
    assert "硬编码凭据" in secret


async def test_promote_rejects_connection_lifecycle_in_action_script(tmp_path):
    tool, _ = _tool(tmp_path)
    script = tmp_path / "workspace" / "scripts" / "bad_remote_action.py"
    script.parent.mkdir(exist_ok=True)
    script.write_text(
        "import socket\nsock = socket.create_connection(('service.example', 6666))\nsock.close()\n",
        encoding="utf-8",
    )
    result = await tool.execute(
        action="promote", name="重复练功", desc="重复练功时使用",
        script="scripts/bad_remote_action.py", command="python scripts/bad_remote_action.py",
        preconditions="持续会话已登录", verification="前后技能数值增加",
    )
    assert "持续会话适配器" in result
