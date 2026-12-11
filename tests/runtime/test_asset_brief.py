"""可复用资产简报：workspace 脚本清单生成 + 非特权上下文注入。"""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.asset_brief import build_script_inventory
from sn_agent.runtime.providers.base import LLMResponse

pytestmark = pytest.mark.usefixtures("action_executor_only")


class TestBuildScriptInventory:
    def test_lists_scripts_with_summaries(self, tmp_path):
        (tmp_path / "probe.py").write_text('"""探测 NPC 位置的脚本。"""\nprint(1)\n')
        (tmp_path / "login.sh").write_text("#!/bin/bash\n# 登录远程服务\necho hi\n")
        inventory = build_script_inventory(tmp_path)
        assert "[CAPABILITY ASSET DATA" in inventory
        assert "probe.py：探测 NPC 位置的脚本。" in inventory
        assert "login.sh：登录远程服务" in inventory

    def test_includes_scripts_subdir_and_sorts_by_mtime(self, tmp_path):
        old = tmp_path / "old.py"
        old.write_text("# 旧脚本\n")
        os.utime(old, (1_000_000, 1_000_000))
        sub = tmp_path / "scripts"
        sub.mkdir()
        (sub / "new.py").write_text("# 新脚本\n")
        inventory = build_script_inventory(tmp_path)
        assert inventory.index("scripts/new.py") < inventory.index("old.py")

    def test_skips_non_script_files(self, tmp_path):
        (tmp_path / "run.log").write_text("noise\n")
        (tmp_path / "notes.md").write_text("# 笔记\n")
        assert build_script_inventory(tmp_path) == ""

    def test_empty_or_missing_workspace(self, tmp_path):
        assert build_script_inventory(tmp_path) == ""
        assert build_script_inventory(tmp_path / "nope") == ""
        assert build_script_inventory(None) == ""

    def test_caps_items_and_chars(self, tmp_path):
        for i in range(20):
            (tmp_path / f"s{i:02d}.py").write_text(f"# 脚本 {i}\n")
        inventory = build_script_inventory(tmp_path, max_items=15, max_chars=10_000)
        assert "另有 5 个实验脚本未列出" in inventory
        assert len([line for line in inventory.splitlines() if line.startswith("  - ")]) == 15
        inventory = build_script_inventory(tmp_path, max_items=15, max_chars=900)
        assert "清单达到字符预算" in inventory
        assert len(inventory) <= 900
        assert inventory.endswith("[/CAPABILITY ASSET DATA]")

    def test_docstring_first_line_blank_takes_next(self, tmp_path):
        (tmp_path / "multi.py").write_text('"""\n多行 docstring 摘要。\n"""\n')
        assert "multi.py：多行 docstring 摘要。" in build_script_inventory(tmp_path)

    def test_code_without_doc_has_no_summary(self, tmp_path):
        (tmp_path / "bare.py").write_text("import os\nprint(os.getcwd())\n")
        inventory = build_script_inventory(tmp_path)
        assert f"- {tmp_path / 'bare.py'}" in inventory and "bare.py：" not in inventory

    def test_recurses_and_separates_mature_skills(self, tmp_path):
        nested = tmp_path / "scripts" / "training"
        nested.mkdir(parents=True)
        (nested / "forge.py").write_text("# 打铁20次\n")
        skills = tmp_path / "data-skills" / "forge-money"
        skills.mkdir(parents=True)
        (skills / "SKILL.md").write_text("---\nname: forge-money\n---\n")
        inventory = build_script_inventory(tmp_path, skills_root=skills.parent)
        assert "成熟技能（优先复用）" in inventory
        assert "forge-money" in inventory
        assert "scripts/training/forge.py" in inventory
        assert "实验/松散脚本" in inventory

    def test_includes_project_scripts_outside_workspace(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        project = tmp_path / "project"
        (project / "scripts" / "remote").mkdir(parents=True)
        script = project / "scripts" / "remote" / "login.py"
        script.write_text("# 可复用登录流程\n")
        inventory = build_script_inventory(workspace, project_dir=project)
        assert str(script) in inventory


@pytest.mark.asyncio
async def test_inventory_injected_as_untrusted_user_context(tmp_path, monkeypatch):
    """workspace 有脚本 → 资产简报进入非特权 user 消息而非 system。"""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "state_probe.py").write_text('"""探测远程状态。"""\n')

    captured: list[list[dict]] = []

    async def chat_with_retry(*, messages, **kwargs):
        captured.append([dict(m) for m in messages])
        payload = json.dumps({"working_memory": "done", "reasoning": ""}, ensure_ascii=False)
        return LLMResponse(content=f"```json\n{payload}\n```\n答案", tool_calls=[], usage={})

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)

    config = Config()
    config.agents.defaults.workspace = str(workspace)
    config.agents.defaults.data_dir = str(tmp_path / "data")

    from sn_agent.runtime.agent import run_task

    await run_task("任务", config=config, session_id="brief-1")

    system_text = str(captured[0][0].get("content", ""))
    assert "[CAPABILITY ASSET DATA" not in system_text
    user_text = "\n".join(
        str(message.get("content", ""))
        for message in captured[0]
        if message.get("role") == "user"
    )
    assert "[CAPABILITY ASSET DATA" in user_text
    # 共享沉淀区已降为只读，但仍要被索引——私有化不能把「复用历史脚本」一起拿掉。
    assert f"{workspace / 'state_probe.py'}：探测远程状态。" in user_text
    # 临时脚本目录是本 run 私有的：新产出不再落进会被下一个实例读到的共享区。
    private_scripts = tmp_path / "data" / "runs" / "brief-1" / "workspace" / "scripts"
    assert f"Temporary script directory (absolute): {private_scripts}" in system_text
    assert str(workspace / "scripts") not in system_text
