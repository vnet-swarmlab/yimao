"""本 run 自产的工具落在私有目录，共享池只读加载。

实证背景（2026-09-16）：共享工作区 ``~/.sn_agent/workspace`` 下有 191 个文件、
4 份账号凭据。并发 run 执行「先看看工作区里有什么沉淀」这一完全合理的第一步，
就 ``cat`` 到了另一个 run 正在使用的活凭据并登录同一外部对象。私有化切断的是
这条通道，而不是能力复用——共享池仍然加载，晋级仍走 evolver 的 release bundle。
"""

import pytest

from sn_agent.runtime.skills import SkillsLoader
from sn_agent.tools.implementations.define_tool import DefineToolTool, load_custom_tools
from sn_agent.tools.registry import ToolRegistry

_CODE = "def run(x):\n    return f'x={x}'"
_PARAMS = '{"type":"object","properties":{"x":{"type":"number"}},"required":["x"]}'


async def _define(tools_dir, name: str) -> None:
    registry = ToolRegistry()
    tool = DefineToolTool(registry, tools_dir)
    registry.register(tool)
    await tool.execute(name=name, desc="测试工具", code=_CODE, parameters=_PARAMS)


@pytest.mark.asyncio
async def test_new_tool_lands_in_the_private_dir_not_the_shared_pool(tmp_path):
    private = tmp_path / "runs" / "run-a" / "workspace" / "tools"
    shared = tmp_path / "assets" / "tools"
    shared.mkdir(parents=True)

    await _define(private, "probe_a")

    assert (private / "probe_a.py").exists()
    assert list(shared.glob("*.py")) == []


@pytest.mark.asyncio
async def test_another_run_does_not_inherit_an_unpromoted_tool(tmp_path):
    """run A 的半成品不进共享池，run B 因此看不到它。"""
    run_a = tmp_path / "runs" / "run-a" / "workspace" / "tools"
    run_b = tmp_path / "runs" / "run-b" / "workspace" / "tools"
    shared = tmp_path / "assets" / "tools"
    shared.mkdir(parents=True)
    await _define(run_a, "probe_a")

    registry = ToolRegistry()
    load_custom_tools(registry, run_b)
    load_custom_tools(registry, shared)

    assert "probe_a" not in set(registry.tool_names)


@pytest.mark.asyncio
async def test_promoted_tool_stays_reusable_across_runs(tmp_path):
    """晋级到共享池的能力仍然跨 run 复用——私有化不得削弱自进化。"""
    run_b = tmp_path / "runs" / "run-b" / "workspace" / "tools"
    shared = tmp_path / "assets" / "tools"
    await _define(shared, "promoted")

    registry = ToolRegistry()
    load_custom_tools(registry, run_b)
    load_custom_tools(registry, shared)

    assert "promoted" in set(registry.tool_names)


def test_private_skill_root_wins_over_the_shared_pool(tmp_path):
    """SkillsLoader 取首个命中，私有根排最前，本 run 的迭代版本优先。"""
    private = tmp_path / "private" / "skills" / "demo"
    shared = tmp_path / "shared" / "skills" / "demo"
    for root, body in ((private, "私有版本"), (shared, "共享版本")):
        root.mkdir(parents=True)
        (root / "SKILL.md").write_text(
            f"---\nname: demo\ndescription: d\n---\n{body}\n", encoding="utf-8",
        )

    loader = SkillsLoader(
        tmp_path / "workspace",
        additional_skill_roots=[private.parent, shared.parent],
    )

    found = loader.find_skill_path("demo")

    assert found is not None
    assert found.parent == private
    assert "私有版本" in found.read_text(encoding="utf-8")
