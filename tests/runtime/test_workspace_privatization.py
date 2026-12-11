"""写入家转 run 私有，共享沉淀区降为只读。

实证背景（2026-09-16）：共享工作区下有 191 个文件、4 份账号凭据。并发 run 执行
「先看看工作区里有什么沉淀」这一完全合理的第一步，就 cat 到了另一个 run 正在
使用的活凭据并登录同一外部对象，双方反复互踢。

切断的是**写入**这一侧：新产出一律落私有目录，凭据因此不再进入共享区。共享区
里已有的历史文件仍可读——那是复用能力的来源，也是一次性迁移的对象。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.agent import _register_tools
from sn_agent.tools.registry import ToolRegistry


def _registry(tmp_path, *, restrict: bool = True) -> tuple[ToolRegistry, Path, Path]:
    shared = tmp_path / "shared"
    private = tmp_path / "data" / "runs" / "run-a" / "workspace"
    for path in (shared, private):
        path.mkdir(parents=True)
    config = Config()
    config.tools.restrict_to_workspace = restrict
    registry = ToolRegistry()
    _register_tools(
        registry, config, tmp_path / "project", private,
        shared_workspace=shared, data_root=tmp_path / "data", session_id="run-a",
    )
    return registry, shared, private


@pytest.mark.asyncio
async def test_shared_workspace_stays_readable_for_reuse(tmp_path):
    registry, shared, _ = _registry(tmp_path)
    (shared / "grind.py").write_text("print('reusable')\n", encoding="utf-8")

    result = await registry.execute("read_file", {"path": str(shared / "grind.py")})

    assert "reusable" in str(result)


@pytest.mark.asyncio
async def test_writing_into_the_shared_workspace_is_refused(tmp_path):
    """凭据之所以会被并发实例读到，是因为它被写进了共享区。"""
    registry, shared, _ = _registry(tmp_path)

    result = await registry.execute(
        "write_file",
        {"path": str(shared / "credentials.md"), "content": "password: secret"},
    )

    assert "outside allowed directory" in str(result)
    assert not (shared / "credentials.md").exists()


@pytest.mark.asyncio
async def test_this_runs_private_workspace_is_writable(tmp_path):
    registry, _, private = _registry(tmp_path)

    result = await registry.execute(
        "write_file", {"path": str(private / "probe.py"), "content": "print(1)\n"},
    )

    assert "outside allowed directory" not in str(result)
    assert (private / "probe.py").exists()


@pytest.mark.asyncio
async def test_another_runs_private_workspace_is_not_writable(tmp_path):
    registry, _, _ = _registry(tmp_path)
    other = tmp_path / "data" / "runs" / "run-b" / "workspace"
    other.mkdir(parents=True)

    result = await registry.execute(
        "write_file", {"path": str(other / "stolen.md"), "content": "x"},
    )

    assert "outside allowed directory" in str(result)
