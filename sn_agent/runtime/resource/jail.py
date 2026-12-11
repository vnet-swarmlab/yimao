"""任务私有目录的工具边界。

从任务记忆服务上提为通用设施。要点是边界落在**工具参数**上，由文件工具在
执行路径上强制（`allowed_dir` + `enforce_read_boundary`），而不是写进提示词
要求模型自觉——后者对脚本间接访问完全无效。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sn_agent.tools.implementations.filesystem import (
    EditFileTool,
    ListDirTool,
    ReadFileTool,
    WriteFileTool,
)
from sn_agent.tools.implementations.search import GlobTool, GrepTool
from sn_agent.tools.registry import ToolRegistry

_READ_WRITE_TOOLS = (
    ReadFileTool, ListDirTool, WriteFileTool, EditFileTool, GrepTool, GlobTool,
)
_READ_ONLY_TOOLS = (ReadFileTool, ListDirTool, GrepTool, GlobTool)


def jailed_tool_kwargs(
    task_dir: Path, related_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """关进 ``task_dir`` 的文件工具参数；``related_dirs`` 是额外放行的只读旁路。"""
    return {
        "workspace": task_dir,
        "allowed_dir": task_dir,
        "extra_allowed_dirs": list(related_dirs or ()),
        "enforce_read_boundary": True,
        "allow_media_dir": False,
    }


def jailed_registry(
    task_dir: Path,
    related_dirs: list[Path] | None = None,
    *,
    read_only: bool = False,
) -> ToolRegistry:
    """构造一个只能触及 ``task_dir``（及 ``related_dirs``）的文件工具集合。"""
    registry = ToolRegistry()
    kwargs = jailed_tool_kwargs(task_dir, related_dirs)
    for cls in (_READ_ONLY_TOOLS if read_only else _READ_WRITE_TOOLS):
        registry.register(cls(**kwargs))
    return registry
