"""轻量的「行动后验证」：写入/编辑文件后做进程内快速静态检查。

灵感来自 SWE-agent 的 lint-on-edit：在工具结果里立即暴露语法/解析错误，
避免坏改动一直拖到后面跑测试才被发现，从而显著降低「编辑把文件改坏」
这一类常见失败。

设计约束：
- 检查在进程内完成（不开子进程），快、无副作用。
- 永不抛异常、永不阻塞写入——验证只追加反馈，不改变写入是否成功。
- 只在发现问题时返回一行可执行的反馈；通过或不支持的类型返回 None，
  保持工具结果简洁、节省 token。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path


def verify_file_syntax(path: Path, content: str) -> str | None:
    """对刚写入的文件做快速静态检查。

    返回需要追加到工具结果里的一行反馈；检查通过或类型不支持时返回 None。
    """
    suffix = path.suffix.lower()
    try:
        if suffix == ".py":
            return _check_python(content)
        if suffix in (".json", ".ipynb"):
            return _check_json(content)
        if suffix == ".toml":
            return _check_toml(content)
    except Exception:
        # 验证自身的任何意外都不得影响写入结果。
        return None
    return None


def _check_python(content: str) -> str | None:
    try:
        ast.parse(content)
    except SyntaxError as e:
        line = e.lineno if e.lineno is not None else "?"
        return f"⚠ 语法检查未通过 (Python, line {line}): {e.msg}。请先修正再继续。"
    return None


def _check_json(content: str) -> str | None:
    if not content.strip():
        return None
    try:
        json.loads(content)
    except json.JSONDecodeError as e:
        return (
            f"⚠ 语法检查未通过 (JSON, line {e.lineno} col {e.colno}): {e.msg}。"
            "请先修正再继续。"
        )
    return None


def _check_toml(content: str) -> str | None:
    try:
        import tomllib
    except ModuleNotFoundError:
        return None
    try:
        tomllib.loads(content)
    except tomllib.TOMLDecodeError as e:
        return f"⚠ 语法检查未通过 (TOML): {e}。请先修正再继续。"
    return None
