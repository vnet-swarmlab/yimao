"""Event-driven working memory does not create synthetic reminder turns."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sn_agent.runtime.agent import WorkingMemoryHook
from sn_agent.runtime.hook import AgentHookContext
from sn_agent.runtime.trace import TraceRecorder
from sn_agent.runtime.working_memory import WorkingMemoryStore

_EMPTY_WM = '```json\n{"working_memory": "", "reasoning": "继续"}\n```\n执行'
_REAL_WM = '```json\n{"working_memory": "目标：练级；已验证：在扬州", "reasoning": "更新"}\n```\n执行'


def _hook(tmp_path) -> WorkingMemoryHook:
    return WorkingMemoryHook(WorkingMemoryStore(tmp_path), TraceRecorder(tmp_path))


async def _round(hook: WorkingMemoryHook, messages: list, text: str) -> None:
    """模拟一个完整决策轮：解析 decision → 更新 WM → 记步。"""
    ctx = AgentHookContext(iteration=0, messages=messages)
    ctx.tool_calls = [SimpleNamespace(name="exec", arguments={"command": "ls"})]
    hook.transform_assistant_text(ctx, text)
    await hook.before_execute_tools(ctx)
    ctx.tool_results = ["ok"]
    await hook.after_iteration(ctx)


def _reminders(messages: list) -> list:
    return [m for m in messages if "Working Memory 检查点" in str(m.get("content", ""))]


@pytest.mark.asyncio
async def test_empty_legacy_updates_do_not_inject_reminders(tmp_path):
    hook = _hook(tmp_path)
    messages: list = []
    for _ in range(50):
        await _round(hook, messages, _EMPTY_WM)
    assert not _reminders(messages)


@pytest.mark.asyncio
async def test_real_legacy_update_is_still_accepted_without_reminders(tmp_path):
    hook = _hook(tmp_path)
    messages: list = []
    await _round(hook, messages, _REAL_WM)
    assert "目标：练级" in hook.store.current
    assert not _reminders(messages)


@pytest.mark.asyncio
async def test_terminal_round_never_injects(tmp_path):
    """Terminal rounds also stay free of synthetic state reminders."""
    hook = _hook(tmp_path)
    messages: list = []
    for _ in range(20):
        await _round(hook, messages, _EMPTY_WM)
    ctx = AgentHookContext(iteration=0, messages=messages)
    hook.finalize_content(ctx, _EMPTY_WM)  # 第 20 次空更新发生在终局轮
    ctx.final_content = "done"
    await hook.after_iteration(ctx)
    assert not _reminders(messages)
