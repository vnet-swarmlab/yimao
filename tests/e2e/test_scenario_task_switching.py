"""场景 4：同一会话内连续切换无关任务（S3.1 的验收工具）。

此前只有资源冲突会走完整 epoch 重置，明确的换任务只清了完成契约与验证队列；
session task、task_type 与目标树根被两个一次性守卫永久钉在第一个任务上。
"""

from __future__ import annotations

import pytest

from tests.e2e.scenario import ScriptedModel, Turn, run_multi_turn

# Exercise execution/memory/evolution below the separately tested Goal controller.
pytestmark = pytest.mark.usefixtures("action_executor_only")


@pytest.mark.asyncio
async def test_switching_tasks_rebases_all_derived_state(tmp_path, monkeypatch):
    model = ScriptedModel([
        Turn(
            tool="task_plan",
            arguments={"steps": [{"step": "统计慢查询", "status": "in_progress"}]},
        ),
        Turn(final="第一件事先到这里。"),
        Turn(final="第二件事已完成。"),
    ])

    session, results = await run_multi_turn(
        ["请帮我分析数据库为什么慢", "改为做另一件事：把前端构建跑通"],
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="switch-1", max_steps=8,
    )
    try:
        assert len(results) == 2

        root = session._goal_runtime.tree.get(session._goal_runtime.tree.root_id)
        assert "构建" in root.description, "目标树根必须跟到新任务"
        assert "数据库" not in root.description

        assert "构建" in session._session_meta["task"], "run 级任务身份必须跟到新任务"
        assert session._session_meta["task_epoch_reason"].startswith("task_transition:")
        assert session.registry.get("task_plan").steps == [], "旧计划必须清空"
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_followup_on_the_same_task_keeps_state(tmp_path, monkeypatch):
    """反向保护：正常追问不能把已有目标与计划清掉。"""
    model = ScriptedModel([
        Turn(
            tool="task_plan",
            arguments={"steps": [{"step": "统计慢查询", "status": "in_progress"}]},
        ),
        Turn(final="已列出计划。"),
        Turn(final="补充信息已给出。"),
    ])

    session, _ = await run_multi_turn(
        ["请帮我分析数据库为什么慢", "另外也看一下连接池配置"],
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="switch-2", max_steps=8,
    )
    try:
        root = session._goal_runtime.tree.get(session._goal_runtime.tree.root_id)
        assert "数据库" in root.description
        assert session.registry.get("task_plan").steps, "追问不应清空计划"
        assert "task_epoch_reason" not in session._session_meta
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_stale_external_task_from_the_previous_task_stops_blocking(tmp_path, monkeypatch):
    """旧任务遗留的 running 生命周期不得阻止新任务收尾。"""
    model = ScriptedModel([
        Turn(final="第一件事完成。"),
        Turn(final="第二件事完成。"),
    ])

    session, _ = await run_multi_turn(
        ["请帮我分析数据库为什么慢"],
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="switch-3", max_steps=6,
    )
    try:
        session.registry.external_tasks.observe(
            {"task_lifecycle": {"id": "old-job", "status": "running"}}
        )
        assert session.registry.external_tasks.completion_guard_message() is not None

        await session.send("改为做另一件事：把前端构建跑通")

        assert session.registry.external_tasks.completion_guard_message() is None
    finally:
        await session.close()
