"""场景 5、6：flaky 构建/测试，以及外部任务租约过期。

flaky：间歇性失败不能被当成"这条路走不通"而永久换路，也不能让失败流被
误判成语义停滞后硬冻结——重试后成功必须能正常收尾。

租约：一个进程已死、生命周期再也不会回报 completed 的任务，不应永久禁止收尾。
"""

from __future__ import annotations

import pytest

from tests.e2e.scenario import ScriptedModel, Turn, run_multi_turn, run_scenario

# Exercise execution/memory/evolution below the separately tested Goal controller.
pytestmark = pytest.mark.usefixtures("action_executor_only")


@pytest.mark.asyncio
async def test_flaky_command_recovers_after_retries(tmp_path, monkeypatch):
    """前两次失败、第三次成功 —— run 必须正常收尾，而不是被门禁卡死。"""
    model = ScriptedModel([
        Turn(tool="exec", arguments={"command": "exit 1"}),
        Turn(tool="exec", arguments={"command": "exit 1"}),
        Turn(tool="exec", arguments={"command": "echo build ok"}),
        Turn(final="重试后构建通过。"),
    ])

    result = await run_scenario(
        "把构建跑通",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="flaky-1", max_steps=10,
    )

    assert result.stop_reason == "completed"
    assert any("build ok" in item for item in model.tool_results())


@pytest.mark.asyncio
async def test_repeated_identical_failure_is_still_treated_as_stagnation(tmp_path, monkeypatch):
    """反向保护：一直失败不是 flaky，必须升级到换路提示。"""
    model = ScriptedModel([
        *[Turn(tool="exec", arguments={"command": "exit 1"}) for _ in range(8)],
        Turn(final="确实跑不通。"),
    ])

    await run_scenario(
        "把构建跑通",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="flaky-2", max_steps=10,
    )

    injected = model.injected_text().lower()
    assert "checkpoint" in injected or "stuck" in injected, "持续失败应触发换路/自省提示"


@pytest.mark.asyncio
async def test_expired_external_task_stops_blocking_finalization(tmp_path, monkeypatch):
    """租约过期：不再刷新的 running 条目超期后放行收尾。"""
    model = ScriptedModel([Turn(final="先到这里。")])

    session, _ = await run_multi_turn(
        ["跑一个长任务"],
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="lease-1", max_steps=6,
    )
    try:
        tracker = session.registry.external_tasks
        tracker.observe({"task_lifecycle": {"id": "dead-job", "status": "running"}})
        assert tracker.completion_guard_message() is not None

        # 模拟进程已死：生命周期再也不回报，租约时钟继续推进
        for _ in range(45):
            tracker.tick()

        assert tracker.completion_guard_message() is None
        assert [task.task_id for task in tracker.expired()] == ["dead-job"]
        # 条目保留在状态里，排查时仍看得到
        assert [item["id"] for item in tracker.snapshot()] == ["dead-job"]
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_live_external_task_keeps_blocking(tmp_path, monkeypatch):
    """反向保护：持续回报的长任务必须继续阻断收尾。"""
    model = ScriptedModel([Turn(final="先到这里。")])

    session, _ = await run_multi_turn(
        ["跑一个长任务"],
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="lease-2", max_steps=6,
    )
    try:
        tracker = session.registry.external_tasks
        for _ in range(60):
            tracker.observe({"task_lifecycle": {"id": "live-job", "status": "running"}})
            tracker.tick()

        assert tracker.completion_guard_message() is not None
        assert tracker.expired() == []
    finally:
        await session.close()
