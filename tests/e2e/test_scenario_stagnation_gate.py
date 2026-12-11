"""场景 3：停滞门禁的误伤与恢复（S4.1 的验收工具）。

两个方向都要成立：
- 正常探索（几步没有结构化增益）不该立刻被硬冻结动作族；
- 重复结果会得到限频提醒，但不阻断合法重试、轮询或换路。
"""

from __future__ import annotations

import json

import pytest

from sn_agent.runtime.runner import _split_tool_step_label
from tests.e2e.scenario import ScriptedModel, Turn, run_scenario

# Exercise execution/memory/evolution below the separately tested Goal controller.
pytestmark = pytest.mark.usefixtures("action_executor_only")

_BLOCKED = "Strategy escalation required"


def _repeat(command: str, times: int) -> list[Turn]:
    return [Turn(tool="exec", arguments={"command": command}) for _ in range(times)]


@pytest.mark.asyncio
async def test_short_exploration_is_not_hard_gated(tmp_path, monkeypatch):
    """连续几步同类探索只该收到软提醒，不该被拦下不许执行。"""
    model = ScriptedModel([
        *_repeat("echo probing", 4),
        Turn(final="探索完成。"),
    ])

    await run_scenario(
        "查一下这个目录的情况",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="stall-1", max_steps=8,
    )

    results = "\n".join(model.tool_results())
    assert _BLOCKED not in results, "第一档停滞不应触发硬门禁"


@pytest.mark.asyncio
async def test_persistent_thrash_is_advisory_not_an_execution_gate(tmp_path, monkeypatch):
    """重复结果触发提醒，但每个调用仍真实执行。"""
    model = ScriptedModel([
        *_repeat("echo same", 12),
        Turn(final="放弃。"),
    ])

    result = await run_scenario(
        "把这件事做完",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="stall-2", max_steps=14,
    )

    assert _BLOCKED not in "\n".join(model.tool_results())
    # v3 keeps a bounded working set per request; collect each result once across requests.
    results = {
        item["tool_call_id"]: item
        for snapshot in model.seen_messages for item in snapshot
        if item.get("role") == "tool" and item.get("name") == "exec"
    }
    executed = [json.loads(_split_tool_step_label(item["content"])[1]) for item in results.values()]
    assert len(executed) == 12
    assert all(item["exit_code"] == 0 for item in executed)
    notices = [
        item
        for snapshot in model.seen_messages
        for item in snapshot
        if item.get("role") == "user"
        and (
            "[Execution advisory]" in str(item.get("content"))
            or "[Open-task progress checkpoint]" in str(item.get("content"))
        )
    ]
    assert 1 <= len(notices) <= 2
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_switching_family_escapes_the_gate(tmp_path, monkeypatch):
    """脱困路径必须真的存在：换一个明显不同的动作族后可以继续执行。"""
    target = tmp_path / "data.txt"
    target.write_text("payload\n", encoding="utf-8")

    model = ScriptedModel([
        *_repeat("echo same", 10),
        # 换族：从 exec 切到 read_file
        Turn(tool="read_file", arguments={"path": str(target)}),
        Turn(final="换路后拿到了新信息。"),
    ])

    result = await run_scenario(
        "把这件事做完",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="stall-3", max_steps=16,
        configure=lambda config: config.tools.allowed_dirs.append(str(tmp_path)),
    )

    results = model.tool_results()
    assert _BLOCKED not in "\n".join(results)
    # 换族后的 read_file 必须真的执行，而不是继续被拒
    assert any("payload" in item for item in results), "换族后应能继续执行"
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_recovery_prompt_does_not_ask_actor_to_write_working_memory(tmp_path, monkeypatch):
    """S3.2 回归：状态归 status agent，停滞提示不得再要求 actor 自己写 WM。"""
    model = ScriptedModel([
        *_repeat("echo same", 6),
        Turn(final="停。"),
    ])

    await run_scenario(
        "把这件事做完",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="stall-4", max_steps=8,
    )

    injected = model.injected_text()
    assert "progress checkpoint" in injected.lower(), "前置条件：应注入了停滞提示"
    assert "update working_memory" not in injected
    assert "写清：已达成的证据" not in injected
