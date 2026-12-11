"""场景 9：硬门禁的活锁（真实 run 20260818-174549 的回归）。

实证的死锁：模型把 exec 绑到一段 622 字符 / 19 行的内联脚本上，之后尝试 29 次、
0 次逐字节相等（多写了一行注释就不匹配）。五条出路同时封死——
执行不匹配、不能注册新候选、resolve/abandon 都要证据、而失败预算的逃生舱
挂在 ``matched=True`` 上永远到不了。

本组场景锁住的不变量：**任何硬门禁都必须有独立于被阻断方是否成功的解除路径。**
"""

from __future__ import annotations

import json

import pytest

from sn_agent.runtime.runner import _split_tool_step_label
from tests.e2e.scenario import ScriptedModel, Turn, run_scenario

# Exercise execution/memory/evolution below the separately tested Goal controller.
pytestmark = pytest.mark.usefixtures("action_executor_only")

_LONG_SCRIPT = (
    "cd /tmp && python3 -c \"\n"
    + "\n".join(f"line_{index} = {index}" for index in range(30))
    + "\nprint('done')\n\""
)


def _almost(script: str, marker: str) -> str:
    """模型第二次生成时的正常方差：多一行注释。"""
    head, _, tail = script.partition("\n")
    return f"{head}\n# {marker}\n{tail}"


@pytest.mark.asyncio
async def test_unreproducible_binding_does_not_livelock(tmp_path, monkeypatch):
    """绑定一段长脚本、之后每次都差一点 —— 门禁必须自行放行，而不是锁死。"""
    model = ScriptedModel([
        # 先耗掉 evidence-free 预算，让承诺门禁武装起来
        *[Turn(tool="exec", arguments={"command": f"echo probe-{i}"}) for i in range(8)],
        Turn(
            tool="verification",
            arguments={
                "action": "register",
                "candidate_id": "long-script",
                "claim": "跑脚本查状态",
                "next_action": "run the script",
                "tool_name": "exec",
                "tool_arguments": {"command": _LONG_SCRIPT},
            },
        ),
        # 每次都差一行注释：逐字节相等永远做不到
        *[
            Turn(tool="exec", arguments={"command": _almost(_LONG_SCRIPT, f"try {i}")})
            for i in range(15)
        ],
        Turn(final="放弃，据实收尾。"),
    ])

    # 承诺门禁只在**严格**契约下观察证据；无验收条件的任务已被 S2.3 降级为软契约，
    # 所以复现真实死锁必须用带可解析目标的任务文本（真实 run 是「经验到2万」）。
    await run_scenario(
        "必须真正执行：把积分积累到2万",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="livelock-1", max_steps=30,
    )

    # 承诺检测只提供建议；不匹配候选不能阻止正常的 exec。
    assert model.occurrences("Execution commitment required") == 0
    assert model.occurrences("Bound action mismatch") == 0
    # 真正的不变量：门禁放行后，那些"永远匹配不上"的调用最终真的执行了。
    # （run 本身仍可能因为没达成 2 万分而耗尽预算——那是任务没做到，不是活锁。）
    assert model.occurrences("done") > 0, "放行后绑定工具的调用应真的执行"


@pytest.mark.asyncio
async def test_strategy_gate_releases_when_no_family_is_left(tmp_path, monkeypatch):
    """动作族被逐一冻结后，门禁必须自行解除——否则解除条件要求做被禁止的事。"""
    model = ScriptedModel([
        *[Turn(tool="exec", arguments={"command": "echo same"}) for _ in range(20)],
        Turn(final="收尾。"),
    ])

    result = await run_scenario(
        "把这件事做完",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="livelock-2", max_steps=26,
    )

    assert model.occurrences("Strategy escalation required") == 0
    # v3 keeps a bounded working set per request; collect each result once across requests.
    results = {
        item["tool_call_id"]: item
        for snapshot in model.seen_messages for item in snapshot
        if item.get("role") == "tool" and item.get("name") == "exec"
    }
    executed = [json.loads(_split_tool_step_label(item["content"])[1]) for item in results.values()]
    assert len(executed) == 20
    assert all(item["exit_code"] == 0 for item in executed)
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_plan_rewrites_are_not_locked_out(tmp_path, monkeypatch):
    """所有合法计划改写都生效，不因启发式节流被拒。"""
    plans = [
        {"steps": [{"step": f"路线 {index} 的第一步", "status": "in_progress"}]}
        for index in range(8)
    ]
    model = ScriptedModel([
        *[Turn(tool="task_plan", arguments=plan) for plan in plans],
        Turn(final="收尾。"),
    ])

    await run_scenario(
        "把这件事做完",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="livelock-3", max_steps=12,
    )

    deferred = model.occurrences("Plan update deferred")
    assert deferred == 0
    # 上限之后的改写必须真的落地：拒绝不是永久的
    accepted = [
        index for index in range(8)
        if model.occurrences(f"路线 {index} 的第一步") > 0
    ]
    assert accepted == list(range(8))
