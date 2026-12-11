"""客观证据闭环回归测试。

复现一次真实失败：579 步、5 小时 34 分、12.9M tokens，账号实际建成过多次，
但 578/579 步 ``progress=unknown``、两条判据的 ``observed_value`` 始终为 null、
执行承诺门禁拒发 117 次、目标树三个节点全程 ``open``。

根因不是任何单个组件出错，而是它们共用的输入——``ObservationEnvelope.state``
——在整个 run 里从未非空。本文件把「饿死」与「喂上」两条路径并排跑，锁住：
证据一旦能进来，契约、门禁、可见计划恢复推进；目标树等待 Goal 独立验收。
"""

from __future__ import annotations

import pytest

from sn_agent.runtime.completion_contract import CompletionContract
from sn_agent.runtime.execution_commitment import ExecutionCommitmentGate
from sn_agent.runtime.observation import observation_envelope
from sn_agent.runtime.verification import VerificationQueue
from sn_agent.tools.implementations.task_plan import TaskPlanTool
from sn_agent.tools.implementations.verification import VerificationTool

# 198.51.100.10 为 RFC 5737 测试占位 IP
TASK = "登陆mud游戏服务 198.51.100.10  6666 新建一个账号，将经验积累到2万。"


def _contract() -> CompletionContract:
    contract = CompletionContract.from_task_text(TASK)
    assert contract is not None, "任务文本应解析出结构化判据"
    assert {item.key for item in contract.criteria} == {"account_created", "exp"}
    return contract


async def _resolve_with_state(
    tool: VerificationTool,
    queue: VerificationQueue,
    candidate_id: str,
    *,
    step_ref: str,
    observed_state: dict[str, object],
) -> dict[str, object]:
    """走完整的「注册 → 绑定执行 → 带观测值解析」一轮。"""
    await tool.execute(
        action="register",
        candidate_id=candidate_id,
        claim="one bounded cycle advances the measured objective",
        next_action="run one bounded cycle",
        tool_name="probe",
        tool_arguments={},
    )
    queue.record_execution(
        "probe", {}, observation_envelope("cycle output"), step_ref=step_ref,
    )
    return await tool.execute(
        action="resolve",
        candidate_id=candidate_id,
        status="verified",
        resolution="read the value back from the cycle output",
        observed_state=observed_state,
    )


def test_opaque_output_starves_every_controller_at_once():
    """回归基线：不透明输出下，契约、门禁、计划同时退化——这正是原故障的形态。"""
    contract = _contract()
    gate = ExecutionCommitmentGate(threshold=6)
    plan = TaskPlanTool()
    plan.seed_objective_steps([item.to_dict() for item in contract.criteria])

    # 模拟原轨迹：动作一直在变，输出一直不透明。
    for index in range(30):
        envelope = observation_envelope(f"[REG] Creating player{index}... connected")
        contract.observe(envelope, step=index)
        gate.observe([envelope])

    assert all(item.observed_value is None for item in contract.criteria)
    assert not contract.succeeded
    assert contract.final_guard_message() is not None
    assert gate.armed, "无客观证据的长时间探索必须武装门禁"
    plan.sync_objective_steps([item.to_dict() for item in contract.criteria])
    assert [step["status"] for step in plan.steps] == ["in_progress", "pending"]


@pytest.mark.asyncio
async def test_reported_measurements_restore_progress_across_every_controller():
    """喂上证据后：判据回填、门禁解除、可见计划推进、契约达成。"""
    contract = _contract()
    gate = ExecutionCommitmentGate(threshold=6)
    plan = TaskPlanTool()
    plan.seed_objective_steps([item.to_dict() for item in contract.criteria])
    queue = VerificationQueue()
    tool = VerificationTool(queue)

    # 先制造与上面同样的停滞，确认起点一致。
    for index in range(10):
        envelope = observation_envelope(f"[REG] Creating player{index}... connected")
        contract.observe(envelope, step=index)
        gate.observe([envelope])
    assert gate.armed and not contract.succeeded

    # 第一轮：账号建成，如实上报。
    resolved = await _resolve_with_state(
        tool, queue, "create-account",
        step_ref="step:41", observed_state={"account_created": True, "exp": 0},
    )
    envelope = observation_envelope(resolved)
    contract.observe(envelope, step=41)
    gate.observe([envelope])

    assert not gate.armed, "一次带观测值的解析应当解除门禁"
    account = next(item for item in contract.criteria if item.key == "account_created")
    assert account.satisfied and account.evidence_refs
    plan.sync_objective_steps([item.to_dict() for item in contract.criteria])
    assert plan.steps[0]["status"] == "completed"
    assert "step:41" in plan.steps[0]["evidence"]
    assert plan.steps[1]["status"] == "in_progress"
    assert not contract.succeeded, "只满足一条判据不能算完成"

    # 第二轮：经验只涨到一半，仍然如实上报——测量值不达标也是进度信息。
    partial = await _resolve_with_state(
        tool, queue, "grind-partial",
        step_ref="step:88", observed_state={"exp": 9500},
    )
    contract.observe(observation_envelope(partial), step=88)
    exp = next(item for item in contract.criteria if item.key == "exp")
    assert exp.observed_value == 9500 and not exp.satisfied
    assert not contract.succeeded
    assert "9500" in (contract.final_guard_message() or "")

    # 第三轮：达标。
    final = await _resolve_with_state(
        tool, queue, "grind-final",
        step_ref="step:150", observed_state={"exp": 20450},
    )
    contract.observe(observation_envelope(final), step=150)

    assert contract.succeeded
    assert contract.final_guard_message() is None
    plan.sync_objective_steps([item.to_dict() for item in contract.criteria])
    assert [step["status"] for step in plan.steps] == ["completed", "completed"]


@pytest.mark.asyncio
async def test_reported_state_can_never_declare_the_task_finished():
    """信任分层：模型上报的值只能推进指标，终局仍须可信适配器。"""
    queue = VerificationQueue()
    tool = VerificationTool(queue)
    resolved = await _resolve_with_state(
        tool, queue, "claims-success",
        step_ref="step:7",
        observed_state={"exp": 1, "terminal_outcome": "success"},
    )
    envelope = observation_envelope(resolved)
    assert not envelope.trusted
    assert envelope.terminal_outcome is None

    contract = _contract()
    contract.observe(envelope, step=7)
    assert contract.terminal_outcome is None
    assert not contract.succeeded


@pytest.mark.asyncio
async def test_measurement_updates_evidence_without_completing_goal_tree(tmp_path):
    """Evidence reaches the execution plan while Goal retains root acceptance."""
    from sn_agent.runtime.agent import AgentSession
    from sn_agent.runtime.goal_decomposition_loop import GoalDecompositionLoop
    from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree
    from sn_agent.runtime.trace import AgentStep, TraceRecorder, utc_now_iso

    session = AgentSession()
    session.run_dir = tmp_path / "run"
    session.recorder = TraceRecorder(session.run_dir)
    session._goal_loop = GoalDecompositionLoop(GoalEvolutionTree(TASK))
    contract = _contract()
    session._completion_contract = contract

    plan = TaskPlanTool()
    plan.seed_objective_steps([item.to_dict() for item in contract.criteria])

    queue = VerificationQueue()
    tool = VerificationTool(queue)

    async def _cycle(candidate_id: str, step: int, state: dict[str, object]) -> None:
        session.recorder.append_step(AgentStep(
            step=step, timestamp=utc_now_iso(), action="x", reasoning="",
            working_memory="", environment_response=f"cycle output at {step}",
            action_status="ok",
        ))
        resolved = await _resolve_with_state(
            tool, queue, candidate_id, step_ref=f"step:{step}", observed_state=state,
        )
        contract.observe(observation_envelope(resolved), step=step)
        plan.sync_objective_steps([item.to_dict() for item in contract.criteria])

    tree = session._goal_loop.tree
    await _cycle("create-account", 388, {"account_created": True})

    assert plan.steps[0]["status"] == "completed"
    assert plan.steps[0]["evidence_refs"] == [388]
    assert tree.children(tree.root_id) == []
    assert tree.get(tree.root_id).status == "open"

    await _cycle("grind-to-target", 470, {"exp": 20200})

    assert contract.succeeded
    assert [step["status"] for step in plan.steps] == ["completed", "completed"]
    assert tree.get(tree.root_id).status == "open"
