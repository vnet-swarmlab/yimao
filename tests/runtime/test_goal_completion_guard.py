"""Core completion checks guard Goal success without gating ordinary handoffs."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from sn_agent.runtime.completion_contract import CompletionContract
from sn_agent.runtime.external_task_state import ExternalTaskTracker
from sn_agent.runtime.goal.action_agent_session import ActionAgentSession
from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.decision_conflict import GoalDecisionConflict
from sn_agent.runtime.goal.goal_agent import (
    GoalDecision,
    GoalExpansion,
    InitialGoalPlan,
    ParentGoalCompletion,
)
from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
from sn_agent.runtime.goal.observation_store import StoredEvidence, StoredObservation
from sn_agent.runtime.observation import TRUSTED_ADAPTER, observation_envelope
from sn_agent.runtime.trace import TraceRecorder
from sn_agent.runtime.verification import VerificationQueue


def _action(tmp_path):
    session = SimpleNamespace(
        run_dir=tmp_path, recorder=TraceRecorder(tmp_path), _completion_contract=None,
        _verification_queue=VerificationQueue(tmp_path / "verification.json", max_final_deferrals=1),
        _task_runtime=None, registry=SimpleNamespace(get=lambda name: None, register=lambda tool: None, external_tasks=ExternalTaskTracker(tmp_path / "external.json")),
    )
    return ActionAgentSession(session, HandoffCoordinator())


def _block(action, condition):
    session = action.session
    if condition in {"contract", "terminal_failure"}:
        session._completion_contract = CompletionContract(requires_terminal_evidence=True)
        if condition == "terminal_failure":
            session._completion_contract.observe(observation_envelope(
                {"terminal_outcome": "failure", "state": {"finished": False}}, source=TRUSTED_ADAPTER,
            ), step=1)
    elif condition == "verification":
        session._verification_queue.register({
            "id": "check-result", "claim": "结果可能满足完整标准", "next_action": "核实最终结果",
        })
    elif condition == "external":
        session.registry.external_tasks.observe({
            "task_lifecycle": {"id": "external-job", "status": "running", "summary": "任务仍在运行"},
        })


def _resolve(action):
    session = action.session
    if session._completion_contract:
        session._completion_contract.observe(observation_envelope(
            {"terminal_outcome": "success", "state": {"finished": True}}, source=TRUSTED_ADAPTER,
        ), step=2)
    session._verification_queue.resolve("check-result", "verified", resolution="结果已有验证证据")
    session.registry.external_tasks.observe({
        "task_lifecycle": {"id": "external-job", "status": "completed"},
    })


async def _start(action):
    orchestrator = GoalActionOrchestrator.for_task(
        "验收完整结果", run_dir=action.session.run_dir, action_executor=action.execute,
    )
    authorization = await orchestrator.start("验收完整结果", initial_subgoals=InitialGoalPlan(
        "分阶段验收", (), expansions=(
            GoalExpansion("完整结果", "g0", local_id="phase"),
            GoalExpansion("核实最后一项结果", "phase", local_id="leaf", is_current=True),
        ),
    ))
    observation = StoredObservation("report", authorization.authorization_id, "结果已核实", {}, (
        StoredEvidence("step:2", True, "trace exists"),
    ))
    decision = replace(GoalDecision.root_completed(
        "模型认为终极目标已满足", completion_evidence_refs=("step:2",), raw_model_response="original decision",
    ), parent_completions=(ParentGoalCompletion("g1", "完整标准已验证", ("step:2",)),))
    return orchestrator, observation, decision


@pytest.mark.asyncio
@pytest.mark.parametrize("condition, reason", [
    ("contract", "Completion contract"), ("terminal_failure", "失败终局"),
    ("verification", "check-result"), ("external", "external-job"),
])
async def test_blocked_root_keeps_entire_branch_until_checks_pass(tmp_path, condition, reason):
    action = _action(tmp_path)
    _block(action, condition)
    orchestrator, observation, decision = await _start(action)
    goal = orchestrator.goal_agent
    before = goal.runtime.tree.to_dict()
    persisted = (tmp_path / "goal_state.json").read_bytes()
    with pytest.raises(GoalDecisionConflict) as error:
        goal.receive_observation(observation, decision=decision)
    assert reason in str(error.value)
    assert error.value.conflicts[0]["code"] == "root_completion_guard"
    assert goal.runtime.tree.to_dict() == before
    assert (tmp_path / "goal_state.json").read_bytes() == persisted
    _resolve(action)
    # Passing core checks alone cannot close any goal.
    assert goal.runtime.tree.to_dict() == before
    review = goal.receive_observation(observation, decision=decision)
    assert review.kind == "completed_root"
    assert all(node.status == "completed" for node in goal.runtime.tree.all_goals())


@pytest.mark.asyncio
async def test_core_guard_does_not_block_ordinary_stage_completion(tmp_path):
    action = _action(tmp_path)
    _block(action, "external")
    orchestrator, observation, _ = await _start(action)
    review = orchestrator.goal_agent.receive_observation(observation, decision=GoalDecision.completed(
        "当前阶段已完成，后续独立验收", completion_evidence_refs=("step:2",),
        expansions=(GoalExpansion("核实外部任务最终状态", "g1", local_id="next", is_current=True),),
    ))
    assert review.kind == "completed"
    assert orchestrator.goal_agent.runtime.tree.get("g2").status == "completed"
    assert orchestrator.goal_agent.runtime.tree.get("g0").status == "open"


def test_all_blockers_are_reported_without_exhausting_verification_guard(tmp_path):
    action = _action(tmp_path)
    for condition in ("contract", "verification", "external"):
        _block(action, condition)
    queue = action.session._verification_queue
    for _ in range(8):
        message = action.root_completion_guard()
        assert all(reason in message for reason in ("Completion contract", "check-result", "external-job"))
    assert queue._final_deferrals == 0
    queue.final_guard_message()
    assert queue.final_guard_message() is None  # Ordinary Action finalization allowance is exhausted.
    assert "check-result" in action.root_completion_guard()


@pytest.mark.asyncio
async def test_resume_binds_guard_to_restored_live_session(tmp_path):
    action = _action(tmp_path)
    _block(action, "external")
    _, observation, decision = await _start(action)
    restored_action = _action(tmp_path)
    restored = GoalActionOrchestrator.resume_live(restored_action)
    assert restored.goal_agent.root_completion_guard.__self__ is restored_action
    with pytest.raises(GoalDecisionConflict, match="external-job"):
        restored.goal_agent.receive_observation(observation, decision=decision)
    _resolve(restored_action)
    assert restored.goal_agent.receive_observation(observation, decision=decision).kind == "completed_root"


@pytest.mark.asyncio
async def test_no_active_contract_adds_no_inferred_completion_condition(tmp_path):
    action = _action(tmp_path)
    orchestrator, observation, decision = await _start(action)
    assert action.session._completion_contract is None
    assert action.root_completion_guard() is None
    assert orchestrator.goal_agent.receive_observation(observation, decision=decision).kind == "completed_root"


def test_criteria_nothing_ever_reported_do_not_block_root_completion(tmp_path):
    """账号已创建 is parsed from the task text, but no game receipt reports it: run 7b103c wrote
    a verify_final.py only to print account_created=true."""
    action = _action(tmp_path)
    contract = CompletionContract.from_task_text("创建一个新的账号，经验达到 5000")
    action.session._completion_contract = contract
    assert action.root_completion_guard() is None
    next(item for item in contract.criteria if item.key == "exp").observe({"exp": 120})
    message = action.root_completion_guard()
    assert "经验" in message or "exp" in message
    assert "账号已创建" not in message

    # Once all observable criteria are met with evidence, unobservable criteria must not keep blocking.
    contract.observe(observation_envelope({"state": {"exp": 5000}}, source=TRUSTED_ADAPTER), step=5)
    assert action.root_completion_guard() is None
