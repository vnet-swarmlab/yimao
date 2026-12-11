import pytest

from sn_agent.runtime.goal.action_handoff import (
    ActionAuthorityError,
    ActionHandoffState,
    GoalBranchItem,
    HandoffCoordinator,
)


def test_report_moves_sequence_to_goal_reflection_until_next_current_goal():
    coordinator = HandoffCoordinator()
    authorization = coordinator.authorize(
        "g1", "Find the first-job NPC", allowed_tools={"exec"},
    )

    coordinator.begin_execution()
    report = coordinator.submit_report(
        authorization.authorization_id,
        "Asked the smith; no job clue.",
        evidence_refs=("step:48",),
    )

    assert report.evidence_refs == ("step:48",)
    assert coordinator.state is ActionHandoffState.WAITING_FOR_GOAL
    coordinator.authorize("g1", "Ask the innkeeper", allowed_tools={"exec"})
    assert coordinator.state is ActionHandoffState.CURRENT_GOAL


def test_round_trip_preserves_waiting_report_and_rejects_wrong_authorization():
    """A restart must not accidentally restore environment action authority."""
    coordinator = HandoffCoordinator()
    authorization = coordinator.authorize("g1", "Observe", allowed_tools={"exec"})
    coordinator.submit_report(authorization.authorization_id, "Observed", ("step:3",))

    restored = HandoffCoordinator.from_dict(coordinator.to_dict())

    assert restored.state is ActionHandoffState.WAITING_FOR_GOAL
    assert restored.latest_report is not None
    assert restored.latest_report.summary == "Observed"
    with pytest.raises(ActionAuthorityError, match="Current Goal"):
        restored.submit_report("unknown", "late", ())


def test_current_goal_envelope_does_not_carry_tool_or_budget_restrictions():
    coordinator = HandoffCoordinator()
    current = coordinator.authorize(
        "g1", "Inspect", allowed_tools={"exec"},
        evidence_requirements=("exact evidence",), budget={"steps": 1},
    )

    assert not hasattr(current, "allowed_tools")
    assert not hasattr(current, "evidence_requirements")
    assert not hasattr(current, "budget")
    assert current.to_dict() == {
        "task_id": current.authorization_id,
        "goal_id": "g1",
        "instruction": "Inspect",
        "root_goal": "",
        "internal_task_policy": "",
        "active_goal_branch": [],
        "goal_advisory": "",
        "consultation_context": "",
        "user_guidance": "",
        # 0 = 尚未投递。用户的临时转向是一次性指令，投递后记下步号不再重发。
        "user_guidance_delivered_step": 0,
        "goal_failure_notice": "",
    }


def test_active_goal_branch_round_trips_as_one_continuous_root_to_current_path():
    coordinator = HandoffCoordinator()
    current = coordinator.authorize(
        "g2",
        "当前目标",
        root_goal="终极目标",
        active_goal_branch=(
            GoalBranchItem("g0", "终极目标"),
            GoalBranchItem("g1", "阶段目标", "g0", "follows"),
            GoalBranchItem("g2", "当前目标", "g1", "requires"),
        ),
        goal_advisory="重复流程已验证，可自行评估是否值得自动化。",
        consultation_context="上次咨询原因与 Goal 复盘。",
    )

    restored = HandoffCoordinator.from_dict(coordinator.to_dict())

    assert restored.active_authorization == current
    assert [item.description for item in restored.active_authorization.active_goal_branch] == [
        "终极目标", "阶段目标", "当前目标",
    ]
    assert restored.active_authorization.goal_advisory == "重复流程已验证，可自行评估是否值得自动化。"
    assert restored.active_authorization.consultation_context == "上次咨询原因与 Goal 复盘。"


def test_non_linear_goal_branch_is_rejected():
    coordinator = HandoffCoordinator()

    with pytest.raises(ValueError, match="continuous ancestor path"):
        coordinator.authorize(
            "g2",
            "当前目标",
            active_goal_branch=(
                GoalBranchItem("g0", "终极目标"),
                GoalBranchItem("g2", "当前目标", "另一个父节点", "requires"),
            ),
        )


def test_waiting_for_user_context_round_trips_and_blocks_action_dispatch():
    coordinator = HandoffCoordinator()
    current = coordinator.authorize("g1", "确认世界状态")
    report = coordinator.submit_report(current.authorization_id, "需要用户决定", ("step:1",))
    pending = coordinator.wait_for_user(
        goal_id="g1",
        report_id=report.report_id,
        explanation="世界无法提供这项个人选择",
        question="你希望选择哪一种？",
    )

    restored = HandoffCoordinator.from_dict(coordinator.to_dict())

    assert restored.state is ActionHandoffState.WAITING_FOR_USER
    assert restored.pending_ask == pending
    with pytest.raises(ActionAuthorityError, match="waiting_for_user"):
        restored.authorize("g1", "绕过 Goal 直接继续")
