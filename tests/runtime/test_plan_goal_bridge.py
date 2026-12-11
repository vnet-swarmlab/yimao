from sn_agent.runtime.evidence_verifier import EvidenceVerification
from sn_agent.runtime.goal_decomposition_loop import GoalDecompositionLoop
from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree
from sn_agent.runtime.plan_goal_bridge import PlanGoalBridge


def _bridge():
    loop = GoalDecompositionLoop(GoalEvolutionTree("顶层任务"))
    return loop, PlanGoalBridge(loop)


_VERIFIED = EvidenceVerification(True, ("step:1",), "trace references verified")


def test_in_progress_plan_step_becomes_goal_focus():
    loop, bridge = _bridge()

    result = bridge.sync(
        [
            {"step": "恢复精气", "status": "completed", "evidence": "精气 100"},
            {"step": "学习剑法", "status": "in_progress"},
            {"step": "验证等级", "status": "pending"},
        ],
        step_number=8,
        evidence_verifications={0: _VERIFIED},
    )

    focus = loop.tree.focus()
    assert focus is not None
    assert focus.description == "学习剑法"
    assert result.focus_changed is True
    assert len(loop.tree.active_chain()) == 2
    completed = next(node for node in loop.tree.all_goals() if node.description == "恢复精气")
    assert completed.status == "completed"
    assert completed.evidence


def test_replanning_supersedes_missing_open_step_without_deleting_history():
    loop, bridge = _bridge()
    bridge.sync(
        [
            {"step": "旧路线", "status": "in_progress"},
            {"step": "旧验证", "status": "pending"},
        ],
        step_number=1,
    )

    result = bridge.sync(
        [{"step": "新路线", "status": "in_progress"}],
        step_number=2,
    )

    statuses = {node.description: node.status for node in loop.tree.all_goals()}
    assert statuses["旧路线"] == "superseded"
    assert statuses["旧验证"] == "superseded"
    assert statuses["新路线"] == "open"
    assert len(result.superseded_goal_ids) == 2


def test_repeated_identical_plan_does_not_report_focus_change():
    _, bridge = _bridge()
    steps = [{"step": "学习剑法", "status": "in_progress"}]

    first = bridge.sync(steps, step_number=1)
    second = bridge.sync(steps, step_number=2)

    assert first.focus_changed is True
    assert second.focus_changed is False
    assert second.changed is False


def test_terminal_step_text_reused_as_active_creates_new_goal():
    loop, bridge = _bridge()
    bridge.sync(
        [{"step": "执行训练", "status": "completed", "evidence": "完成一轮"}],
        step_number=1,
        evidence_verifications={0: _VERIFIED},
    )

    bridge.sync(
        [{"step": "执行训练", "status": "in_progress"}],
        step_number=2,
    )

    matching = [node for node in loop.tree.all_goals() if node.description == "执行训练"]
    assert len(matching) == 2
    assert {node.status for node in matching} == {"completed", "open"}
    assert loop.tree.focus().status == "open"


def test_completed_report_and_verification_status_are_separate():
    loop, bridge = _bridge()

    result = bridge.sync(
        [{"step": "执行训练", "status": "completed", "evidence": "完成一轮"}],
        step_number=1,
    )

    node = next(node for node in loop.tree.all_goals() if node.description == "执行训练")
    assert node.status == "completed"
    assert node.verification_status == "unverified"
    assert "未验证完成声明" in node.evidence[0]
    assert result.completed == ()


def test_blocked_focus_moves_to_remaining_open_plan_step():
    loop, bridge = _bridge()
    bridge.sync(
        [
            {"step": "等待资源", "status": "in_progress"},
            {"step": "替代路线", "status": "pending"},
        ],
        step_number=1,
    )

    bridge.sync(
        [
            {
                "step": "等待资源",
                "status": "blocked",
                "retry_when": "资源恢复",
            },
            {"step": "替代路线", "status": "pending"},
        ],
        step_number=2,
    )

    assert loop.tree.focus().description == "替代路线"
