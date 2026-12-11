import asyncio
import json

import pytest

from sn_agent.runtime.goal.action_handoff import (
    ActionHandoffState,
)
from sn_agent.runtime.goal.goal_agent import GoalDecision, GoalExpansion
from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
from sn_agent.runtime.trace import AgentStep


class _RecordingAction:
    def __init__(self):
        self.events = []
        self.recorder = None

    async def execute(self, authorization):
        self.events.append(("execute", authorization.goal_id))
        self.recorder.append_step(AgentStep(
            step=1,
            timestamp="2026-09-17T00:00:00Z",
            action="exec",
            reasoning="",
            working_memory="old goal context",
            environment_response="verified old-goal result",
            action_status="success",
        ))
        return "旧目标已验证", ("step:1",), {}

    def on_dispatch(self, authorization):
        self.events.append(("dispatch", authorization.goal_id))

@pytest.mark.asyncio
async def test_goal_switch_dispatches_next_goal_without_memory_gate(tmp_path):
    action = _RecordingAction()
    orchestrator = GoalActionOrchestrator.for_task(
        "完成两个阶段",
        run_dir=tmp_path,
        action_executor=action.execute,
        decide=lambda _observation: GoalDecision.completed(
            "第一阶段完成",
            expansions=(GoalExpansion(
                "完成第二阶段", "g0", "follows",
                local_id="next", is_current=True,
            ),),
            next_instruction="完成第二阶段",
            completion_evidence_refs=("step:1",),
        ),
    )
    action.recorder = orchestrator.recorder
    await orchestrator.start("开始", initial_subgoals=["完成第一阶段"])

    await orchestrator.run_action_turn()

    assert action.events == [
        ("dispatch", "g1"),
        ("execute", "g1"),
        ("dispatch", "g2"),
    ]
    assert orchestrator.handoff.active_task.goal_id == "g2"
    assert orchestrator.latest_review.kind == "dispatch"

@pytest.mark.asyncio
async def test_action_report_is_reviewed_automatically_before_waiting(tmp_path):
    """A handoff is incomplete until Goal Agent has reflected on its evidence."""
    async def action_executor(_authorization):
        return "已进入扬州", ("step:1",), {}

    calls = []
    orchestrator = GoalActionOrchestrator.for_task(
        "进入扬州",
        run_dir=tmp_path,
        action_executor=action_executor,
        decide=lambda observation: (
            calls.append(observation.report_id) or GoalDecision.ask("继续确认任务状态")
        ),
    )
    await orchestrator.start("进入扬州", {"exec"}, initial_subgoals=["进入扬州"])
    orchestrator.recorder.append_step(AgentStep(
        step=1, timestamp="2026-09-02T00:00:00Z", action="exec", reasoning="",
        working_memory="", environment_response="扬州", action_status="success",
    ))

    await orchestrator.run_action_turn()

    assert calls
    assert orchestrator.latest_review is not None
    assert orchestrator.latest_review.kind == "ask"
    assert orchestrator.handoff.state is ActionHandoffState.WAITING_FOR_USER


@pytest.mark.asyncio
async def test_resume_waiting_for_user_preserves_hard_boundary(tmp_path):
    async def action_executor(_authorization):
        return "需要选择", (), {}

    original = GoalActionOrchestrator.for_task(
        "长期目标",
        run_dir=tmp_path,
        action_executor=action_executor,
        decide=lambda _observation: GoalDecision.ask(
            "需要用户选择", question="选择哪条路线？",
        ),
    )
    await original.start("开始", initial_subgoals=["确认路线"])
    await original.run_action_turn()

    restored = GoalActionOrchestrator.load(
        tmp_path, action_executor=action_executor,
    )
    reports = await restored.resume_until_pause()

    assert reports == []
    assert restored.latest_review is not None
    assert restored.latest_review.kind == "ask"
    assert restored.latest_review.question == "选择哪条路线？"
    assert restored.handoff.state is ActionHandoffState.WAITING_FOR_USER


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "reload"])
@pytest.mark.parametrize("interruption", ["cancel", "error"])
async def test_interrupted_goal_review_resumes_saved_report_without_repeating_action(
    tmp_path, restart, interruption,
):
    executed = []
    reviewed = []
    entered_review = asyncio.Event()

    async def execute(authorization):
        executed.append(authorization.authorization_id)
        step = len(executed)
        original.recorder.append_step(AgentStep(
            step=step, timestamp=f"2026-09-08T00:00:0{step}Z", action="exec", reasoning="",
            working_memory="", environment_response=f"已验证结果 {step}", action_status="success",
        ))
        return f"已验证结果 {step}", (f"step:{step}",), {}

    async def review(_goal, observation):
        reviewed.append(observation.report_id)
        if len(reviewed) == 1:
            return GoalDecision.continue_goal("尚需继续验证", next_instruction="验证完整结果")
        entered_review.set()
        if interruption == "error":
            raise RuntimeError("review transport interrupted")
        await asyncio.Future()

    original = GoalActionOrchestrator.for_task(
        "验证完整结果", run_dir=tmp_path, action_executor=execute, async_decide=review,
    )
    await original.start("验证完整结果", initial_subgoals=["验证完整结果"])
    await original.run_action_turn()
    assert original.latest_review.authorization is not None
    saved_tree = (tmp_path / "goal_state.json").read_bytes()
    turn = asyncio.create_task(original.run_action_turn())
    try:
        await asyncio.wait_for(entered_review.wait(), timeout=2)
    finally:
        if not turn.done():
            turn.cancel()
        with pytest.raises(asyncio.CancelledError if interruption == "cancel" else RuntimeError):
            await turn

    state = json.loads((tmp_path / "action_handoff.json").read_text())
    report_id = reviewed[-1]
    assert state["state"] == "waiting_for_goal"
    assert state["latest_report"]["report_id"] == report_id
    assert state["latest_report"]["authorization_id"] == executed[-1]
    assert (tmp_path / "goal_state.json").read_bytes() == saved_tree
    assert original.latest_review is None  # A previous dispatch cannot stand in for this review.

    async def finish(_goal, observation):
        assert observation.report_id == report_id
        assert observation.summary == "已验证结果 2"
        assert observation.verified_refs == ("step:2",)
        reviewed.append(observation.report_id)
        return GoalDecision.root_completed("完整结果已经验证", completion_evidence_refs=("step:2",))

    if restart:
        restored = GoalActionOrchestrator.load(tmp_path, action_executor=execute, async_decide=finish)
    else:
        restored = original
        restored.async_decide = finish
    assert await restored.resume_until_pause() == []
    assert len(executed) == 2
    assert reviewed[-2:] == [report_id, report_id]
    assert restored.latest_review.kind == "completed_root"
    assert restored.goal_agent.runtime.tree.get("g0").status == "completed"
    assert len((tmp_path / "observations.jsonl").read_text().splitlines()) == 2


@pytest.mark.asyncio
async def test_user_reply_can_replace_root_goal_before_action_resumes(tmp_path):
    async def action_executor(_authorization):
        return "到达需要用户决定的边界", (), {}

    async def replace_goal(goal_agent, _observation, _ask, reply):
        assert reply == "改为完成另一个终极目标"
        return GoalDecision(
            kind="continue",
            reflection="用户明确替换了终极目标",
            next_instruction="验证新目标的第一个结果",
            expansions=(GoalExpansion(
                "验证新目标的第一个结果",
                goal_agent.runtime.tree.root_id,
                "explores",
                local_id="new_current",
                is_current=True,
            ),),
            current_goal_satisfied=False,
            revised_root_goal="完成另一个终极目标",
        )

    orchestrator = GoalActionOrchestrator.for_task(
        "原终极目标", run_dir=tmp_path, action_executor=action_executor,
        decide=lambda _observation: GoalDecision.ask(
            "需要确认是否更换方向", question="是否更换终极目标？",
        ),
        async_resolve_user_reply=replace_goal,
    )
    await orchestrator.start("开始", initial_subgoals=["推进原目标"])
    await orchestrator.run_action_turn()

    review = await orchestrator.review_and_dispatch(instruction="改为完成另一个终极目标")

    tree = orchestrator.goal_agent.runtime.tree
    assert tree.get("g0").description == "完成另一个终极目标"
    assert tree.get("g1").status == "superseded"
    assert tree.root_revisions[0]["before"] == "原终极目标"
    assert review.kind == "dispatch"
    assert review.authorization.root_goal == "完成另一个终极目标"
    assert review.authorization.instruction == "验证新目标的第一个结果"
