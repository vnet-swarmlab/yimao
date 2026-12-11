"""Stage dispatch, incremental growth, and evidence-backed parent acceptance."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.dashboard import build_dashboard_data
from sn_agent.runtime.goal.goal_agent import (
    GoalAgent,
    GoalDecision,
    GoalExpansion,
    InitialGoalPlan,
    ParentGoalCompletion,
)
from sn_agent.runtime.goal.goal_evolution_tree import GoalEvolutionTree
from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
from sn_agent.runtime.goal.initial_planning import plan_initial_subgoals
from sn_agent.runtime.goal.model_goal_reviewer import review_goal_with_model
from sn_agent.runtime.goal.observation_store import StoredEvidence, StoredObservation
from sn_agent.runtime.trace import AgentStep


def _session(*responses):
    class Provider:
        def __init__(self):
            self.responses = iter(responses)
            self.messages = []

        async def chat_stream_with_retry(self, messages, **kwargs):
            self.messages.append(messages)
            return SimpleNamespace(content=json.dumps(next(self.responses), ensure_ascii=False))

    return SimpleNamespace(
        _provider=Provider(),
        config=SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(
            model="test-model", provider_retry_mode="never",
        ))),
    )


def _expansion(description, parent_id, local_id, goal_type="current"):
    return dict(description=description, parent_id=parent_id, local_id=local_id,
                goal_type=goal_type, relation="requires")


def _review(step, child=None, *, final=False, parents=()):
    return dict(
        outcome="root_completed" if final else "completed",
        current_goal_status="satisfied", reflection="本阶段结果已验证",
        completion_evidence_refs=[f"step:{step}"],
        new_subgoals=[child] if child else [],
        parent_completions=list(parents),
    )


@pytest.mark.asyncio
async def test_arrival_first_piece_then_total_twenty_stay_under_one_task(tmp_path):
    session = _session(
        dict(planning_summary="先验证到达，再根据店内证据推进制作流程", new_subgoals=[
            _expansion("累计交付二十件衣服", "g0", "tailoring", "phase"),
            _expansion("到达成衣店并找到师傅", "tailoring", "arrival"),
        ]),
        _review(1, _expansion("完成第一件并验证领活、交付和计数流程", "g1", "first")),
        _review(2, _expansion("累计交付二十件，包括已完成的第一件", "g1", "total")),
        _review(3, final=True, parents=[dict(
            goal_id="g1", reflection="师傅确认累计交付二十件，覆盖父任务完整标准",
            evidence_refs=["step:3"],
        )]),
    )
    plan = await plan_initial_subgoals(session, "累计交付二十件衣服")
    received = []

    async def execute(authorization):
        received.append(authorization)
        step = len(received)
        # The first two child completions must not close the enclosing task.
        assert orchestrator.goal_agent.runtime.tree.get("g1").status == "open"
        evidence = ["已到店，师傅可发活", "已领活制作交付，计数为1", "师傅确认累计交付20件"][step - 1]
        orchestrator.recorder.append_step(AgentStep(
            step=step, timestamp=f"2026-09-08T00:00:0{step}Z", action="exec",
            reasoning="", working_memory="", environment_response=evidence, action_status="success",
        ))
        return evidence, (f"step:{step}",), {}

    orchestrator = GoalActionOrchestrator.for_task(
        "累计交付二十件衣服", run_dir=tmp_path, action_executor=execute,
        async_decide=lambda goal, observation: review_goal_with_model(session, goal, observation),
    )
    await orchestrator.start("累计交付二十件衣服", initial_subgoals=plan)
    await orchestrator.run_until_pause()

    tree = orchestrator.goal_agent.runtime.tree
    assert [item.instruction for item in received] == [
        "到达成衣店并找到师傅", "完成第一件并验证领活、交付和计数流程", "累计交付二十件，包括已完成的第一件",
    ]
    assert all([node.goal_id for node in item.active_goal_branch][:2] == ["g0", "g1"] for item in received)
    assert len(tree.all_goals()) == 5
    assert all(node.status == "completed" for node in tree.all_goals())
    assert tree.get("g1").verification_status == "verified"
    assert "step:3" in tree.get("g1").evidence[-1]
    loaded = GoalEvolutionTree.from_dict(json.loads((tmp_path / "goal_state.json").read_text())["tree"])
    assert loaded.get("g1").goal_type == "phase"
    assert loaded.get("g4").parent_id == "g1"
    journal = [json.loads(line) for line in (tmp_path / "goal_reflections.jsonl").read_text().splitlines()]
    assert journal[-1]["parent_completions"][0]["goal_id"] == "g1"
    parent_view = next(item for item in build_dashboard_data(tmp_path)["goals"] if item["id"] == "g1")
    assert parent_view["reflections"][0]["reflection"] == "师傅确认累计交付二十件，覆盖父任务完整标准"


@pytest.mark.asyncio
async def test_simple_initial_result_needs_no_extra_phase(tmp_path):
    session = _session(dict(planning_summary="这是一个已经明确的可验证结果", new_subgoals=[
        _expansion("确认服务端口是否连通", "g0", "connection"),
    ]))
    plan = await plan_initial_subgoals(session, "确认服务端口是否连通")
    goal = GoalAgent.for_task("确认服务端口是否连通", run_dir=tmp_path, handoff=HandoffCoordinator())
    leaf = goal.prepare_initial_goal(plan)
    assert leaf.goal_type == "current"
    assert leaf.parent_id == "g0"
    assert len(goal.runtime.tree.all_goals()) == 2


@pytest.mark.asyncio
async def test_initial_model_repairs_multiple_currents_before_installation(tmp_path):
    invalid = dict(planning_summary="错误地同时派发两个目标", new_subgoals=[
        _expansion("到达店铺", "g0", "arrive"), _expansion("制作衣服", "g0", "make"),
    ])
    valid = dict(planning_summary="先到达", new_subgoals=[
        _expansion("到达店铺", "g0", "arrive"),
    ])
    session = _session(invalid, valid)
    plan = await plan_initial_subgoals(session, "制作衣服")
    assert len(session._provider.messages) == 2
    assert len(plan.expansions) == 1


def _hierarchy(tmp_path):
    goal = GoalAgent.for_task("完成拜师及后续任务", run_dir=tmp_path, handoff=HandoffCoordinator())
    plan = InitialGoalPlan("先到达", (), expansions=(
        GoalExpansion("成功加入门派", "g0", local_id="join"),
        GoalExpansion("到达门派", "join", local_id="arrival", is_current=True),
    ))
    leaf = goal.prepare_initial_goal(plan)
    authorization = goal.dispatch(leaf.goal_id, leaf.description)
    observation = StoredObservation("report", authorization.authorization_id, "已到达门派", {}, (
        StoredEvidence("step:1", True, "exists"),
    ))
    return goal, observation


def test_arrival_completion_keeps_parent_open_and_does_not_redispatch_it(tmp_path):
    goal, observation = _hierarchy(tmp_path)
    review = goal.receive_observation(observation, decision=GoalDecision.completed(
        "已到达，但收徒条件未知", completion_evidence_refs=("step:1",),
    ))
    assert goal.runtime.tree.get("g2").status == "completed"
    assert goal.runtime.tree.get("g1").status == "open"
    assert review.next_goal_id is None
    with pytest.raises(ValueError, match="phase"):
        goal.dispatch("g1", "成功加入门派")


@pytest.mark.parametrize("claim", [
    ParentGoalCompletion("g0", "根目标", ("step:1",)),
    ParentGoalCompletion("g99", "未知目标", ("step:1",)),
    ParentGoalCompletion("g2", "当前叶子不是父目标", ("step:1",)),
    ParentGoalCompletion("g1", "无证据", ()),
    ParentGoalCompletion("g1", "伪造引用", ("step:999",)),
    ParentGoalCompletion("g1", "", ("step:1",)),
])
def test_invalid_parent_completion_does_not_mutate_tree(tmp_path, claim):
    goal, observation = _hierarchy(tmp_path)
    before = goal.runtime.tree.to_dict()
    decision = replace(GoalDecision.completed("当前阶段已满足"), parent_completions=(claim,))
    with pytest.raises(ValueError, match="parent_completions"):
        goal.receive_observation(observation, decision=decision)
    assert goal.runtime.tree.to_dict() == before


def test_parent_completion_cannot_leave_an_unfinished_child(tmp_path):
    goal, observation = _hierarchy(tmp_path)
    goal.runtime.tree.add_goal("查明收徒条件", "g1", "requires")
    before = goal.runtime.tree.to_dict()
    decision = replace(GoalDecision.completed("已到达"), parent_completions=(
        ParentGoalCompletion("g1", "声称父任务完成", ("step:1",)),
    ))
    with pytest.raises(ValueError, match="unfinished child"):
        goal.receive_observation(observation, decision=decision)
    assert goal.runtime.tree.to_dict() == before


def test_root_completion_requires_explicit_phase_acceptance(tmp_path):
    goal, observation = _hierarchy(tmp_path)
    before = goal.runtime.tree.to_dict()
    with pytest.raises(ValueError, match="未处理目标：g1"):
        goal.receive_observation(observation, decision=GoalDecision.root_completed("任务全部完成"))
    assert goal.runtime.tree.to_dict() == before


@pytest.mark.asyncio
async def test_parent_acceptance_can_advance_to_next_task_with_its_own_child(tmp_path):
    goal, observation = _hierarchy(tmp_path)
    goal.runtime.tree.get("g2").description = "完成拜师并验证门派身份"
    observation = replace(observation, summary="拜师成功，门派字段已变为峨嵋")
    payload = _review(1, parents=[dict(
        goal_id="g1", reflection="门派身份验证覆盖加入门派的完成标准", evidence_refs=["step:1"],
    )])
    payload["new_subgoals"] = [
        _expansion("累计制作二十件", "g0", "tailoring", "phase"),
        _expansion("到达成衣店", "tailoring", "arrival"),
    ]
    decision = await review_goal_with_model(_session(payload), goal, observation)
    review = goal.receive_observation(observation, decision=decision)
    assert goal.runtime.tree.get("g1").status == "completed"
    assert goal.runtime.tree.get("g2").status == "completed"
    assert goal.runtime.tree.get("g0").status == "open"
    assert goal.runtime.tree.get(review.next_goal_id).description == "到达成衣店"
    assert goal.runtime.tree.get(review.next_goal_id).parent_id == "g3"
    assert review.parent_completions == decision.parent_completions


def test_multiple_parent_levels_are_accepted_in_one_review(tmp_path):
    goal = GoalAgent.for_task("完成任务", run_dir=tmp_path, handoff=HandoffCoordinator())
    leaf = goal.prepare_initial_goal(InitialGoalPlan("分阶段验证", (), expansions=(
        GoalExpansion("完整父任务", "g0", local_id="outer"),
        GoalExpansion("需要独立验收的内层阶段", "outer", local_id="inner"),
        GoalExpansion("最后一项验证", "inner", local_id="check", is_current=True),
    )))
    authorization = goal.dispatch(leaf.goal_id, leaf.description)
    observation = StoredObservation("report", authorization.authorization_id, "全部标准已验证", {}, (
        StoredEvidence("step:1", True, "exists"),
    ))
    decision = replace(GoalDecision.root_completed("终极任务已达成"), parent_completions=(
        ParentGoalCompletion("g1", "父任务全部标准的独立验收", ("step:1",)),
        ParentGoalCompletion("g2", "内层阶段标准的独立验收", ("step:1",)),
    ))
    review = goal.receive_observation(observation, decision=decision)
    assert review.kind == "completed_root"
    assert all(node.status == "completed" for node in goal.runtime.tree.all_goals())


@pytest.mark.asyncio
async def test_phase_dispatch_is_repaired_by_model_before_any_mutation(tmp_path):
    goal, observation = _hierarchy(tmp_path)
    invalid = _review(1)
    invalid.update(next_goal_id="g1", next_instruction="成功加入门派")
    session = _session(invalid, _review(1, _expansion("确认收徒条件", "g1", "rules")))
    before = goal.runtime.tree.to_dict()
    decision = await review_goal_with_model(session, goal, observation)
    assert len(session._provider.messages) == 2
    assert goal.runtime.tree.to_dict() == before
    review = goal.receive_observation(observation, decision=decision)
    assert goal.runtime.tree.get(review.next_goal_id).parent_id == "g1"
    assert goal.runtime.tree.get("g1").status == "open"


def test_old_tree_loads_without_goal_type_and_nested_initial_plan_is_atomic(tmp_path):
    legacy = GoalEvolutionTree("任务").to_dict()
    for node in legacy["nodes"]:
        node.pop("goal_type")
    assert GoalEvolutionTree.from_dict(legacy).get("g0").goal_type == "current"
    goal = GoalAgent.for_task("任务", run_dir=tmp_path, handoff=HandoffCoordinator())
    before = goal.runtime.tree.to_dict()
    bad_plan = InitialGoalPlan("错误父节点", (), expansions=(
        GoalExpansion("父任务", "g0", local_id="phase"),
        GoalExpansion("当前阶段", "missing", local_id="child", is_current=True),
    ))
    with pytest.raises(ValueError, match="parent_id"):
        goal.prepare_initial_goal(bad_plan)
    assert goal.runtime.tree.to_dict() == before


@pytest.mark.asyncio
async def test_reflected_stage_sequence_is_installed_once_and_dispatched_in_order(tmp_path):
    task = "完成完整流程并累计验证十次成功结果"
    stages = ["恢复必要运行条件", "取得可用访问路径", "完整验证一次流程", "累计验证十次成功结果"]
    reflection = "当前缺少运行条件；先恢复条件，再取得访问路径，验证一次流程后累计十次。"
    responses = [dict(
        outcome="continue", current_goal_status="needs_more_evidence", reflection=reflection,
        new_subgoals=[_expansion(stage, "g1", f"stage_{i}", "current" if i == 0 else "pending")
                      for i, stage in enumerate(stages)],
    )]
    for i in range(3):
        responses.append(dict(_review(i + 2), next_goal_id=f"g{i + 3}", next_instruction=stages[i + 1]))
    responses.append(_review(5, final=True, parents=[dict(
        goal_id="g1", reflection="完整流程和十次成功结果均已验证", evidence_refs=["step:5"],
    )]))
    session = _session(*responses)
    received = []

    async def execute(authorization):
        received.append(authorization)
        step = len(received)
        tree = orchestrator.goal_agent.runtime.tree
        if step > 1:
            assert len(tree.all_goals()) == 6  # Future stages are reused, never duplicated.
            assert tree.get("g1").description == task
            assert tree.get("g1").status == "open"
            assert tree.get("g1").goal_type == "phase"
            assert tree.focused_goal_id == authorization.goal_id
            assert all(tree.get(f"g{i}").status == "open" for i in range(step, 6))
        evidence = "运行条件缺失，访问路径和完整流程仍待验证" if step == 1 else f"{stages[step - 2]}：已验证"
        orchestrator.recorder.append_step(AgentStep(
            step=step, timestamp=f"2026-09-08T00:00:0{step}Z", action="exec", reasoning="",
            working_memory="", environment_response=evidence, action_status="success",
        ))
        return evidence, (f"step:{step}",), {}

    orchestrator = GoalActionOrchestrator.for_task(
        task, run_dir=tmp_path, action_executor=execute,
        async_decide=lambda goal, observation: review_goal_with_model(session, goal, observation),
    )
    await orchestrator.start(task, initial_subgoals=[task])
    await orchestrator.run_until_pause()
    assert [item.instruction for item in received] == [task, *stages]
    assert [item.goal_id for item in received] == ["g1", "g2", "g3", "g4", "g5"]
    assert len(session._provider.messages) == 5
    assert all(node.status == "completed" for node in orchestrator.goal_agent.runtime.tree.all_goals())
    journal = [json.loads(line) for line in (tmp_path / "goal_reflections.jsonl").read_text().splitlines()]
    assert journal[0]["reflection"] == reflection


@pytest.mark.asyncio
async def test_initial_pending_stage_survives_tree_reload_without_taking_focus(tmp_path):
    session = _session(dict(planning_summary="先准备，再验证", new_subgoals=[
        _expansion("完整流程验收", "g0", "phase", "phase"),
        _expansion("恢复运行条件", "phase", "prepare"),
        _expansion("验证流程结果", "phase", "verify", "pending"),
    ]))
    plan = await plan_initial_subgoals(session, "完整流程验收")
    goal = GoalAgent.for_task("完整流程验收", run_dir=tmp_path, handoff=HandoffCoordinator())
    leaf = goal.prepare_initial_goal(plan)
    goal.dispatch(leaf.goal_id, leaf.description)
    loaded = GoalEvolutionTree.from_dict(json.loads((tmp_path / "goal_state.json").read_text())["tree"])
    assert leaf.goal_id == loaded.focused_goal_id == "g2"
    assert loaded.get("g3").description == "验证流程结果"
    assert loaded.get("g3").goal_type == "pending"  # still marked as planned ahead after a reload
    assert loaded.get("g3").status == "open"
    goal.dispatch("g3", "验证流程结果")
    assert goal.runtime.tree.get("g3").goal_type == "current"


def test_pending_cannot_be_a_phase_parent_and_rejection_is_atomic(tmp_path):
    goal = GoalAgent.for_task("完整流程验收", run_dir=tmp_path, handoff=HandoffCoordinator())
    before = goal.runtime.tree.to_dict()
    plan = InitialGoalPlan("错误地把父阶段标为具体阶段", (), expansions=(
        GoalExpansion("完整流程", "g0", local_id="parent", is_pending=True),
        GoalExpansion("恢复条件", "parent", local_id="child", is_current=True),
    ))
    with pytest.raises(ValueError, match="pending must be a concrete leaf"):
        goal.prepare_initial_goal(plan)
    assert goal.runtime.tree.to_dict() == before
