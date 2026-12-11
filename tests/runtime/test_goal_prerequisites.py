"""Inserted prerequisites must return to the same original goal after Goal review."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.decision_conflict import GoalDecisionConflict
from sn_agent.runtime.goal.goal_agent import GoalAgent, GoalDecision, GoalExpansion
from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
from sn_agent.runtime.goal.model_goal_reviewer import review_goal_with_model
from sn_agent.runtime.goal.observation_store import StoredEvidence, StoredObservation
from sn_agent.runtime.goal.structured_output import StructuredOutputError
from sn_agent.runtime.trace import AgentStep


def _session(*responses):
    class Provider:
        def __init__(self):
            self.responses = iter(responses)
            self.calls = []

        async def chat_stream_with_retry(self, messages, **kwargs):
            self.calls.append(messages)
            return SimpleNamespace(content=json.dumps(next(self.responses), ensure_ascii=False))

    return SimpleNamespace(
        _provider=Provider(), config=SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(
            model="test", provider_retry_mode="never",
        ))),
    )


def _prerequisite(description="角色经验达到至少500", *, goal_type="current"):
    return dict(description=description, parent_id="g1", resume_goal_id="g1",
                relation="requires", local_id="experience", goal_type=goal_type)


def _insert(expansions=None):
    return dict(outcome="continue", current_goal_status="needs_more_evidence",
                reflection="首次制衣尚未完成，师傅明确要求500经验，先补齐这个独立前置条件",
                new_subgoals=expansions or [_prerequisite()])


def _complete(step=2, **extras):
    return dict(outcome="completed", current_goal_status="satisfied", reflection="经验已达到500",
                completion_evidence_refs=[f"step:{step}"], **extras)


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_return", [True, False])
async def test_consult_insert_restore_original_goal_across_process_resume(tmp_path, explicit_return):
    return_fields = dict(next_goal_id="g1", next_instruction="继续做第一件衣服") if explicit_return else {}
    session = _session(
        _insert(),
        _complete(**return_fields),
        dict(outcome="root_completed", current_goal_status="satisfied", reflection="第一件已交付，计数为1",
             completion_evidence_refs=["step:3"]),
    )
    received = []

    async def execute(authorization):
        received.append(authorization)
        step = len(received)
        output = ["师傅拒绝：需要500经验；角色当前经验100", "score：经验500", "师傅确认交付第一件"][step - 1]
        orchestrator.recorder.append_step(AgentStep(
            step=step, timestamp=f"2026-09-08T00:00:0{step}Z", action="exec", reasoning="",
            working_memory="", environment_response=output, action_status="success",
        ))
        return output, (f"step:{step}",), {"report_kind": "consultation" if step == 1 else "handoff"}

    async def decide(goal, observation):
        return await review_goal_with_model(session, goal, observation)
    orchestrator = GoalActionOrchestrator.for_task(
        "完成第一件衣服", run_dir=tmp_path, action_executor=execute, async_decide=decide,
    )
    await orchestrator.start("完成第一件衣服", initial_subgoals=["完成第一件并验证制作、交付和计数"])
    original = orchestrator.handoff.active_authorization
    await orchestrator.run_action_turn()
    tree = orchestrator.goal_agent.runtime.tree
    assert tree.get("g1").status == "blocked"
    assert tree.get("g1").goal_type == "current"
    assert tree.get("g2").resume_goal_id == "g1"
    assert tree.get("g2").parent_id == "g1"
    assert orchestrator.handoff.active_authorization.goal_id == "g2"
    assert orchestrator.latest_review.consultation_escalated
    with pytest.raises(ValueError, match="unfinished prerequisite"):
        orchestrator.goal_agent.dispatch("g1", original.instruction)

    # A new process must retain both the pending condition and the return address.
    orchestrator = GoalActionOrchestrator.load(tmp_path, action_executor=execute, async_decide=decide)
    assert orchestrator.goal_agent.runtime.tree.get("g2").resume_goal_id == "g1"
    await orchestrator.run_action_turn()
    tree = orchestrator.goal_agent.runtime.tree
    assert tree.get("g2").status == "completed"
    assert tree.get("g1").status == "open"
    restored = orchestrator.handoff.active_authorization
    assert restored.goal_id == original.goal_id
    assert restored.instruction == original.instruction
    assert tree.get("g1").description == original.instruction
    assert tree.get("g0").status == "open"
    await orchestrator.run_action_turn()
    assert [item.goal_id for item in received] == ["g1", "g2", "g1"]
    assert len(tree.all_goals()) == 3  # No duplicate "first piece" goal.
    assert tree.get("g1").status == tree.get("g0").status == "completed"


async def _waiting_goal(tmp_path, *, nested=False):
    goal = GoalAgent.for_task("完成首次制衣", run_dir=tmp_path, handoff=HandoffCoordinator())
    original = goal.prepare_initial_goal(["完成首次制衣"])
    auth = goal.dispatch(original.goal_id, original.description)
    observation = StoredObservation("r1", auth.authorization_id, "领活需要500经验", {}, (
        StoredEvidence("step:1", True, "exists"),
    ))
    expansions = [_prerequisite(goal_type="phase" if nested else "current")]
    if nested:
        expansions.append(dict(description="完成经验训练并验证经验500", parent_id="experience",
                               local_id="train", relation="requires", goal_type="current"))
    decision = await review_goal_with_model(_session(_insert(expansions)), goal, observation)
    review = goal.receive_observation(observation, decision=decision)
    auth = goal.dispatch(review.next_goal_id, review.next_instruction)
    return goal, StoredObservation("r2", auth.authorization_id, "经验500", {}, (
        StoredEvidence("step:2", True, "exists"),
    ))


@pytest.mark.asyncio
async def test_no_evidence_cannot_complete_prerequisite_or_resume_original(tmp_path):
    goal, observation = await _waiting_goal(tmp_path)
    observation = replace(observation, evidence=(StoredEvidence("step:2", False, "missing"),))
    decision = await review_goal_with_model(_session(_complete()), goal, observation)
    with pytest.raises(GoalDecisionConflict):
        goal.receive_observation(observation, decision=decision)
    assert goal.runtime.tree.get("g1").status == "blocked"
    assert goal.runtime.tree.get("g2").status == "open"


@pytest.mark.asyncio
async def test_new_prerequisite_keeps_original_waiting_until_both_are_verified(tmp_path):
    goal, observation = await _waiting_goal(tmp_path)
    next_condition = _prerequisite("拥有师傅要求的针线材料")
    next_condition["local_id"] = "materials"
    decision = await review_goal_with_model(_session(_complete(new_subgoals=[next_condition])), goal, observation)
    review = goal.receive_observation(observation, decision=decision)
    assert goal.runtime.tree.get("g2").status == "completed"
    assert goal.runtime.tree.get("g1").status == "blocked"
    assert review.next_goal_id == "g3"
    auth = goal.dispatch(review.next_goal_id, review.next_instruction)
    observation = replace(observation, authorization_id=auth.authorization_id, summary="材料齐全")
    decision = await review_goal_with_model(_session(_complete()), goal, observation)
    review = goal.receive_observation(observation, decision=decision)
    assert review.next_goal_id == "g1"
    assert goal.runtime.tree.get("g1").status == "open"


@pytest.mark.asyncio
async def test_nested_prerequisite_requires_parent_acceptance_before_return(tmp_path):
    goal, observation = await _waiting_goal(tmp_path, nested=True)
    assert goal.runtime.tree.get("g1").goal_type == "current"
    assert goal.runtime.tree.get("g2").goal_type == "phase"
    assert goal.runtime.tree.get("g3").resume_goal_id is None
    decision = await review_goal_with_model(_session(_complete(parent_completions=[dict(
        goal_id="g2", reflection="训练完成且经验面板500，前置完整标准满足", evidence_refs=["step:2"],
    )])), goal, observation)
    review = goal.receive_observation(observation, decision=decision)
    assert review.next_goal_id == "g1"
    assert goal.runtime.tree.get("g1").status == "open"
    assert goal.runtime.tree.get("g2").status == goal.runtime.tree.get("g3").status == "completed"


@pytest.mark.asyncio
async def test_returning_to_original_goal_without_closing_its_prerequisite_phase_is_rejected(tmp_path):
    goal, observation = await _waiting_goal(tmp_path, nested=True)
    observation = replace(observation, extras={"report_kind": "handoff"})  # takes the fast review
    session = _session(_complete(next_goal_id="g1", next_instruction="继续做第一件衣服"), _complete(
        next_goal_id="g1", next_instruction="继续做第一件衣服",
        parent_completions=[dict(goal_id="g2", reflection="经验面板500，前置满足", evidence_refs=["step:2"])],
    ))
    decision = await review_goal_with_model(session, goal, observation)
    assert len(session._provider.calls) == 2
    review = goal.receive_observation(observation, decision=decision)
    assert review.next_goal_id == "g1" and goal.runtime.tree.get("g2").status == "completed"


@pytest.mark.asyncio
async def test_nested_temporary_prerequisites_return_one_level_at_a_time(tmp_path):
    goal, observation = await _waiting_goal(tmp_path)
    nested = {**_prerequisite("掌握经验训练所需技能"), "parent_id": "g2", "resume_goal_id": "g2"}
    decision = await review_goal_with_model(_session(_insert([nested])), goal, observation)
    review = goal.receive_observation(observation, decision=decision)
    assert [goal.runtime.tree.get(gid).status for gid in ("g1", "g2")] == ["blocked", "blocked"]
    auth = goal.dispatch(review.next_goal_id, review.next_instruction)
    observation = replace(observation, authorization_id=auth.authorization_id, summary="技能已掌握")
    decision = await review_goal_with_model(_session(_complete()), goal, observation)
    review = goal.receive_observation(observation, decision=decision)
    assert review.next_goal_id == "g2"
    assert goal.runtime.tree.get("g1").status == "blocked"
    assert goal.runtime.tree.get("g2").goal_type == "current"
    auth = goal.dispatch(review.next_goal_id, review.next_instruction)
    observation = replace(observation, authorization_id=auth.authorization_id, summary="经验500")
    decision = await review_goal_with_model(_session(_complete()), goal, observation)
    review = goal.receive_observation(observation, decision=decision)
    assert review.next_goal_id == "g1"


@pytest.mark.asyncio
@pytest.mark.parametrize("skip", ["root", "unrelated_task"])
async def test_experience_completion_cannot_skip_unfinished_original_goal(tmp_path, skip):
    goal, observation = await _waiting_goal(tmp_path)
    if skip == "root":
        payload = _complete()
        payload["outcome"] = "root_completed"
    else:
        unrelated = goal.runtime.tree.add_goal("另一个任务", "g0")
        payload = _complete(next_goal_id=unrelated, next_instruction="另一个任务")
    before = goal.runtime.tree.to_dict()
    session = _session(payload, _complete())
    decision = await review_goal_with_model(session, goal, observation)
    assert len(session._provider.calls) == 2
    assert goal.runtime.tree.to_dict() == before
    review = goal.receive_observation(observation, decision=decision)
    assert review.next_goal_id == "g1"
    assert goal.runtime.tree.get("g0").status == "open"


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_id,parent_id", [("g0", "g0"), ("g9", "g9"), ("g1", "g0")])
async def test_invalid_return_address_is_rejected_before_tree_mutation(tmp_path, resume_id, parent_id):
    goal = GoalAgent.for_task("制衣", run_dir=tmp_path, handoff=HandoffCoordinator())
    original = goal.prepare_initial_goal(["首次制衣"])
    auth = goal.dispatch(original.goal_id, original.description)
    observation = StoredObservation("r", auth.authorization_id, "经验不足", {}, ())
    payload = _insert([{**_prerequisite(), "resume_goal_id": resume_id, "parent_id": parent_id}])
    before = goal.runtime.tree.to_dict()
    with pytest.raises(StructuredOutputError):
        await review_goal_with_model(_session(payload, payload, payload), goal, observation)
    assert goal.runtime.tree.to_dict() == before


@pytest.mark.asyncio
async def test_formal_consultation_can_install_return_relationship_without_escalation(tmp_path):
    goal = GoalAgent.for_task("制衣", run_dir=tmp_path, handoff=HandoffCoordinator())
    original = goal.prepare_initial_goal(["首次制衣"])
    auth = goal.dispatch(original.goal_id, original.description)
    observation = StoredObservation("r", auth.authorization_id, "经验不足", {"report_kind": "consultation"}, ())
    decision = GoalDecision.continue_goal("建议", next_instruction="首次制衣", expansions=(
        GoalExpansion("经验500", "g1", "requires", "exp", True, resume_goal_id="g1"),
    ))
    before = goal.runtime.tree.to_dict()
    review = goal.receive_consultation(observation, decision=decision)
    assert review.consultation_escalated
    assert review.next_goal_id == "g2"
    assert goal.runtime.tree.get("g2").resume_goal_id == "g1"
    assert goal.runtime.tree.to_dict() != before
