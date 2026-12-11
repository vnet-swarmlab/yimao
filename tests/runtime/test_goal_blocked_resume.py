"""Regression for R2: completing a leaf must not strand its blocked resume target."""

import json
from types import SimpleNamespace

import pytest

from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.goal_agent import GoalAgent, GoalDecision
from sn_agent.runtime.goal.model_goal_reviewer import review_goal_with_model
from sn_agent.runtime.goal.observation_store import StoredEvidence, StoredObservation


def prerequisite_handoff(tmp_path):
    goal = GoalAgent.for_task("完成原任务", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["原任务"])
    phase = goal.runtime.tree.add_auxiliary_goal("恢复前置条件", "g1")
    goal.runtime.tree.get(phase).goal_type = "phase"
    leaf = goal.runtime.tree.add_goal("完成最后一步", phase, "requires")
    goal.runtime.tree.set_focus(leaf)
    authorization = goal.dispatch(leaf, "完成最后一步")
    observation = StoredObservation(
        report_id="obs-blocked-resume", authorization_id=authorization.authorization_id,
        summary="最后一步完成，见 step:1", extras={"report_kind": "handoff"},
        evidence=(StoredEvidence("step:1", True, "trace references verified"),),
    )
    assert (phase, leaf) == ("g2", "g3")
    assert goal.runtime.tree.get("g1").status == "blocked"
    return goal, observation


def test_blocked_resume_is_rejected_before_completing_current_goal(tmp_path):
    goal, observation = prerequisite_handoff(tmp_path)
    before = goal.state_path.read_bytes()
    decision = GoalDecision.completed(
        "最后一步完成", next_goal_id="g1", completion_evidence_refs=("step:1",),
    )

    with pytest.raises(ValueError, match="next goal still waits on an open prerequisite"):
        goal.receive_observation(observation, decision=decision)

    assert goal.runtime.tree.get("g3").status == "open"
    assert goal.runtime.tree.get("g2").status == "open"
    assert goal.runtime.tree.get("g1").status == "blocked"
    assert goal.state_path.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("close_prerequisite", [False, True])
async def test_blocked_fast_resume_falls_back_to_full_review(tmp_path, close_prerequisite):
    goal, observation = prerequisite_handoff(tmp_path)
    completion = {
        "outcome": "completed", "current_goal_status": "satisfied",
        "completion_evidence_refs": ["step:1"], "reflection": "最后一步已完成",
        "next_goal_id": "g1", "completed_parent_goal_ids": [],
    }
    corrected = dict(completion)
    if close_prerequisite:
        corrected["next_instruction"] = "恢复原任务"
        corrected["parent_completions"] = [{
            "goal_id": "g2", "reflection": "证据也确认前置条件已恢复", "evidence_refs": ["step:1"],
        }]
    else:
        corrected.pop("next_goal_id")
        corrected["new_subgoals"] = [{
            "description": "继续核实剩余前置条件", "parent_id": "g2", "relation": "requires",
            "local_id": "verify", "goal_type": "current",
        }]
    replies = iter([completion, corrected])
    callers = []

    class Provider:
        async def chat_stream_with_retry(self, messages, **kwargs):
            callers.append(kwargs["caller"])
            # Neither rejecting fast output nor preparing a full review may
            # prematurely complete the current leaf or release its blocked parent.
            assert goal.runtime.tree.get("g3").status == "open"
            assert goal.runtime.tree.get("g2").status == "open"
            assert goal.runtime.tree.get("g1").status == "blocked"
            return SimpleNamespace(content=json.dumps(next(replies), ensure_ascii=False))

    defaults = SimpleNamespace(
        model="test-model", provider_retry_mode="never",
        goal_fast_reflection_max_tokens=4096, goal_reflection_max_tokens=32768,
    )
    session = SimpleNamespace(
        _provider=Provider(), config=SimpleNamespace(agents=SimpleNamespace(defaults=defaults)),
    )
    decision = await review_goal_with_model(session, goal, observation)
    review = goal.receive_observation(observation, decision=decision)

    assert callers == ["goal_fast_reflection", "goal_reflection"]
    assert review.kind == "completed"
    assert goal.runtime.tree.get("g3").status == "completed"
    if close_prerequisite:
        assert goal.runtime.tree.get("g2").status == "completed"
        assert goal.runtime.tree.get("g1").status == "open"
        assert review.next_goal_id == "g1"
    else:
        assert goal.runtime.tree.get("g2").status == "open"
        assert goal.runtime.tree.get("g1").status == "blocked"
        assert goal.runtime.tree.get(review.next_goal_id).description == "继续核实剩余前置条件"
