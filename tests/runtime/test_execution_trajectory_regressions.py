"""Regressions extracted from the 3743-step execution review."""

from dataclasses import replace
import json

import pytest

from sn_agent.runtime.evidence_verifier import verify_step_references
from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.decision_conflict import GoalDecisionConflict
from sn_agent.runtime.goal.evidence_lookup import search_run_evidence
from sn_agent.runtime.goal.goal_agent import GoalAgent, GoalDecision, ParentGoalCompletion
from sn_agent.runtime.goal.observation_store import ObservationStore
from sn_agent.runtime.goal_runtime import GoalRuntime
from sn_agent.runtime.task_requirements import RequirementCompletion, TaskRequirements
from sn_agent.runtime.trace import AgentStep, TraceRecorder


def append(recorder, number, output, tool="mud", **kwargs):
    recorder.append_step(AgentStep(number, "t", tool, "", "", output,
                                   tool_events=[{"name": tool, "status": "ok"}], **kwargs))


def test_control_echo_cannot_verify_itself_through_either_entry(tmp_path):
    recorder = TraceRecorder(tmp_path)
    append(recorder, 1, "membership confirmed", "task_plan")
    assert not verify_step_references(recorder, [1], claim="membership confirmed").verified
    assert not ObservationStore(tmp_path, recorder)._verify("step:1").verified


def test_verification_forwarding_uses_external_quote_not_report_text(tmp_path):
    recorder = TraceRecorder(tmp_path)
    append(recorder, 1, "count: 1")
    append(recorder, 2, "{'summary': 'count: 20', 'evidence_refs': ['step:1']}", "verification")
    assert not verify_step_references(recorder, [2], claim="count: 20").verified
    result = verify_step_references(recorder, [2], claim="count: 1")
    assert result.verified and result.source_references == ("step:1",)
    append(recorder, 3, "{'evidence_refs': ['step:3']}", "verification")
    assert not verify_step_references(recorder, [3]).verified


def test_mixed_control_batch_cannot_borrow_external_sibling_success(tmp_path):
    recorder = TraceRecorder(tmp_path)
    recorder.append_step(AgentStep(1, "t", "mixed", "", "", "real output\nclaimed success",
                                   tool_events=[
                                       {"name": "mud", "status": "ok", "observation": "real output"},
                                       {"name": "task_plan", "status": "ok", "observation": "claimed success"},
                                   ]))
    assert verify_step_references(recorder, [1], claim="real output").verified
    assert not verify_step_references(recorder, [1], claim="claimed success").verified


def test_ansi_quote_and_each_reference_are_checked(tmp_path):
    recorder = TraceRecorder(tmp_path)
    append(recorder, 1, "\x1b[32mcount: 20\x1b[0m")
    assert verify_step_references(recorder, [1], claim="count: 20").verified
    assert not verify_step_references(recorder, [1, 999], claim="count: 20").verified


@pytest.mark.parametrize("serialize", [repr, json.dumps])
def test_serialized_process_output_matches_decoded_quote(tmp_path, serialize):
    recorder = TraceRecorder(tmp_path)
    output = "\x1b[32m衣服已交付。\r\n> \r\n获得二十一点经验。\x1b[0m"
    append(recorder, 1, serialize({"output": output, "status": "running",
                                  "command": "invented completion"}), "write_stdin")
    assert verify_step_references(recorder, [1], claim="衣服已交付。\n> \n获得二十一点经验。").verified
    assert not verify_step_references(recorder, [1], claim="衣服已交付。\n> \n获得三十点经验。").verified
    assert not verify_step_references(recorder, [1], claim="invented completion").verified


@pytest.mark.parametrize("reference,other_run", [
    ("step:1", False), ("step:2", False), ("step:3", False),
    ("step:4", False), ("step:5", False), ("step:6", False),
    ("step:7", False), ("step:11", False), ("step:999", False),
    ("other-run/step:1", False), ("step:1", True),
])
def test_historical_evidence_acceptance_and_goal_transition(tmp_path, reference, other_run):
    recorder = TraceRecorder(tmp_path)
    quote = "A is ready\ncount: 20"
    append(recorder, 1, repr({"output": "A is ready\r\ncount: 20"}), "write_stdin", task_epoch=2)
    append(recorder, 2, quote, task_epoch=1)
    append(recorder, 3, quote)  # Unknown epoch cannot supply cross-report evidence.
    append(recorder, 4, quote, "task_plan", task_epoch=2)
    recorder.append_step(AgentStep(5, "t", "mud", "", "", quote, task_epoch=2,
                                  tool_events=[{"name": "mud", "status": "error"}]))
    append(recorder, 6, repr({"evidence_refs": ["step:2"]}), "verification", task_epoch=2)
    append(recorder, 7, "A is ready\ncount: 1", task_epoch=2)
    append(recorder, 10, "Current report boundary", task_epoch=2)
    append(recorder, 11, quote, task_epoch=2)  # On disk, but after this report.

    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task(TASK, run_dir=tmp_path, handoff=handoff)
    phase = goal.tree.add_goal("First phase", goal.tree.root_id, "follows")
    current = goal.tree.add_goal("Observe A", phase, "requires")
    following = goal.tree.add_goal("Observe B", goal.tree.root_id, "follows")
    authorization = goal.dispatch(current, "Observe A")
    report = handoff.submit_report(authorization.authorization_id, "Review earlier work", ["step:10"],
                                  extras={"session_id": "other-run" if other_run else tmp_path.name,
                                          "trajectory_archive": {"last_step": 10}})
    observation = ObservationStore(tmp_path, recorder).append(report)
    decision = replace(
        GoalDecision.completed("A verified", next_goal_id=following, next_instruction="Observe B",
                               completion_evidence_refs=(reference,)),
        requirement_completions=(RequirementCompletion("P2-01", (reference,), quote, "A verified"),),
        parent_completions=(ParentGoalCompletion(phase, "Phase verified", (reference,)),),
    )
    before = goal.runtime.requirements.to_dict()
    if reference != "step:1" or other_run:
        with pytest.raises(ValueError, match="verified task observations|verbatim excerpt|本运行外部证据|失败状态"):
            goal.receive_observation(observation, decision=decision)
        assert goal.tree.get(current).status == goal.tree.get(phase).status == "open"
        assert goal.runtime.requirements.to_dict() == before
    else:
        # The model-response validator and final commit must use identical scope.
        goal.validate_requirement_completions(decision, observation)
        goal.validate_parent_completions(decision, observation, current)
        review = goal.receive_observation(observation, decision=decision)
        assert review.next_goal_id == following
        assert goal.tree.get(current).status == goal.tree.get(phase).status == "completed"
        assert goal.runtime.requirements.items[0].evidence_refs == ("step:1",)
        assert observation.verified_refs == ("step:10",)  # Original report is unchanged.


def test_index_recovers_partial_tail_append_and_replacement(tmp_path, monkeypatch):
    recorder = TraceRecorder(tmp_path)
    append(recorder, 1, "first")
    assert recorder.max_step_number() == 1
    monkeypatch.setattr(recorder, "read_steps", lambda: pytest.fail("whole-history read"))
    with recorder.history_path.open("a") as out:
        out.write('{"step":2,"environment_response":"second"')
    assert recorder.read_step(2) is None
    with recorder.history_path.open("a") as out:
        out.write('}\n')
    assert TraceRecorder(tmp_path).read_step(2).environment_response == "second"
    replacement = tmp_path / "replacement"
    replacement.write_text('{"step":5,"environment_response":"replacement"}\n')
    replacement.replace(recorder.history_path)
    assert recorder.read_step(1) is None
    assert recorder.max_step_number() == 5


def test_large_history_search_prioritizes_original_observations(tmp_path, monkeypatch):
    from sn_agent.runtime.goal import evidence_lookup

    recorder = TraceRecorder(tmp_path)
    append(recorder, 1, "count: 20")
    append(recorder, 2, "count: 20", "task_plan")
    (tmp_path / "memory.md").write_text("count: 20")
    monkeypatch.setattr(evidence_lookup, "_MAX_FILE_BYTES", 100)
    result = search_run_evidence(tmp_path, ["count: 20"])
    assert result["matches"][0]["source"] == "history.jsonl"
    assert result["matches"][0]["line"] == 1
    assert all(item["line"] != 2 for item in result["matches"] if item["source"] == "history.jsonl")


TASK = "按编号顺序做。\nP2-01 第一项\n观察 A。\n\nP2-02 第二项\n观察 B。"


def test_requirements_preserve_entire_text_and_reject_out_of_order(tmp_path):
    requirements = TaskRequirements.from_text(TASK)
    assert [item.requirement_id for item in requirements.items] == ["P2-01", "P2-02"]
    assert "观察 B" in requirements.items[1].description
    recorder = TraceRecorder(tmp_path)
    append(recorder, 1, "A is ready")
    append(recorder, 2, "B is ready")
    b = RequirementCompletion("P2-02", ("step:2",), "B is ready", "B verified")
    with pytest.raises(ValueError, match="preceding"):
        requirements.accept((b,), verified_refs=["step:2"], recorder=recorder)
    assert all(not item.evidence_refs for item in requirements.items)
    a = RequirementCompletion("P2-01", ("step:1",), "A is ready", "A verified")
    requirements.accept((a, b), verified_refs=["step:1", "step:2"], recorder=recorder)
    assert requirements.pending_message() is None


def test_goal_root_requires_complete_requirement_coverage_and_persists_it(tmp_path):
    recorder = TraceRecorder(tmp_path)
    append(recorder, 1, "A is ready")
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task(TASK, run_dir=tmp_path, handoff=handoff)
    authorization = goal.dispatch(goal.tree.root_id, "核实要求")
    report = handoff.submit_report(authorization.authorization_id, "A ready", ["step:1"])
    observation = ObservationStore(tmp_path, recorder).append(report)
    decision = replace(GoalDecision.root_completed("all done", completion_evidence_refs=("step:1",)),
                       requirement_completions=(RequirementCompletion(
                           "P2-01", ("step:1",), "A is ready", "A verified"),))
    with pytest.raises(GoalDecisionConflict, match="P2-02"):
        goal.receive_observation(observation, decision=decision)
    assert goal.tree.get(goal.tree.root_id).status == "open"
    restored = GoalRuntime.load(tmp_path / "goal_state.json")
    assert not restored.requirements.items[0].evidence_refs  # No partial acceptance before adjudication.
    assert not restored.requirements.items[1].evidence_refs


def test_offline_progress_rechecks_old_verified_flags(tmp_path):
    from sn_agent.eval.progress import verified_subgoals

    recorder = TraceRecorder(tmp_path)
    append(recorder, 1, "model declared complete", "task_plan")
    append(recorder, 2, "completion counted", objective_progress_source="verified_goal_completion",
           objective_event_ids=("g1",), objective_evidence_refs=("step:1",),
           reward_signal_confidence=1)
    signal = verified_subgoals(recorder.read_steps(), 4, recorder=recorder)
    assert signal.value == 0 and not signal.has_signal


def test_latest_fact_replaces_old_value_and_preserves_source_after_restore(tmp_path):
    from sn_agent.runtime.runtime_fact_state import RuntimeFactStore

    path = tmp_path / "facts.json"
    store = RuntimeFactStore(path)
    store.observe({"state": {"distance": 1875}, "evidence_refs": ["step:1"]}, source_tool="verification")
    store.observe({"state": {"distance": 8385}, "evidence_refs": ["step:2"]}, source_tool="verification")
    restored = RuntimeFactStore(path)
    assert restored.compact()["state.distance"] == 8385
    assert restored.snapshot()["facts"]["state.distance"]["evidence_refs"] == ["step:2"]
    assert restored.snapshot()["facts"]["state.distance"]["source_tool"] == "verification"


def test_transport_wait_does_not_disguise_same_action():
    from sn_agent.runtime.progress_monitor import _action_signature
    from sn_agent.runtime.providers.base import ToolCallRequest

    first = ToolCallRequest("a", "mud", {"action": "send", "text": "beg coin", "wait": 2})
    second = ToolCallRequest("b", "mud", {"action": "send", "text": "beg coin", "wait": 8})
    different = ToolCallRequest("c", "mud", {"action": "send", "text": "beg coin 2", "wait": 8})
    assert _action_signature([first]) == _action_signature([second])
    assert _action_signature([first]) != _action_signature([different])
