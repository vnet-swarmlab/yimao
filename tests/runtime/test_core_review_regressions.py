"""Cross-layer regressions for recovery, context provenance, prompts and goals."""

from __future__ import annotations

import copy
import json

import pytest

from sn_agent.runtime.context import ContextBuilder
from sn_agent.runtime.events import EventStore
from sn_agent.runtime.evidence_verifier import EvidenceVerification
from sn_agent.runtime.goal import persistence
from sn_agent.runtime.goal_decomposition_loop import GoalDecompositionLoop
from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree
from sn_agent.runtime.goal_runtime import GoalRuntime
from sn_agent.runtime.kernel import AgentKernel
from sn_agent.runtime.prompt_context import PROJECT_INSTRUCTIONS, TASK_SKILLS, context_prefix


def test_kernel_recovery_excludes_sibling_branch_usage_and_terminal_state(tmp_path):
    store = EventStore(tmp_path / "events.jsonl", "run")
    root = store.append("run_started", {"model": "test"})
    store.append("run_completed", {"final_content": "sibling result", "usage": {"prompt_tokens": 100}})
    store.fork_at(root.event_id)
    store.append("model_completed", {"usage": {"prompt_tokens": 3}})

    restored = AgentKernel("run", event_store=EventStore(store.path, "run"))

    assert restored.state.status == "running"
    assert restored.state.final_content is None
    assert restored.state.usage == {"prompt_tokens": 3}
    assert restored.emit("test").sequence == 4


@pytest.mark.parametrize("tail", [b'{"payload":', b'{"payload":"\xe4', b'{}'])
def test_event_append_recovers_after_unterminated_record(tmp_path, tail):
    path = tmp_path / "events.jsonl"
    store = EventStore(path, "run")
    first = store.append("first")
    with path.open("ab") as stream:
        stream.write(tail)
    reopened = EventStore(path, "run")
    last = reopened.append("last")

    assert [event.event_id for event in reopened.read_branch()] == [first.event_id, last.event_id]
    assert last.sequence == 2


@pytest.mark.parametrize("value", [None, [], 1, "invalid"])
def test_event_recovery_skips_non_object_records(tmp_path, value):
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps(value) + "\n")
    store = EventStore(path, "run")
    store.append("valid")
    assert len(store.read_all()) == 1


def test_current_project_rules_and_always_on_skill_selection_follow_history(tmp_path):
    rules = tmp_path / "AGENTS.md"
    rules.write_text("old instructions")
    skill = tmp_path / "skills" / "sample" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: sample\ndescription: sample workflow\n---\nselected skill body")
    builder = ContextBuilder(tmp_path)
    history = builder.build_messages([], "use $sample")[1:]
    history.append({"role": "assistant", "content": "done"})
    before = copy.deepcopy(history)
    rules.write_text("new instructions")

    messages = builder.build_messages(history, "unrelated question")

    current_rules = [m for m in messages if context_prefix(m) == PROJECT_INSTRUCTIONS][-1]
    current_skills = [m for m in messages if context_prefix(m) == TASK_SKILLS][-1]
    assert "new instructions" in current_rules["content"]
    assert "No skill explicitly selected." in current_skills["content"]
    # A standalone builder has no registered-tool inventory, so the native
    # task-memory procedure must not be activated speculatively.
    assert "Task Memory" not in current_skills["content"]
    assert "selected skill body" not in current_skills["content"]
    assert messages[-1]["content"].endswith("unrelated question")
    assert history == before


def test_prompt_overrides_are_scoped_to_builder_project_not_process_cwd(tmp_path, monkeypatch):
    builders = []
    for name in ("first", "second"):
        project = tmp_path / name
        directory = project / "prompt" / "agent"
        directory.mkdir(parents=True)
        (directory / "platform_policy.md").write_text(f"POLICY_{name}")
        builders.append(ContextBuilder(tmp_path, project_dir=project))
    monkeypatch.chdir(tmp_path / "first")
    for builder, name in zip(builders, ("first", "second")):
        assert f"POLICY_{name}" in builder.build_system_prompt()


def _goals():
    return GoalRuntime(GoalDecompositionLoop(GoalEvolutionTree("deliver changes")))


def test_similar_plan_steps_remain_distinct_across_sync_and_restore(tmp_path):
    runtime = _goals()
    descriptions = [
        "verify all service integration tests and deployment artifacts in staging",
        "verify all service integration tests and deployment artifacts in production",
    ]
    steps = [{"step": text, "status": "in_progress" if i == 0 else "pending"}
             for i, text in enumerate(descriptions)]
    runtime.sync_plan(steps, step_number=1)
    ids = dict(runtime.goal_ids)
    assert len(set(ids.values())) == 2
    path = tmp_path / "goal_state.json"
    runtime.save(path)
    restored = GoalRuntime.load(path)
    result = restored.sync_plan(steps, step_number=2)
    assert restored.goal_ids == ids
    assert not result.changed


def test_new_step_cannot_take_identity_reserved_by_later_exact_step():
    runtime = _goals()
    old = "verify all service integration tests and deployment artifacts in staging"
    new = "verify all service integration tests and deployment artifacts in production"
    runtime.sync_plan([{"step": old, "status": "pending"}], step_number=1)
    original_id = runtime.goal_ids[old]
    runtime.sync_plan([
        {"step": new, "status": "in_progress"},
        {"step": old, "status": "pending"},
    ], step_number=2)
    assert runtime.goal_ids[old] == original_id
    assert runtime.goal_ids[new] != original_id


def test_similar_new_completion_claim_cannot_inherit_verified_evidence():
    runtime = _goals()
    old = "verify all service integration tests and deployment artifacts in staging"
    new = "verify all service integration tests and deployment artifacts in production"
    runtime.sync_plan(
        [{"step": old, "status": "completed", "evidence": "staging tests passed"}],
        step_number=2, evidence_verifications={0: EvidenceVerification(True, ("step:1",))},
    )
    original_id = runtime.goal_ids[old]
    result = runtime.sync_plan([{"step": new, "status": "completed"}], step_number=3)
    assert runtime.goal_ids[new] != original_id
    assert runtime.tree.get(runtime.goal_ids[new]).verification_status == "unverified"
    assert runtime.tree.get(original_id).verification_status == "verified"
    assert result.completed == ()


@pytest.mark.parametrize("next_status", ["pending", "in_progress", "completed", "removed"])
def test_plan_transitions_clear_stale_blocker_ledger(next_status):
    runtime = _goals()
    runtime.sync_plan([{"step": "wait for resource", "status": "blocked", "retry_when": "available"}], step_number=1)
    goal_id = runtime.goal_ids["wait for resource"]
    steps = [] if next_status == "removed" else [{"step": "wait for resource", "status": next_status}]
    runtime.sync_plan(steps, step_number=2)
    assert runtime.ledger.blocked_entries() == []
    assert runtime.ledger.get(goal_id).state == (
        "feasible" if next_status in {"pending", "in_progress"} else "obsolete"
    )
    if next_status == "removed":
        assert runtime.tree.get(goal_id).status == "superseded"


def test_goal_save_failure_keeps_last_valid_snapshot(tmp_path, monkeypatch):
    runtime = _goals()
    path = tmp_path / "goal_state.json"
    runtime.save(path)
    before = path.read_bytes()
    runtime.sync_plan([{"step": "new child", "status": "pending"}], step_number=1)

    def fail_replace(*args):
        raise OSError("simulated filesystem failure")

    monkeypatch.setattr(persistence.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        runtime.save(path)
    assert path.read_bytes() == before
    assert len(GoalRuntime.load(path).tree.all_goals()) == 1
    assert list(tmp_path.glob("goal_state.json.*")) == []
