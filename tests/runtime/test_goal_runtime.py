from sn_agent.runtime.events import EventStore
from sn_agent.runtime.evidence_verifier import EvidenceVerification
from sn_agent.runtime.goal_decomposition_loop import GoalDecompositionLoop
from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree
from sn_agent.runtime.goal_runtime import GoalRuntime


def _runtime(tmp_path=None):
    event_store = (
        EventStore(tmp_path / "events.jsonl", "run-1")
        if tmp_path is not None
        else None
    )
    return GoalRuntime(
        GoalDecompositionLoop(GoalEvolutionTree("deliver result")),
        event_store=event_store,
    )




def test_goal_runtime_persists_legacy_shape_and_restores(tmp_path):
    runtime = _runtime()
    runtime.sync_plan([{"step": "child", "status": "pending"}], step_number=1)
    path = tmp_path / "goal_state.json"

    runtime.save(path)
    restored = GoalRuntime.load(path)

    assert restored is not None
    assert restored.tree.get(restored.tree.root_id).description == "deliver result"
    assert restored.to_dict()["runtime"]["schema_version"] == GoalRuntime.schema_version
    assert len(restored.tree.all_goals()) == 2


def test_plan_reports_and_verified_completions_have_distinct_events(tmp_path):
    runtime = _runtime(tmp_path)
    steps = [{"step": "child", "status": "completed", "evidence": "output exists"}]
    report = runtime.sync_plan(steps, step_number=1)
    node = next(n for n in runtime.tree.all_goals() if n.description == "child")
    assert node.status == "completed"
    assert node.verification_status == "unverified"
    assert report.completed == ()
    verified = runtime.sync_plan(
        steps, step_number=3,
        evidence_verifications={0: EvidenceVerification(True, ("step:2",))},
    )
    assert node.verification_status == "verified"
    assert len(verified.completed) == 1
    events = runtime.event_store.read_all()
    assert [event.event_type for event in events] == ["plan_projected", "plan_projected"]
    assert events[0].payload["completed_goal_ids"] == []
    assert events[1].payload["completed_goal_ids"] == [node.goal_id]
    path = tmp_path / "state.json"
    runtime.save(path)
    restored = GoalRuntime.load(path)
    assert restored.tree.get(node.goal_id).verification_status == "verified"


def test_legacy_completed_nodes_do_not_become_verified_proof():
    runtime = _runtime()
    data = runtime.to_dict()
    root = data["tree"]["nodes"][0]
    root.pop("verification_status", None)
    root["status"] = "completed"
    root["evidence"] = ["legacy assertion"]
    restored = GoalRuntime.from_dict(data)
    assert restored.tree.get(restored.tree.root_id).verification_status == "unverified"
