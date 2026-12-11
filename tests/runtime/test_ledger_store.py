import json

from sn_agent.runtime.ledger import LedgerStore, Op, RefResolver
from sn_agent.runtime.ledger.refs import HistoryIndex, parse_ref


def _history(run_dir, *steps):
    with (run_dir / "history.jsonl").open("a") as stream:
        for step in steps:
            stream.write(json.dumps({"step": step, "action": "a", "environment_response": "r"}) + "\n")


def _store(tmp_path, **kwargs):
    _history(tmp_path, *range(1, 11))
    return LedgerStore(tmp_path, **kwargs)


def test_ids_are_monotonic_and_never_reused(tmp_path):
    store = _store(tmp_path)
    first = store.apply([Op("add_fact", {"text": "a", "evidence_refs": ["step:1"], "status": "verified"})],
                        writer="curator", step=2)
    store.apply([Op("invalidate_fact", {"id": first.ids[0], "reason": "wrong"})], writer="curator", step=3)
    second = store.apply([Op("add_fact", {"text": "b"})], writer="curator", step=4)
    assert first.ids == ["F1"] and second.ids == ["F2"]
    assert store.state["facts"][0]["status"] == "invalid"


def test_keyed_fact_supersedes_old_value_and_refreshes_same_value(tmp_path):
    store = _store(tmp_path)
    args = {"text": "room = hall", "key": "room", "value": "hall", "status": "verified",
            "evidence_refs": ["step:1"], "source": "program"}
    store.apply([Op("add_fact", args)], writer="program", step=1)
    store.apply([Op("add_fact", {**args, "evidence_refs": ["step:2"]})], writer="program", step=2)
    assert len(store.state["facts"]) == 1
    assert store.state["facts"][0]["confirmed_step"] == 2
    store.apply([Op("add_fact", {**args, "text": "room = yard", "value": "yard",
                                 "evidence_refs": ["step:3"]})], writer="program", step=3)
    statuses = [(fact["value"], fact["status"], fact["invalid_reason"]) for fact in store.state["facts"]]
    assert statuses == [("hall", "invalid", "superseded"), ("yard", "verified", None)]


def test_anchor_is_append_only(tmp_path):
    store = _store(tmp_path)
    store.apply([Op("append_anchor", {"text": "do X", "kind": "task"})], writer="user", step=0)
    rejected = store.apply([Op("append_anchor", {"text": "hijack"})], writer="curator", step=1)
    assert rejected.rejected[0]["rule"] == "V-1"
    assert [item["text"] for item in store.state["anchor"]] == ["do X"]


def test_replay_matches_snapshot(tmp_path):
    store = _store(tmp_path)
    store.goal_ids_fn = lambda: {"G1"}
    store.apply([Op("append_anchor", {"text": "task", "kind": "task"})], writer="user", step=0)
    store.apply([Op("add_interpretation", {"text": "means Y", "anchor_refs": ["U1"], "goal_id": "G1"}),
                 Op("set_focus_notes", {"goal_id": "G1", "exclusions": ["leave town"], "advisory": "ask"})],
                writer="goal", step=1)
    store.apply([Op("upsert_failure", {"signature": "abc", "summary": "s", "evidence_refs": ["step:2"]}),
                 Op("upsert_failure", {"signature": "abc", "summary": "s", "evidence_refs": ["step:3"]}),
                 Op("set_reading", {"key": "score", "value": 1}),
                 Op("set_reading", {"key": "score", "value": 1}),
                 Op("register_memory_query", {"query_id": "q1", "query": "how"})],
                writer="program", step=3)
    store.apply([Op("add_question", {"text": "open?", "scope": "G1"}),
                 Op("resolve_question", {"id": "$1", "resolution": "yes", "evidence_refs": ["step:3"]}),
                 Op("describe_failure", {"id": "X1", "description": "tried twice"}),
                 Op("add_fact", {"text": "from memory", "status": "verified", "evidence_refs": ["mem:q1"]})],
                writer="curator", step=4)
    snapshot = json.loads((tmp_path / "ledger.json").read_text())
    assert LedgerStore.replay(tmp_path) == snapshot
    assert snapshot["failures"][0]["count"] == 2
    assert snapshot["readings"]["score"]["unchanged_steps"] == 1
    assert snapshot["questions"][0]["status"] == "resolved"
    assert snapshot["facts"][0]["status"] == "assumed"  # R-2: memory alone never verifies
    reopened = LedgerStore(tmp_path)
    assert reopened.state == snapshot


def test_ref_parsing_and_resolution(tmp_path):
    _history(tmp_path, 1, 2)
    resolver = RefResolver(history=HistoryIndex(tmp_path))
    store = LedgerStore(tmp_path, resolver=resolver)
    state = store.state
    assert parse_ref("step:3") == ("step", "3") and parse_ref("F12") == ("F", "12")
    assert parse_ref("bogus") is None
    assert resolver.exists("step:2", state, current_step=5)
    assert not resolver.exists("step:3", state, current_step=5)  # not in history
    assert not resolver.exists("step:2", state, current_step=1)  # in the future
    assert not resolver.exists("user:1", state, current_step=5)
    store.apply([Op("append_anchor", {"text": "t"})], writer="user", step=0)
    assert resolver.exists("user:1", store.state, current_step=5)
    assert not resolver.exists("mem:q9", store.state, current_step=5)
