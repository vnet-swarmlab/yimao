import json

import pytest

from sn_agent.runtime.ledger import LedgerStore, Op


@pytest.fixture
def store(tmp_path):
    with (tmp_path / "history.jsonl").open("w") as stream:
        for step in range(1, 6):
            stream.write(json.dumps({"step": step}) + "\n")
    store = LedgerStore(tmp_path, max_ops=3, fact_max_chars=20)
    store.goal_ids_fn = lambda: {"G1"}
    store.apply([Op("append_anchor", {"text": "task"})], writer="user", step=0)
    store.apply([Op("add_fact", {"text": "f", "evidence_refs": ["step:1"], "status": "verified"})],
                writer="curator", step=1)
    return store


def _rule(store, op, writer="curator", step=5):
    result = store.apply([op], writer=writer, step=step)
    return result.rejected[0]["rule"] if result.rejected else None


def test_v1_writer_permissions(store):
    assert _rule(store, Op("set_reading", {"key": "k", "value": 1})) == "V-1"
    assert _rule(store, Op("set_reading", {"key": "k", "value": 1}), writer="program") is None


def test_v3_ids_must_exist_and_be_live(store):
    assert _rule(store, Op("update_fact", {"id": "F9", "text": "x"})) == "V-3"
    assert _rule(store, Op("invalidate_fact", {"id": "F1", "reason": "r"})) is None
    assert _rule(store, Op("invalidate_fact", {"id": "F1", "reason": "r"})) == "V-3"
    assert _rule(store, Op("resolve_question", {"id": "$4", "resolution": "x"})) == "V-3"


def test_v4_evidence_must_resolve(store):
    assert _rule(store, Op("add_fact", {"text": "x", "evidence_refs": ["step:99"]})) == "V-4"
    assert _rule(store, Op("add_fact", {"text": "x", "evidence_refs": ["step:2"]})) is None
    # learn4: the curator writes ranges and a doubled user prefix; both name real evidence.
    store.apply([Op("add_fact", {"text": "y", "evidence_refs": ["step:2-4", "user:U1"]})], writer="curator", step=5)
    assert store.state["facts"][-1]["evidence_refs"] == ["step:2", "step:4", "user:1"]
    assert _rule(store, Op("add_fact", {"text": "x", "evidence_refs": ["step:2-99"]})) == "V-4"


def test_v5_verified_needs_step_or_user(store):
    result = store.apply([Op("add_fact", {"text": "x", "status": "verified", "evidence_refs": []})],
                         writer="curator", step=5)
    assert not result.rejected and store.state["facts"][-1]["status"] == "assumed"
    assert result.notes


def test_v6_scope_must_exist(store):
    assert _rule(store, Op("add_fact", {"text": "x", "scope": "G9"})) == "V-6"
    assert _rule(store, Op("add_fact", {"text": "x", "scope": "G1"})) is None


def test_v7_long_text_is_cut_at_a_clause_not_rejected(store):
    result = store.apply([Op("add_fact", {"text": "x" * 25})], writer="curator", step=5)
    assert not result.rejected and store.state["facts"][-1]["text"] == "x" * 20 and result.notes
    store.apply([Op("add_fact", {"text": "a" * 12 + "；" + "b" * 12})], writer="curator", step=5)
    assert store.state["facts"][-1]["text"] == "a" * 12 + "；"
    assert _rule(store, Op("add_fact", {"text": "x" * 20})) is None


def test_v8_max_ops_per_diff(store):
    result = store.apply([Op("add_question", {"text": f"q{i}"}) for i in range(5)], writer="curator", step=5)
    assert len(result.applied) == 3 and {row["rule"] for row in result.rejected} == {"V-8"}


def test_v9_interpretation_cites_anchor(store):
    assert _rule(store, Op("add_interpretation", {"text": "i", "anchor_refs": []}), writer="goal") == "V-9"
    assert _rule(store, Op("add_interpretation", {"text": "i", "anchor_refs": ["U7"]}), writer="goal") == "V-9"
    assert _rule(store, Op("add_interpretation", {"text": "i", "anchor_refs": ["U1"]}), writer="goal") is None


def test_batch_placeholders_and_rejection_log(store, tmp_path):
    result = store.apply([
        Op("add_question", {"text": "q"}),
        Op("add_fact", {"text": "answer", "evidence_refs": ["step:3"], "status": "verified"}),
        Op("resolve_question", {"id": "$1", "resolution": "yes", "fact_id": "$2"}),
    ], writer="curator", step=5)
    assert not result.rejected
    assert store.state["questions"][-1]["fact_id"] == result.ids[1]
    _rule(store, Op("update_fact", {"id": "F99"}))
    rows = [json.loads(line) for line in (tmp_path / "ledger_rejections.jsonl").read_text().splitlines()]
    assert rows[-1]["rule"] == "V-3" and rows[-1]["writer"] == "curator"
