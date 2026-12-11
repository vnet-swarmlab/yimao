import json
from types import SimpleNamespace

from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.goal_agent import GoalAgent
from sn_agent.runtime.goal.model_context import _attach_ledger
from sn_agent.runtime.goal.observer_pins import (
    CANDIDATE_TEXT_CHARS,
    MAX_BRANCH_PINS,
    MAX_CANDIDATES,
    PINS_FILE,
    ObserverPins,
)
from sn_agent.runtime.ledger.store import goal_ledger_view


def fact(n, text=None, status="verified", scope="global"):
    return {"id": f"F{n}", "text": text or f"事实{n}", "scope": scope, "status": status,
            "confirmed_step": n, "evidence_refs": [f"step:{n}"]}


def write_ledger(run_dir, facts):
    state = {"anchor": [], "interpretations": [], "facts": facts, "questions": [], "failures": [],
             "readings": {}, "curation": {"last_success_step": 0, "curated_through_step": 0, "pending_events": []}}
    (run_dir / "ledger.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


def branch(tmp_path):
    goal = GoalAgent.for_task("查明两件事", run_dir=tmp_path, handoff=HandoffCoordinator())
    first = goal.prepare_initial_goal(["查明甲", "查明乙"])
    sibling = next(n for n in goal.runtime.tree.children(goal.runtime.tree.root_id) if n.goal_id != first.goal_id)
    return goal, goal.runtime.tree, first, sibling


def test_only_real_verified_facts_can_be_pinned_and_text_comes_from_the_ledger(tmp_path):
    _, tree, first, _ = branch(tmp_path)
    write_ledger(tmp_path, [fact(1, "ask butong about quest：周不通给出任务"), fact(2, status="invalid"),
                            fact(3, status="assumed")])
    pins = ObserverPins(tmp_path)
    stats = pins.apply(tree, first.goal_id, ["F1", "F2", "F3", "F99", "f1", "垃圾"], [])
    assert stats == {"pinned": 1, "unpinned": 0, "skipped": 5}
    shown = pins.pinned_facts(tree, first.goal_id)
    assert [(f["id"], f["text"], f["evidence_refs"]) for f in shown] == [
        ("F1", "ask butong about quest：周不通给出任务", ["step:1"])]


def test_a_fact_the_ledger_invalidates_leaves_the_pinned_view(tmp_path):
    _, tree, first, _ = branch(tmp_path)
    write_ledger(tmp_path, [fact(1), fact(2)])
    pins = ObserverPins(tmp_path)
    pins.apply(tree, first.goal_id, ["F1", "F2"], [])
    write_ledger(tmp_path, [fact(1), fact(2, status="invalid")])  # the curator corrected F2
    assert [f["id"] for f in pins.pinned_facts(tree, first.goal_id)] == ["F1"]


def test_pins_are_branch_scoped_and_finished_goals_are_cleared(tmp_path):
    _, tree, first, sibling = branch(tmp_path)
    write_ledger(tmp_path, [fact(1), fact(2)])
    pins = ObserverPins(tmp_path)
    pins.apply(tree, first.goal_id, ["F1"], [])
    pins.apply(tree, sibling.goal_id, ["F2"], [])

    assert pins.visible_ids(tree, first.goal_id) == ["F1"]
    assert pins.visible_ids(tree, sibling.goal_id) == ["F2"]
    assert set(pins.goals) == {first.goal_id, sibling.goal_id} and pins.prune(tree) == 0  # unfinished: kept
    tree.complete(first.goal_id, "甲已完成")
    assert pins.visible_ids(tree, first.goal_id) == []  # hidden at once
    assert pins.prune(tree) == 1 and set(pins.goals) == {sibling.goal_id}


def test_a_child_goal_sees_and_can_unpin_its_ancestors_pins(tmp_path):
    _, tree, first, _ = branch(tmp_path)
    child = tree.add_goal("甲的子目标", parent_id=first.goal_id, relation="requires")
    write_ledger(tmp_path, [fact(1), fact(2)])
    pins = ObserverPins(tmp_path)
    pins.apply(tree, first.goal_id, ["F1"], [])
    pins.apply(tree, child, ["F2"], ["F1"])
    assert pins.visible_ids(tree, child) == ["F2"]
    assert pins.visible_ids(tree, first.goal_id) == []  # the parent never sees its child's pins


def test_candidates_are_unscreened_compact_and_unpinned(tmp_path):
    _, tree, first, _ = branch(tmp_path)
    long_text = "很长的事实" * 30
    write_ledger(tmp_path, [fact(1, long_text), fact(2), fact(3), fact(4, status="invalid")])
    pins = ObserverPins(tmp_path)
    pins.apply(tree, first.goal_id, ["F2"], [])
    rows, left = pins.candidates(tree, first.goal_id)
    assert [r["id"] for r in rows] == ["F1", "F3"] and left == 0  # pinned and invalid stay out
    assert len(rows[0]["text"]) == CANDIDATE_TEXT_CHARS + 1 and rows[0]["text"].endswith("…")

    pins.apply(tree, first.goal_id, [], [], screened=[r["id"] for r in rows])
    assert pins.candidates(tree, first.goal_id) == ([], 0)  # everything screened
    write_ledger(tmp_path, [fact(n) for n in range(1, 6)])
    assert [r["id"] for r in pins.candidates(tree, first.goal_id)[0]] == ["F4", "F5"]  # only the new ones


def test_a_long_ledger_is_screened_in_batches_newest_first_without_losing_the_oldest(tmp_path):
    _, tree, first, _ = branch(tmp_path)
    total = MAX_CANDIDATES + 30
    write_ledger(tmp_path, [fact(n) for n in range(1, total + 1)])
    pins = ObserverPins(tmp_path)

    rows, left = pins.candidates(tree, first.goal_id)
    assert len(rows) == MAX_CANDIDATES and left == 30
    assert rows[0]["id"] == "F31" and rows[-1]["id"] == f"F{total}"  # the newest batch, listed in id order
    pins.apply(tree, first.goal_id, [], [], screened=[r["id"] for r in rows])

    rows, left = pins.candidates(tree, first.goal_id)  # the next observation gets the older remainder
    assert [r["id"] for r in rows] == [f"F{n}" for n in range(1, 31)] and left == 0
    pins.apply(tree, first.goal_id, [], [], screened=[r["id"] for r in rows])
    assert pins.candidates(tree, first.goal_id) == ([], 0)


def test_a_new_goal_screens_the_whole_ledger_for_itself(tmp_path):
    _, tree, first, sibling = branch(tmp_path)
    write_ledger(tmp_path, [fact(n) for n in range(1, 4)])
    pins = ObserverPins(tmp_path)
    pins.apply(tree, first.goal_id, [], [], screened=["F1", "F2", "F3"])
    assert pins.candidates(tree, first.goal_id) == ([], 0)
    assert [r["id"] for r in pins.candidates(tree, sibling.goal_id)[0]] == ["F1", "F2", "F3"]


def test_branch_pins_are_bounded_and_survive_a_resume(tmp_path):
    _, tree, first, _ = branch(tmp_path)
    write_ledger(tmp_path, [fact(n) for n in range(1, MAX_BRANCH_PINS + 6)])
    pins = ObserverPins(tmp_path)
    pins.apply(tree, first.goal_id, [f"F{n}" for n in range(1, MAX_BRANCH_PINS + 6)], [], screened=["F7", "F9"])
    ids = pins.visible_ids(tree, first.goal_id)
    assert len(ids) == MAX_BRANCH_PINS and ids[0] == "F6"  # the oldest went first

    resumed = ObserverPins(tmp_path)
    assert (tmp_path / PINS_FILE).exists()
    assert resumed.visible_ids(tree, first.goal_id) == ids
    assert resumed.goals[first.goal_id]["screened"] == [7, 9]


def test_a_run_without_a_ledger_is_harmless(tmp_path):
    _, tree, first, _ = branch(tmp_path)
    pins = ObserverPins(tmp_path)
    assert pins.apply(tree, first.goal_id, ["F1"], []) == {"pinned": 0, "unpinned": 0, "skipped": 1}
    assert pins.candidates(tree, first.goal_id) == ([], 0) and pins.pinned_facts(tree, first.goal_id) == []


def test_review_ledger_view_keeps_pinned_facts_when_the_budget_trims(tmp_path):
    state_facts = [fact(n, f"规则{n} " + "细节" * 40) for n in range(1, 61)]
    write_ledger(tmp_path, state_facts)
    (tmp_path / "ledger.json").write_text(json.dumps({
        **json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8")),
        "anchor": [{"id": "U1", "kind": "task", "text": "任务", "step": 0}],
    }, ensure_ascii=False), encoding="utf-8")

    plain = goal_ledger_view(tmp_path, max_tokens=3_000)
    assert "F30" not in [f["id"] for f in plain["ledger"]["facts"]] and plain["pinned_facts"] == []
    view = goal_ledger_view(tmp_path, max_tokens=3_000, pinned=["F30", "F99", "F30"])
    assert "F30" in [f["id"] for f in view["ledger"]["facts"]]
    assert [f["id"] for f in view["pinned_facts"]] == ["F30"]  # unknown ids and duplicates dropped


def test_formal_review_context_shows_pinned_facts_for_the_current_branch_only(tmp_path):
    goal, tree, first, sibling = branch(tmp_path)
    write_ledger(tmp_path, [fact(1, "周不通给出任务"), fact(2, "别的分支的事实")])
    (tmp_path / "ledger.json").write_text(json.dumps({
        **json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8")),
        "anchor": [{"id": "U1", "kind": "task", "text": "任务", "step": 0}],
    }, ensure_ascii=False), encoding="utf-8")
    pins = ObserverPins(tmp_path)
    pins.apply(tree, first.goal_id, ["F1"], [])
    pins.apply(tree, sibling.goal_id, ["F2"], [])
    goal.dispatch(first.goal_id, first.description)

    data = {}
    _attach_ledger(data, goal, SimpleNamespace(summary="汇报"))
    assert [f["id"] for f in data["observer_pinned_facts"]["facts"]] == ["F1"]
    assert "别的分支的事实" not in json.dumps(data["observer_pinned_facts"], ensure_ascii=False)
    assert "没有置顶的事实不等于没发生" in data["observer_pinned_facts"]["note"]
