from types import SimpleNamespace

from sn_agent.runtime.goal.dashboard import build_dashboard_data
from sn_agent.runtime.goal.model_goal_reviewer import _apply_goal_ledger_updates, _InterpretationPayload
from sn_agent.runtime.ledger import LedgerStore
from sn_agent.runtime.ledger.hook import goal_view_for, register_anchor
from sn_agent.runtime.ledger.store import goal_ledger_view


def test_anchor_registration_is_verbatim_and_deduplicated(tmp_path):
    store = LedgerStore(tmp_path)
    assert register_anchor(store, "  拿到通行证并出城  ", step=0) == "U1"
    assert register_anchor(store, "拿到通行证并出城", step=3) is None  # same words after a rebuild
    assert register_anchor(store, "不要卖玉佩", step=4) == "U2"
    assert [(a["kind"], a["text"]) for a in store.state["anchor"]] == [
        ("task", "拿到通行证并出城"), ("correction", "不要卖玉佩")]


def test_goal_less_view_uses_latest_task_anchor(tmp_path):
    store = LedgerStore(tmp_path)
    register_anchor(store, "整理日志", step=0)
    view = goal_view_for(SimpleNamespace(_ledger=store, _goal_runtime=None))
    assert view.focus_id == "root" and view.path[0]["description"] == "整理日志"


def test_goal_writes_interpretations_and_focus_notes(tmp_path):
    store = LedgerStore(tmp_path)
    store.goal_ids_fn = lambda: {"root", "g1"}
    register_anchor(store, "拿到通行证", step=0)
    goal_agent = SimpleNamespace(
        handoff=SimpleNamespace(active_authorization=SimpleNamespace(goal_id="g1")),
        runtime=SimpleNamespace(tree=SimpleNamespace(focused_goal_id="g1")),
    )
    session = SimpleNamespace(_ledger=store, _ledger_step=lambda: 2)
    _apply_goal_ledger_updates(session, goal_agent, SimpleNamespace(next_goal_id=None), {
        "interpretations": [_InterpretationPayload(text="通行证在驿站买", anchor_refs=["U1"]),
                            _InterpretationPayload(text="无依据的解读", anchor_refs=[])],
        "exclusions": ["出城"], "advisory": "先问价",
    })
    assert [i["text"] for i in store.state["interpretations"]] == ["通行证在驿站买"]  # V-9 rejects the other
    assert store.state["focus_notes"]["g1"]["exclusions"] == ["出城"]
    assert store.state["focus_notes"]["__latest__"]["advisory"] == "先问价"


def test_goal_view_expands_cited_facts_and_dashboard_panel(tmp_path):
    store = LedgerStore(tmp_path)
    register_anchor(store, "任务", step=0)
    store.apply([{"op": "add_fact", "args": {"text": "门锁着"}}], writer="curator", step=1)
    view = goal_ledger_view(tmp_path, mentioned="已确认（F1），另见 F9")
    assert view["anchor"][0]["text"] == "任务"
    assert [f["id"] for f in view["referenced_facts"]] == ["F1"]
    assert view["unresolved_fact_refs"] == ["F9"]
    panel = build_dashboard_data(tmp_path)["ledger"]
    assert panel["available"] and panel["facts"][0]["text"] == "门锁着"
    assert build_dashboard_data(tmp_path / "missing")["ledger"] == {"available": False}


def test_goal_ledger_view_drops_the_middle_within_budget(tmp_path):
    store = LedgerStore(tmp_path)
    register_anchor(store, "任务", step=0)
    for n in range(1, 61):
        store.apply([{"op": "add_fact", "args": {"text": f"规则{n} " + "细节" * 40}}], writer="program", step=n)
    roomy = goal_ledger_view(tmp_path)["ledger"]
    assert len(roomy["facts"]) == 60 and "omitted_facts" not in roomy
    tight = goal_ledger_view(tmp_path, max_tokens=3_000)["ledger"]
    ids = [f["id"] for f in tight["facts"]]
    assert 0 < len(ids) < 60 and tight["omitted_facts"]["count"] == 60 - len(ids)
    assert ids[0] == "F1" and ids[-1] == "F60" and "F30" not in ids  # earliest and newest kept, in id order
