import asyncio
import json
import sys
import types

import pytest

from sn_agent.runtime.ledger import LedgerStore, Op
from sn_agent.runtime.ledger.curator import Curator, CurationScheduler
from sn_agent.runtime.ledger.events import EventDetector
from sn_agent.runtime.ledger.refs import HistoryIndex
from sn_agent.runtime.ledger.updater import (
    CoreExtractor,
    LedgerUpdater,
    failure_signature,
    load_extractors,
)
from sn_agent.runtime.trace import AgentStep


def _step(n, *, action=None, response="ok", status="ok", state=None):
    return AgentStep(
        step=n, timestamp="t", reasoning="", working_memory="",
        action=action or json.dumps([{"tool": "send", "arguments": {"text": "look"}}]),
        environment_response=response, action_status=status, environment_state=state,
    )


def _record(run_dir, step):
    with (run_dir / "history.jsonl").open("a") as stream:
        stream.write(step.to_json() + "\n")


@pytest.fixture
def store(tmp_path):
    store = LedgerStore(tmp_path)
    store.goal_ids_fn = lambda: {"G1"}
    return store


# ---- program updater -------------------------------------------------------

def test_failure_signature_ignores_digits_and_whitespace():
    a = _step(1, response="Error 42:   no door", status="failed")
    b = _step(2, response="Error 17: no door", status="failed")
    assert failure_signature(a) == failure_signature(b)
    c = _step(3, action=json.dumps([{"tool": "send", "arguments": {"text": "north"}}]), status="failed")
    assert failure_signature(c) != failure_signature(a)
    waits = [_step(n, action=json.dumps([{"tool": "write_stdin", "arguments": {"chars": "help\n", "wait_ms": ms}}]),
                   status="failed") for n, ms in ((4, 3000), (5, 5000))]
    assert failure_signature(waits[0]) == failure_signature(waits[1])  # waiting longer is the same action


def test_core_extractor_failures_facts_and_readings(tmp_path, store):
    updater = LedgerUpdater(
        store,
        [CoreExtractor(focus_fn=lambda: "G1")],
        criteria_fn=lambda: [{"key": "silver", "observed_value": 32, "operator": ">=", "target": 50}],
    )
    for n in (1, 2):
        step = _step(n, response="Error: locked", status="failed", state={"room": "hall"})
        _record(tmp_path, step)
        updater.on_step(step)
    look = _step(3)
    _record(tmp_path, look)
    updater.on_step(look)
    state = store.state
    assert state["failures"][0]["count"] == 2 and state["failures"][0]["scope"] == "G1"
    room = [fact for fact in state["facts"] if fact.get("key") == "room"]
    assert len(room) == 1 and room[0]["confirmed_step"] == 2
    assert state["readings"]["silver"]["unchanged_steps"] == 2


class Plugin:
    name = "plugin"
    salient_keys = frozenset({"hp"})

    def extract(self, step, ledger):
        return [Op("add_fact", {"text": "plugin saw it", "evidence_refs": [f"step:{step.step}"]})]


def test_plugin_extractor_is_loaded(tmp_path, store):
    module = types.ModuleType("fake_ledger_plugin")
    module.Plugin = Plugin
    sys.modules["fake_ledger_plugin"] = module
    extractors = load_extractors(["core", "fake_ledger_plugin:Plugin"], core=CoreExtractor())
    updater = LedgerUpdater(store, extractors)
    assert updater.salient_keys == {"hp"}
    step = _step(1)
    _record(tmp_path, step)
    updater.on_step(step)
    assert store.state["facts"][0]["text"] == "plugin saw it"
    with pytest.raises(ValueError):
        load_extractors(["no_colon"], core=CoreExtractor())


# ---- events -----------------------------------------------------------------

def _state_with(store, **curation):
    store.state["curation"].update(curation)
    return store.state


def test_event_focus_change(store):
    goal = {"focus": "G1", "status": {"G1": "open"}}
    detector = EventDetector(goal_state_fn=lambda: (goal["focus"], dict(goal["status"])))
    assert detector.detect(store.state, 1) == []
    assert not [e for e in detector.detect(store.state, 2) if e["type"] == "E-1"]
    goal["status"]["G1"] = "completed"
    assert [e["type"] for e in detector.detect(store.state, 3)] == ["E-1"]


def test_event_reading_change_stagnation_failure_periodic(tmp_path, store):
    detector = EventDetector(periodic_steps=8, stagnation_steps=2, repeated_failure_threshold=2)
    for n in range(1, 4):
        _record(tmp_path, _step(n))
    store.apply([Op("set_reading", {"key": "s", "value": 1})], writer="program", step=1)
    assert detector.detect(store.state, 1) == []  # first sighting is not a change
    store.apply([Op("set_reading", {"key": "s", "value": 2})], writer="program", step=2)
    assert "E-2" in [e["type"] for e in detector.detect(store.state, 2)]
    store.apply([Op("set_reading", {"key": "s", "value": 2})], writer="program", step=3)
    store.apply([Op("set_reading", {"key": "s", "value": 2})], writer="program", step=4)
    assert "E-3" in [e["type"] for e in detector.detect(_state_with(store, last_success_step=1), 4)]
    assert "E-3" not in [e["type"] for e in detector.detect(_state_with(store, last_success_step=3), 4)]
    store.apply([Op("upsert_failure", {"signature": "x", "summary": "s"})], writer="program", step=5)
    assert "E-4" not in [e["type"] for e in detector.detect(store.state, 5)]
    store.apply([Op("upsert_failure", {"signature": "x", "summary": "s"})], writer="program", step=6)
    assert "E-4" in [e["type"] for e in detector.detect(store.state, 6)]
    types_at_9 = [e["type"] for e in detector.detect(_state_with(store, last_success_step=0), 9)]
    assert "E-6" in types_at_9


def test_satisfied_criteria_do_not_stagnate(store):
    detector = EventDetector(stagnation_steps=1)
    for n in (1, 2, 3):
        store.apply([Op("set_reading", {"key": "done", "value": True, "satisfied": True})],
                    writer="program", step=n)
    assert "E-3" not in [e["type"] for e in detector.detect(store.state, 3)]
    store.apply([Op("set_reading", {"key": "s", "value": 0}), Op("set_reading", {"key": "s", "value": 0})],
                writer="program", step=3)
    assert "E-3" in [e["type"] for e in detector.detect(store.state, 3)]


def test_unobserved_criteria_do_not_stagnate(store):
    detector = EventDetector(stagnation_steps=1)
    for n in (1, 2, 3):
        store.apply([Op("set_reading", {"key": "account", "value": None})], writer="program", step=n)
    assert "E-3" not in [e["type"] for e in detector.detect(store.state, 3)]


def test_successful_repeats_are_recorded(tmp_path, store):
    updater = LedgerUpdater(store, [CoreExtractor(focus_fn=lambda: "G1", repeat_window=5)])
    help_ = json.dumps([{"tool": "send", "arguments": {"text": "help newbie"}}])
    read = json.dumps([{"tool": "context_resource_read", "arguments": {"resource_id": "step:1"}}])
    poll = json.dumps([{"tool": "write_stdin", "arguments": {}}])
    steps = [_step(1, action=help_, response="Newbie guide 1"), _step(2, action=read, response="a"),
             _step(3, action=poll, response=""), _step(4, action=poll, response=""),
             _step(5, action=help_, response="Newbie guide 2"), _step(6, action=read, response="b"),
             _step(20, action=help_, response="Newbie guide 3")]  # outside the window again
    for step in steps:
        _record(tmp_path, step)
        updater.on_step(step)
    repeats = store.state["failures"]
    assert [x["kind"] for x in repeats] == ["repeat", "repeat"]
    assert repeats[0]["summary"].startswith("重复无新信息：send")
    assert repeats[0]["evidence_refs"] == ["step:1", "step:5"] and repeats[0]["count"] == 1
    assert repeats[1]["evidence_refs"] == ["step:2", "step:6"]
    detector = EventDetector(repeated_failure_threshold=2)
    assert "E-4" not in [e["type"] for e in detector.detect(store.state, 20)]
    assert "E-4" in [e["type"] for e in detector.detect(store.state, 6)]
    assert "E-6" not in [e["type"] for e in detector.detect(_state_with(store, last_success_step=4), 9)]


# ---- curator and scheduler ---------------------------------------------------

class FakeProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def chat_stream_with_retry(self, messages, **kwargs):
        self.calls.append(messages)
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if item == "sleep":
            await asyncio.sleep(1)
        return types.SimpleNamespace(content=item, finish_reason="stop", usage={"prompt_tokens": 5})


def _scheduler(tmp_path, store, provider, **kwargs):
    curator = Curator(provider, model="m", timeout_seconds=kwargs.pop("timeout", 5))
    return CurationScheduler(
        store, curator, EventDetector(periodic_steps=100), history=HistoryIndex(tmp_path),
        focus_fn=lambda: {"goal_id": "G1", "path": [{"goal_id": "G1", "description": "d"}]},
        goal_ids_fn=lambda: ["G1"], **kwargs,
    )


def test_curator_payload_shrinks_to_budget(tmp_path, store):
    curator = Curator(None, model="m", max_input_tokens=2_500)
    turns = [{"step": n, "action": "a", "environment_response": "门锁住了 " * 600} for n in range(1, 6)]
    payload, covered = curator.build_payload(store.state, step=5, focus={"path": []},
                                             valid_goal_ids=[], events=[], turns=turns)
    kept = [turn["step"] for turn in payload["uncurated_turns"]]
    assert kept == list(range(1, len(kept) + 1)) and len(kept) < 5  # the newest wait, none skipped
    assert covered == kept[-1]
    assert "step:1" in payload["uncurated_turns"][0]["response"]


def test_curator_sees_every_fact_compactly(tmp_path, store):
    _record(tmp_path, _step(1))
    store.apply([Op("add_fact", {"text": f"规则{n}", "status": "verified", "evidence_refs": ["step:1"]})
                 for n in range(60)], writer="program", step=1)
    payload, _ = Curator(None, model="m").build_payload(store.state, step=1, focus={"path": []},
                                                        valid_goal_ids=[], events=[], turns=[])
    facts = payload["ledger"]["facts"]
    assert len(facts) == 60 and set(facts[0]) == {"id", "text", "scope", "status", "kind"}
    assert facts[0]["kind"] == "progress"  # unlabeled: not guessed, kept out of long-term memory (stage 2 K)


def test_scheduler_curates_backlog_in_batches_without_gaps(tmp_path, store):
    for n in range(1, 6):
        _record(tmp_path, _step(n, response="门锁住了 " * 600))
    provider = FakeProvider([json.dumps({"ops": []})] * 2)
    curator = Curator(provider, model="m", max_input_tokens=2_500)
    scheduler = CurationScheduler(store, curator, EventDetector(periodic_steps=100), history=HistoryIndex(tmp_path),
                                  focus_fn=lambda: {"path": []}, goal_ids_fn=lambda: [])
    scheduler.request("E-6", "periodic", 5)
    assert asyncio.run(scheduler.maybe_run(5)) == "ok"
    sent = [json.loads(call[-1]["content"])["uncurated_turns"] for call in provider.calls]
    steps = [turn["step"] for batch in sent for turn in batch]
    assert len(sent) == 2 and steps == list(range(1, len(steps) + 1))  # second batch picks up where the first stopped
    assert store.state["curation"]["curated_through_step"] == steps[-1]
    assert (store.state["curation"]["pending_events"] == []) == (steps[-1] == 5)


def test_scheduler_merges_events_and_applies_diff(tmp_path, store):
    for n in (1, 2, 3):
        _record(tmp_path, _step(n, response=f"r{n}"))
    reply = json.dumps({"ops": [
        {"op": "add_fact", "text": "door is locked", "scope": "G1", "status": "verified",
         "evidence_refs": ["step:2"]},
    ]})
    provider = FakeProvider([reply])
    scheduler = _scheduler(tmp_path, store, provider)
    scheduler.request("E-4", "X1", 3)
    scheduler.request("E-2", "s", 3)
    assert asyncio.run(scheduler.maybe_run(3)) == "ok"
    assert len(provider.calls) == 1
    sent = provider.calls[0][-1]["content"]
    assert '"E-2"' in sent and '"E-4"' in sent
    assert store.state["facts"][0]["text"] == "door is locked"
    assert store.state["curation"]["curated_through_step"] == 3
    assert store.state["curation"]["pending_events"] == []


def test_curator_marks_a_restated_long_term_fact(tmp_path, store):
    _record(tmp_path, _step(1, response="你手疾眼快，猛地一收钓竿"))
    reply = json.dumps({"ops": [
        {"op": "add_fact", "text": "浮子剧烈震荡时 draw diao gan 收杆", "status": "verified",
         "evidence_refs": ["step:1"], "same_as": "M1"},
        {"op": "add_fact", "text": "鱼饵每块 7 文", "status": "verified", "evidence_refs": ["step:1"], "same_as": "M9"},
    ]})
    provider = FakeProvider([reply])
    queries = []

    def memory(query):
        queries.append(query)
        return [{"key": "k-draw", "text": "钓鱼收杆指令为 draw diao gan"}]

    scheduler = _scheduler(tmp_path, store, provider, memory_fn=memory)
    scheduler.request("E-5", "handoff", 1)
    assert asyncio.run(scheduler.maybe_run(1)) == "ok"
    assert "收钓竿" in queries[0]
    sent = json.loads(provider.calls[0][-1]["content"])
    assert sent["memory_facts"] == [{"id": "M1", "text": "钓鱼收杆指令为 draw diao gan"}]
    draw, bait = store.state["facts"]
    assert draw["memory_key"] == "k-draw" and "memory_key" not in bait and "same_as" not in bait


def test_curator_refutes_a_long_term_fact_only_with_a_verified_receipt(tmp_path, store):
    _record(tmp_path, _step(1, response="the intensity of the fireball blasts the chest open"))
    reply = json.dumps({"ops": [
        {"op": "add_fact", "text": "在 treasury 对地上的木箱念 fwoosh 会炸开箱子", "status": "verified",
         "evidence_refs": ["step:1"], "contradicts": "M1"},
        {"op": "add_fact", "text": "fwoosh 也许能烧门", "status": "assumed", "evidence_refs": ["step:1"],
         "contradicts": "M1"},
    ]})
    scheduler = _scheduler(tmp_path, store, FakeProvider([reply]),
                           memory_fn=lambda query: [{"key": "k-useless", "text": "无效：念 fwoosh 不加分"}])
    scheduler.request("E-5", "handoff", 1)
    assert asyncio.run(scheduler.maybe_run(1)) == "ok"
    blast, guess = store.state["facts"]
    assert blast["refutes_memory"] == "k-useless" and "refutes_memory" not in guess and "contradicts" not in guess


def test_scheduler_min_interval_and_urgent_events(tmp_path, store):
    _record(tmp_path, _step(1))
    provider = FakeProvider([json.dumps({"ops": []}), json.dumps({"ops": []})])
    scheduler = _scheduler(tmp_path, store, provider, min_interval_steps=5)
    store.state["curation"]["last_attempt_step"] = 1
    scheduler.request("E-6", "periodic", 1)
    assert asyncio.run(scheduler.maybe_run(2)) == "deferred"
    scheduler.request("E-5", "handoff", 2)
    assert asyncio.run(scheduler.maybe_run(2)) == "ok"


def test_scheduler_failure_keeps_events_and_does_not_retry(tmp_path, store):
    _record(tmp_path, _step(1))
    provider = FakeProvider(["not json at all", "still not json", "sleep"])
    scheduler = _scheduler(tmp_path, store, provider, timeout=0.2)
    scheduler.request("E-1", "focus", 1)
    assert asyncio.run(scheduler.maybe_run(1)) == "failed"
    assert len(provider.calls) == 2  # two parse attempts, no extra retry
    assert store.state["curation"]["pending_events"][0]["type"] == "E-1"
    assert asyncio.run(scheduler.maybe_run(2)) == "failed"  # timeout
    rows = [json.loads(line) for line in (tmp_path / "ledger_rejections.jsonl").read_text().splitlines()]
    assert [row["type"] for row in rows] == ["curation_failed", "curation_failed"]


def test_background_curation_does_not_block_and_keeps_new_events(tmp_path, store):
    for n in (1, 2):
        _record(tmp_path, _step(n, response=f"r{n}"))
    gate = asyncio.Event()

    class SlowProvider(FakeProvider):
        async def chat_stream_with_retry(self, messages, **kwargs):
            await gate.wait()
            return await super().chat_stream_with_retry(messages, **kwargs)

    provider = SlowProvider([json.dumps({"ops": []})] * 2)
    scheduler = _scheduler(tmp_path, store, provider)

    async def scenario():
        scheduler.request("E-6", "periodic", 2)
        scheduler.run_in_background(2)  # returns at once
        await asyncio.sleep(0)
        scheduler.run_in_background(2)  # one batch in flight
        scheduler.request("E-4", "X1", 2)  # raised while the curator runs
        scheduler.request("E-5", "handoff", 2)
        waiting = asyncio.create_task(scheduler.maybe_run(2))
        await asyncio.sleep(0.05)
        assert not waiting.done()  # synchronous callers wait for the in-flight batch
        gate.set()
        return await waiting

    assert asyncio.run(scenario()) == "ok"
    assert len(provider.calls) == 2
    assert '"E-4"' in provider.calls[1][-1]["content"]  # the late event was not dropped
    assert store.state["curation"]["pending_events"] == []


def test_running_polls_are_not_counted_as_repeats(tmp_path, store):
    updater = LedgerUpdater(store, [CoreExtractor(focus_fn=lambda: "G1", repeat_window=10)])
    py_poll = json.dumps([{"tool": "python", "arguments": {"code": ""}}])
    sh_poll = json.dumps([{"tool": "write_stdin", "arguments": {"process_id": "p1"}}])
    sh_cmd = json.dumps([{"tool": "write_stdin", "arguments": {"process_id": "p1", "chars": "help\n"}}])
    running_py = json.dumps({"status": "running", "output": "(no output)", "run_id": 1, "elapsed_s": 30.0})
    running_sh = json.dumps({"status": "running", "output": "(no new output)", "process_id": "p1"})
    steps = [
        _step(1, action=py_poll, response=running_py, status="running"),
        _step(2, action=py_poll, response=running_py, status="running"),
        _step(3, action=sh_poll, response=running_sh, status="running"),
        _step(4, action=sh_poll, response=running_sh, status="running"),
        # Interactive commands sent to a live process still count as repeats.
        _step(5, action=sh_cmd, response=running_sh, status="running"),
        _step(6, action=sh_cmd, response=running_sh, status="running"),
    ]
    for step in steps:
        _record(tmp_path, step)
        updater.on_step(step)
    repeats = store.state["failures"]
    assert len(repeats) == 1
    assert repeats[0]["kind"] == "repeat"
    assert repeats[0]["evidence_refs"] == ["step:5", "step:6"]


def test_background_curation_starts_early_before_turns_leave_the_view(tmp_path, store):
    for n in range(1, 13):
        _record(tmp_path, _step(n, response=f"r{n}"))
    provider = FakeProvider([json.dumps({"ops": []})])
    scheduler = _scheduler(tmp_path, store, provider)

    async def scenario():
        scheduler.run_in_background(11)  # below half the 24-turn working set
        await scheduler._background
        assert provider.calls == []
        scheduler.run_in_background(12)  # half the working set: curate now, in the background
        await scheduler._background

    asyncio.run(scenario())
    assert len(provider.calls) == 1
    assert store.state["curation"]["curated_through_step"] == 12
