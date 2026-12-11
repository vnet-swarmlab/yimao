from __future__ import annotations

import json

from sn_agent.runtime.runtime_fact_state import RuntimeFactStore


def test_runtime_fact_store_extracts_nested_structured_tool_state(tmp_path):
    path = tmp_path / "runtime_facts.json"
    store = RuntimeFactStore(path)

    store.observe(json.dumps({
        "ok": True,
        "event": "episode_completed",
        "evaluation": {"episodes_completed": 2, "current_episode": 3},
        "completed_episode": {"score": 0},
        "valid_actions": ["look", "north"],
    }))

    facts = store.compact()
    assert facts["ok"] is True
    assert facts["event"] == "episode_completed"
    assert facts["evaluation.episodes_completed"] == 2
    assert facts["evaluation.current_episode"] == 3
    assert facts["completed_episode.score"] == 0
    assert facts["valid_actions"] == ["look", "north"]
    assert path.exists()


def test_runtime_fact_store_restores_persisted_state(tmp_path):
    path = tmp_path / "runtime_facts.json"
    first = RuntimeFactStore(path)
    first.observe({"state": {"score": 10}})

    restored = RuntimeFactStore(path)

    assert restored.compact()["state.score"] == 10
