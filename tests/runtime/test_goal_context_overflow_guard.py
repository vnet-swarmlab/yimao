"""Regression tests for Goal reflection context overflow guards (Vending-Bench 262k bug)."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from pydantic import BaseModel

from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.communications import CommunicationLedger
from sn_agent.runtime.goal.goal_agent import GoalAgent
from sn_agent.runtime.goal.model_context import _bounded_goal_tree_dict, build_goal_context
from sn_agent.runtime.goal.observation_store import StoredObservation
from sn_agent.runtime.goal.structured_output import request_structured_json


def test_bounded_goal_tree_folds_large_completed_history_and_keeps_live_nodes(tmp_path):
    goal = GoalAgent.for_task("365-day vending business", run_dir=tmp_path, handoff=HandoffCoordinator())
    for i in range(40):
        gid = goal.runtime.tree.add_goal(f"Day {i + 1} replenishment", "g0")
        goal.runtime.tree.complete(gid, [f"verified day {i + 1} " + ("x" * 2000)])
    open_parent = goal.runtime.tree.add_goal("Phase: Q2 operations", "g0")
    open_leaf = goal.runtime.tree.add_goal("Day 41 active replenishment", open_parent)

    bounded = _bounded_goal_tree_dict(goal.runtime.tree, open_leaf)
    ids = {n["goal_id"] for n in bounded["nodes"]}
    assert "g0" in ids
    assert open_parent in ids
    assert open_leaf in ids
    assert bounded["goal_tree_summary"]["total"] == 43
    assert bounded["goal_tree_summary"]["omitted_terminal_goals"] == 34
    assert bounded["goal_tree_summary"]["all_open_and_blocked_goals_included"] is True
    assert len(json.dumps(bounded, ensure_ascii=False)) < len(json.dumps(goal.runtime.tree.to_dict(), ensure_ascii=False)) * 0.35


def test_communications_snapshot_caps_unbounded_pending_exchanges():
    ledger = CommunicationLedger()
    for i in range(60):
        ledger.rows.append({
            "exchange_id": i + 1,
            "status": "awaiting_goal",
            "target_task_id": "t-1",
            "summary": f"long message {i} " + ("y" * 400),
        })
    snap = ledger.snapshot("t-1", max_exchanges=12)
    assert len(snap["exchanges"]) == 12
    assert snap["omitted_exchanges"] == 48
    assert snap["exchanges"][-1]["exchange_id"] == 60
    assert snap["status_ranges"] == [{"first": 1, "last": 60, "status": "awaiting_goal", "meaning": snap["status_ranges"][0]["meaning"]}]


def test_compact_goal_context_passes_task_id_and_caps_communications(tmp_path):
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("Long task", run_dir=tmp_path, handoff=handoff)
    for i in range(30):
        handoff.communications.rows.append({
            "exchange_id": i + 1,
            "status": "awaiting_goal",
            "target_task_id": "t-active",
            "summary": f"pending {i}",
        })
    obs = StoredObservation("r1", "a", "summary", {"report_kind": "handoff"}, ())
    payload = json.loads(build_goal_context(goal, obs, compact=True))
    assert len(payload["communications"]["exchanges"]) == 6
    assert payload["communications"]["omitted_exchanges"] == 24


class _SimpleDecision(BaseModel):
    outcome: str


def test_request_structured_json_falls_back_to_compact_on_http_400_context_overflow():
    calls = []

    class _FakeProvider:
        async def chat_stream_with_retry(self, messages, **kwargs):
            calls.append((messages, dict(kwargs)))
            if len(calls) == 1:
                return SimpleNamespace(
                    content=(
                        "Error: {'message': \"This model's maximum context length is 262144 tokens. "
                        "However, your prompt contains at least 262145 input tokens.\"}"
                    ),
                    finish_reason="error",
                    usage={},
                    thinking_blocks=[],
                    reasoning_content="",
                )
            return SimpleNamespace(
                content='{"outcome": "continue"}',
                finish_reason="stop",
                usage={"prompt_tokens": 12000, "completion_tokens": 20},
                thinking_blocks=[],
                reasoning_content="",
            )

    normal_msgs = [{"role": "user", "content": "HUGE_PAYLOAD"}]
    compact_msgs = [{"role": "user", "content": "COMPACT_PAYLOAD"}]
    res = asyncio.run(
        request_structured_json(
            _FakeProvider(),
            normal_msgs,
            schema=_SimpleDecision,
            schema_name="goal_reflection",
            call_kwargs={"max_tokens": 32768},
            blank_length_messages=compact_msgs,
            blank_length_call_kwargs={"max_tokens": 65536},
            max_attempts=3,
        )
    )
    assert res.value.outcome == "continue"
    assert len(calls) == 2
    assert "HUGE_PAYLOAD" in calls[0][0][-1]["content"]
    assert "COMPACT_PAYLOAD" in calls[1][0][-1]["content"]
    # Must NOT double max_tokens on context overflow recovery
    assert calls[1][1]["max_tokens"] == 32768
    assert res.attempts[1].request_mode == "context_overflow_recovery"


def test_dispatched_supersedes_stale_awaiting_goal_from_old_task():
    ledger = CommunicationLedger()
    older_task = SimpleNamespace(goal_id="g10", task_id="task-older")
    old_task = SimpleNamespace(goal_id="g11", task_id="task-old")
    new_task = SimpleNamespace(goal_id="g12", task_id="task-new")
    stale = ledger.action_request(older_task, "handoff")
    active = ledger.attach_report(old_task, "rep-2", "handoff")
    assert stale["status"] == "awaiting_goal"
    assert active["status"] == "awaiting_goal"

    ledger.dispatched("rep-2", new_task)
    assert active["status"] == "redispatched"
    assert stale["status"] == "superseded"

