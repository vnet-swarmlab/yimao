from __future__ import annotations

import json

import pytest

from sn_agent.runtime.events import EventStore
from sn_agent.runtime.kernel import AgentKernel
from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
from sn_agent.runtime.state import KernelPhase, RunState, RunStateReducer


def test_event_store_is_append_only_redacted_and_monotonic(tmp_path):
    path = tmp_path / "events.jsonl"
    store = EventStore(path, "run-1", parent_run_id="parent")

    first = store.append("run_started", {"password": "secret123456"})
    second = store.append("phase_changed", {"phase": "request_model"}, step=2)

    assert first.sequence == 1
    assert second.sequence == 2
    assert first.parent_run_id == "parent"
    assert "secret123456" not in path.read_text(encoding="utf-8")

    path.write_text(path.read_text(encoding="utf-8") + "broken\n", encoding="utf-8")
    restored = EventStore(path, "run-1")
    third = restored.append("run_completed", {})
    assert third.sequence == 3
    assert len(restored.read_all()) == 3


def test_run_state_replays_from_events(tmp_path):
    store = EventStore(tmp_path / "events.jsonl", "run-1")
    store.append("run_started", {"model": "model-a"})
    store.append(
        "phase_changed",
        {"phase": KernelPhase.REQUEST_MODEL.value, "iteration": 2},
    )
    store.append(
        "model_completed",
        {"tool_calls": ["exec"], "usage": {"prompt_tokens": 10}},
    )

    state = store.replay(RunStateReducer(), RunState("run-1"))
    assert state.status == "running"
    assert state.phase is KernelPhase.REQUEST_MODEL
    assert state.iteration == 2
    assert state.tool_calls == ("exec",)
    assert state.usage == {"prompt_tokens": 10}


def test_new_run_resets_transient_projection_fields(tmp_path):
    store = EventStore(tmp_path / "events.jsonl", "run-1")
    store.append("run_started", {"model": "model-a"})
    store.append(
        "model_completed",
        {"tool_calls": ["exec"], "usage": {"prompt_tokens": 10}},
    )
    store.append("run_completed", {"usage": {"prompt_tokens": 10}})
    store.append("run_started", {"model": "model-b"})

    state = store.replay(RunStateReducer(), RunState("run-1"))
    assert state.status == "running"
    assert state.model == "model-b"
    assert state.iteration == -1
    assert state.tool_calls == ()
    assert state.usage == {}


def test_kernel_restores_and_completes_materialized_state(tmp_path):
    path = tmp_path / "events.jsonl"
    kernel = AgentKernel("run-1", event_store=EventStore(path, "run-1"))
    kernel.start(model="model-a", max_iterations=5)
    kernel.transition(KernelPhase.PREPARE_CONTEXT, 0)
    kernel.transition(KernelPhase.CHECK_TERMINATION, 0)
    kernel.complete(
        final_content="ok",
        stop_reason="completed",
        error=None,
        usage={"completion_tokens": 3},
        task_outcome="succeeded",
    )

    restored = AgentKernel("run-1", event_store=EventStore(path, "run-1"))
    assert restored.state.status == "completed"
    assert restored.state.final_content == "ok"
    assert restored.state.phase is KernelPhase.CHECK_TERMINATION
    assert restored.state.usage == {"completion_tokens": 3}
    assert restored.state.task_outcome == "succeeded"

    lines = path.read_text(encoding="utf-8").splitlines()
    assert all(json.loads(line)["schema_version"] == 1 for line in lines)


def test_kernel_event_steps_continue_across_resumed_segments(tmp_path):
    path = tmp_path / "events.jsonl"
    store = EventStore(path, "run-1")
    kernel = AgentKernel("run-1", event_store=store)

    kernel.start(model="model-a", max_iterations=1, step_offset=12)
    changed = kernel.transition(KernelPhase.REQUEST_MODEL, 0)
    kernel.complete(
        final_content="ok",
        stop_reason="completed",
        error=None,
        usage={},
    )

    assert changed.step == 13
    assert store.read_all()[-1].step == 13
    assert store.read_all()[0].payload["step_offset"] == 12


def test_actions_reduced_materializes_canonical_outcome(tmp_path):
    store = EventStore(tmp_path / "events.jsonl", "run-1")
    store.append("run_started", {"model": "model-a"})
    store.append("actions_reduced", {
        "outcomes": [{
            "status": "failed",
            "failure_kind": "invalid_action",
            "state_fingerprint": "state-1",
            "observation_fingerprint": "observation-1",
        }, {
            "status": "success",
            "state_fingerprint": "state-2",
            "observation_fingerprint": "observation-2",
        }],
        "stagnation_count": 3,
    })

    state = store.replay(RunStateReducer(), RunState("run-1"))
    assert state.last_action_status == "failed"
    assert state.last_failure_kind == "invalid_action"
    assert state.last_state_fingerprint == "state-2"
    assert state.stagnation_count == 3

@pytest.mark.asyncio
async def test_runner_records_unhandled_failure(tmp_path):
    class FailingProvider:
        async def chat_with_retry(self, **kwargs):
            raise RuntimeError("provider unavailable")

    class EmptyTools:
        def get_definitions(self):
            return []

    event_store = EventStore(tmp_path / "events.jsonl", "run-1")
    kernel = AgentKernel("run-1", event_store=event_store)
    runner = AgentRunner(FailingProvider())

    with pytest.raises(RuntimeError, match="provider unavailable"):
        await runner.run(AgentRunSpec(
            initial_messages=[{"role": "user", "content": "test"}],
            tools=EmptyTools(),
            model="model-a",
            max_iterations=1,
            max_tool_result_chars=1000,
            kernel=kernel,
        ))

    assert kernel.state.status == "failed"
    assert event_store.read_all()[-1].event_type == "run_failed"
