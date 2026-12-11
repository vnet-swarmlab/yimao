"""Regression coverage for verification commitment recovery loops."""

from types import SimpleNamespace

import pytest

from sn_agent.runtime.execution_commitment import ExecutionCommitmentGate
from sn_agent.runtime.observation import observation_envelope
from sn_agent.runtime.verification import VerificationQueue
from sn_agent.tools.implementations.shell import ExecTool
from sn_agent.tools.implementations.verification import VerificationTool
from sn_agent.tools.registry import ToolRegistry


def _call(name: str, arguments: dict):
    return SimpleNamespace(name=name, arguments=arguments)


@pytest.mark.asyncio
async def test_stringified_refs_and_abandon_do_not_lock_commitment_queue():
    """Reproduce the real register/read/bad-resolve/register/abandon sequence."""

    queue = VerificationQueue()
    registry = ToolRegistry()
    registry.register(VerificationTool(queue))
    gate = ExecutionCommitmentGate(threshold=1)
    gate.observe([observation_envelope("opaque initial inspection")])

    first_registration = {
        "action": "register",
        "candidate_id": "read-fix",
        "claim": "reading the file verifies the fix",
        "next_action": "read the file",
        "tool_name": "read_file",
        "tool_arguments": {"path": "worker.py"},
    }
    assert gate.reject_reason(
        [_call("verification", first_registration)], queue,
    ) is None
    registered = await registry.execute("verification", first_registration)
    assert registered["status"] == "ok"

    queue.record_execution(
        "read_file",
        {"path": "worker.py"},
        observation_envelope("unchanged file content"),
        step_ref="step:3",
    )

    # Some compatible providers encode nested arrays as JSON strings.  The
    # boundary repairs the type, and resolve uses the runtime-owned execution
    # reference instead of requiring the model to reproduce it.
    resolve_arguments = {
        "action": "resolve",
        "candidate_id": "read-fix",
        "status": "verified",
        "resolution": "file read completed",
        "evidence_refs": "[]",
    }
    normalized = registry.normalized_arguments("verification", resolve_arguments)
    assert normalized["evidence_refs"] == []
    assert gate.reject_reason([_call("verification", normalized)], queue) is None
    resolved = await registry.execute("verification", normalized)
    assert resolved["status"] == "ok"
    assert resolved["evidence_refs"] == ["step:3"]

    second_registration = {
        "action": "register",
        "candidate_id": "execute-fix",
        "claim": "execution verifies behavior",
        "next_action": "execute the fixed worker",
        "tool_name": "exec",
        "tool_arguments": {"command": "run-worker"},
    }
    assert gate.reject_reason(
        [_call("verification", second_registration)], queue,
    ) is None
    registered = await registry.execute("verification", second_registration)
    assert registered["status"] == "ok"

    abandon_arguments = {
        "action": "abandon",
        "candidate_id": "execute-fix",
        "resolution": "candidate was registered against the wrong command",
    }
    assert gate.reject_reason(
        [_call("verification", abandon_arguments)], queue,
    ) is None
    abandoned = await registry.execute("verification", abandon_arguments)

    assert abandoned["status"] == "ok"
    assert queue.pending() == []
    # Administrative cancellation does not manufacture task completion or
    # disarm execution discipline.
    assert gate.armed


@pytest.mark.asyncio
async def test_oversized_wait_hints_are_normalized_and_cannot_recreate_deadlock():
    """Regression for the observed 45000 registration -> 60000 execution loop."""

    queue = VerificationQueue()
    registry = ToolRegistry()
    registry.register(ExecTool())
    registry.register(VerificationTool(
        queue,
        argument_normalizer=registry.normalized_arguments,
        argument_preparer=registry.prepare_call,
    ))
    gate = ExecutionCommitmentGate(threshold=1)
    gate.observe([observation_envelope("opaque debugging history")])

    oversized = {
        "action": "register",
        "candidate_id": "mud-oversized-wait",
        "claim": "script reaches the prompt",
        "next_action": "run script",
        "status": "pending",
        "tool_name": "exec",
        "tool_arguments": {
            "command": "python3 mud_client.py",
            "yield_time_ms": 45_000,
        },
    }
    assert gate.reject_reason([_call("verification", oversized)], queue) is None
    registered = await registry.execute("verification", oversized)
    assert registered["status"] == "ok"
    assert registered["required_next_call"]["tool_arguments"]["yield_time_ms"] == 30_000

    # A later oversized hint canonicalizes to the same safe wait. It changes
    # only when control returns and must not miss the commitment binding.
    actual_arguments = {
        "command": "python3 mud_client.py",
        "yield_time_ms": 60_000,
    }
    actual_call = _call("exec", actual_arguments)
    assert gate.reject_reason([actual_call], queue) is None
    queue.record_execution(
        "exec",
        actual_arguments,
        observation_envelope({"status": "running", "process_id": "proc-live"}),
        step_ref="step:4",
        raw_result={"status": "running", "process_id": "proc-live"},
    )

    premature = await registry.execute("verification", {
        "action": "resolve",
        "candidate_id": "mud-oversized-wait",
        "status": "verified",
        "resolution": "the process only started",
    })
    assert premature["failure_category"] == "missing_evidence"

    queue.record_execution(
        "write_stdin",
        {"process_id": "proc-live", "wait_ms": 30_000},
        observation_envelope({"status": "exited", "process_id": "proc-live"}),
        step_ref="step:5",
        raw_result={"status": "exited", "process_id": "proc-live", "exit_code": 0},
    )

    resolved = await registry.execute("verification", {
        "action": "resolve",
        "candidate_id": "mud-oversized-wait",
        "status": "verified",
        "resolution": "the bound script started and returned a live process",
    })

    assert resolved["status"] == "ok"
    assert resolved["evidence_refs"] == ["step:5"]
    assert queue.pending() == []
