from sn_agent.runtime.observation import observation_envelope
from sn_agent.runtime.verification import VerificationQueue


def test_verification_queue_prioritizes_low_cost_candidate():
    queue = VerificationQueue()
    queue.register({"claim": "slow", "next_action": "run slow check", "estimated_cost": 5})
    cheap = queue.register({"claim": "cheap", "next_action": "run cheap check", "estimated_cost": 1})

    assert cheap is not None
    assert queue.pending()[0].candidate_id == cheap.candidate_id
    assert "run cheap check" in str(queue.guidance_message())
    assert queue.guidance_message() is None
    assert queue.guidance_message() is None
    assert "run cheap check" in str(queue.guidance_message())
    assert queue.final_guard_message() is not None


def test_verification_result_resolves_candidate():
    queue = VerificationQueue()
    candidate = queue.register({"id": "v1", "claim": "works", "next_action": "run it"})
    assert candidate is not None

    queue.observe(observation_envelope({
        "verification_result": {"id": "v1", "status": "rejected", "summary": "failed"},
    }))

    assert queue.pending() == []
    assert queue.final_guard_message() is None


def test_verified_terminal_supersedes_pending_candidates():
    queue = VerificationQueue()
    queue.register({"id": "v1", "claim": "works", "next_action": "run it"})

    queue.observe(observation_envelope({
        "terminal_outcome": "completed",
        "evidence_refs": ["trace:9"],
    }))

    assert queue.pending() == []


def test_verification_queue_persists_and_resets(tmp_path):
    state_path = tmp_path / "verification.json"
    queue = VerificationQueue(state_path)
    queue.register({"id": "v1", "claim": "works", "next_action": "run it"})

    restored = VerificationQueue(state_path)
    assert [item.candidate_id for item in restored.pending()] == ["v1"]

    restored.reset()
    assert VerificationQueue(state_path).pending() == []


def test_persisted_live_process_handle_is_not_reused_after_restart(tmp_path):
    state_path = tmp_path / "verification.json"
    queue = VerificationQueue(state_path)
    candidate = queue.register({
        "id": "live", "claim": "worker completes", "next_action": "run worker",
        "tool_name": "exec", "tool_arguments": {"command": "worker"},
    })
    assert candidate is not None
    queue.record_execution(
        "exec", {"command": "worker"}, observation_envelope({"status": "running"}),
        step_ref="step:2",
        raw_result={"status": "running", "process_id": "proc-old"},
    )

    restored = VerificationQueue(state_path).get("live")
    assert restored is not None
    assert restored.active_process_id == ""
    assert restored.launch_execution_ref == "step:2"


def test_bound_action_execution_is_recorded_and_requires_resolution():
    queue = VerificationQueue()
    queue.register({
        "id": "v1",
        "claim": "check reaches target",
        "next_action": "run the check",
        "tool_name": "execute_check",
        "tool_arguments": {"target": "x"},
    })

    matched = queue.record_execution(
        "execute_check",
        {"target": "x"},
        observation_envelope({"status": "ok", "state": {"opaque": 1}}),
        step_ref="step:7",
    )

    assert matched is not None and matched.attempts == 1
    message = str(queue.guidance_message())
    assert "step:7" in message
    assert "Resolve the candidate now" in message


def test_pending_candidate_can_be_enriched_with_tool_binding():
    queue = VerificationQueue()
    original = queue.register({
        "id": "v1", "claim": "candidate works", "next_action": "run it",
    })
    enriched = queue.register({
        "id": "v1",
        "claim": "candidate works",
        "next_action": "run it",
        "tool_name": "execute",
        "tool_arguments": {"target": "x"},
        "source_evidence": ["step:2"],
    })

    assert enriched is original
    assert enriched is not None and enriched.tool_name == "execute"
    assert queue.matching_pending("execute", {"target": "x"}) is enriched
    # 候选是约束而非快照：注册时省略、调用时填上的可选参数不再导致失配。
    # 可选参数的默认值来自工具 execute() 的 Python 签名，注册时根本不会出现，
    # 严格相等会把这种完全正常的写法卡成无法自解的循环。
    assert queue.matching_pending("execute", {"target": "x", "timeout": 2}) is enriched
    # 但显式给出的键值仍必须一致。
    assert queue.matching_pending("execute", {"target": "y"}) is None
    assert queue.matching_pending("execute", {"timeout": 2}) is None


def test_failed_bound_action_automatically_rejects_candidate():
    queue = VerificationQueue()
    queue.register({
        "id": "v1",
        "claim": "action works",
        "next_action": "run it",
        "tool_name": "exec",
        "tool_arguments": {"command": "run-it"},
    })

    matched = queue.record_execution(
        "exec",
        {"command": "run-it"},
        observation_envelope("process exited with code 2"),
        step_ref="step:4",
        failed=True,
        failure_summary="process exited with code 2",
    )

    assert matched is not None and matched.status == "rejected"
    assert matched.last_execution_ref == "step:4"
    assert queue.pending() == []


def test_running_exec_is_resolved_only_by_its_terminal_process_result():
    queue = VerificationQueue()
    candidate = queue.register({
        "id": "v-process",
        "claim": "worker completes",
        "next_action": "run worker to completion",
        "tool_name": "exec",
        "tool_arguments": {"command": "run-worker"},
    })
    assert candidate is not None

    launched = queue.record_execution(
        "exec", {"command": "run-worker"},
        observation_envelope({"status": "running"}),
        step_ref="step:4",
        raw_result={"status": "running", "process_id": "proc-1"},
    )
    assert launched is candidate
    assert candidate.active_process_id == "proc-1"
    assert candidate.launch_execution_ref == "step:4"
    assert candidate.last_execution_ref == ""
    assert "write_stdin" in str(queue.guidance_message())

    terminal = queue.record_execution(
        "write_stdin", {"process_id": "proc-1", "wait_ms": 30_000},
        observation_envelope({"status": "exited"}),
        step_ref="step:5",
        raw_result={"status": "exited", "process_id": "proc-1", "exit_code": 0},
    )
    assert terminal is candidate
    assert candidate.active_process_id == ""
    assert candidate.last_execution_ref == "step:5"
