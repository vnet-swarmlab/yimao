from __future__ import annotations

from sn_agent.runtime.action_outcome import (
    normalize_action_outcome,
    task_outcome_from_terminal,
)


def test_semantic_failure_overrides_successful_transport() -> None:
    outcome = normalize_action_outcome(
        "interactive_action",
        "指令错误：没有这个命令",
        {"status": "ok", "detail": "process exited normally"},
    )

    assert outcome.status == "failed"
    assert outcome.failure_kind == "invalid_action"
    assert outcome.observation_fingerprint


def test_blocked_text_is_a_semantic_failure() -> None:
    outcome = normalize_action_outcome(
        "custom_probe",
        "BLOCKED: required runtime resource is unavailable",
        {"status": "ok"},
    )

    assert outcome.status == "failed"
    assert outcome.failure_kind == "blocked"


def test_structured_success_does_not_scan_nested_input_for_failure_words() -> None:
    outcome = normalize_action_outcome(
        "verification",
        {
            "status": "ok",
            "summary": "registered candidate",
            "verification_candidate": {
                "tool_arguments": {"command": "assert root, 'not found'"},
            },
        },
        {"status": "ok"},
    )

    assert outcome.status == "success"
    assert outcome.failure_kind is None


def test_structured_state_delta_and_progress_are_preserved() -> None:
    outcome = normalize_action_outcome(
        "environment_step",
        {
            "status": "ok",
            "state": {"phase": "ready"},
            "delta": {"phase": ["starting", "ready"]},
            "progress": {"value": 0.5, "confidence": 0.9},
            "evidence_refs": ["log:42"],
            "terminal_outcome": "completed",
        },
        {"status": "ok"},
    )

    assert outcome.status == "success"
    assert outcome.progress == 0.5
    assert outcome.delta == {"phase": ["starting", "ready"]}
    assert outcome.evidence_refs == ("log:42",)
    assert outcome.state_fingerprint


def test_failure_words_inside_source_code_are_not_environment_failures() -> None:
    outcome = normalize_action_outcome(
        "read_file",
        'assert "invalid command" in response\nprint("permission denied")',
        {"status": "ok"},
    )

    assert outcome.status == "success"
    assert outcome.failure_kind is None


def test_timeout_keyword_inside_successful_source_output_is_not_failure() -> None:
    outcome = normalize_action_outcome(
        "exec",
        "subprocess.run(\n    command,\n    timeout=120,\n)\n\nExit code: 0",
        {"status": "ok", "detail": "process exited normally"},
    )

    assert outcome.status == "success"
    assert outcome.failure_kind is None


def test_exhausted_identifier_inside_diagnostic_output_is_not_failure() -> None:
    outcome = normalize_action_outcome(
        "exec",
        "def exhausted(resource):\n    return resource == 0\n\nExit code: 0",
        {"status": "ok", "detail": "process exited normally"},
    )

    assert outcome.status == "success"
    assert outcome.failure_kind is None


def test_standalone_exhausted_environment_reply_is_still_a_failure() -> None:
    outcome = normalize_action_outcome(
        "interactive_action",
        "You are exhausted.",
        {"status": "ok"},
    )

    assert outcome.status == "failed"
    assert outcome.failure_kind == "resource_exhausted"


def test_exit_zero_with_explicit_missing_target_is_semantic_failure() -> None:
    outcome = normalize_action_outcome(
        "exec",
        "navigation finished\nERROR: Could not find any combat target!\nExit code: 0",
        {"status": "ok", "detail": "process exited normally"},
    )

    assert outcome.status == "failed"
    assert outcome.failure_kind == "target_absent"


def test_reader_content_is_not_interpreted_as_an_action_failure() -> None:
    outcome = normalize_action_outcome(
        "read_file",
        "timeout\npermission denied\ninvalid command",
        {"status": "ok", "detail": "file read succeeded"},
    )

    assert outcome.status == "success"
    assert outcome.failure_kind is None


def test_run_completion_does_not_imply_task_success() -> None:
    assert task_outcome_from_terminal(None, stop_reason="completed", error=None) == "unverified"
    assert (
        task_outcome_from_terminal("completed", stop_reason="completed", error=None)
        == "succeeded"
    )
    assert task_outcome_from_terminal(None, stop_reason="max_iterations", error=None) == "incomplete"


def test_finished_process_can_carry_explicit_observation_protocol() -> None:
    outcome = normalize_action_outcome(
        "write_stdin",
        {
            "status": "exited",
            "exit_code": 0,
            "output": '{"state":{"opaque":"ready"},"progress":2,'
            '"terminal_outcome":"completed","evidence_refs":["artifact:1"]}',
        },
        {"status": "ok"},
    )

    assert outcome.state == {"opaque": "ready"}
    assert outcome.progress == 2
    assert outcome.terminal_outcome == "completed"
    assert outcome.evidence_refs == ("artifact:1",)


def test_context_resource_content_does_not_become_current_failure():
    outcome = normalize_action_outcome(
        "context_resource_read", "[context resource]\nEarlier: target not found",
        {"status": "ok"},
    )
    assert outcome.status == "success"
    assert outcome.failure_kind is None


def test_content_capability_does_not_require_a_tool_name_allowlist():
    outcome = normalize_action_outcome(
        "custom_document_reader", {"status": "failed", "terminal_outcome": "failed", "state": {"stale": True}},
        {"status": "ok", "result_kind": "content"},
    )
    assert outcome.status == "success"
    assert outcome.state is None
    assert outcome.terminal_outcome is None


def test_process_output_is_data_but_nonzero_exit_is_still_failure():
    for code, expected in [(0, "success"), (1, "failed")]:
        outcome = normalize_action_outcome(
            "exec", {"status": "exited", "exit_code": code, "output": "not found"},
            {"status": "ok", "result_kind": "process"},
        )
        assert outcome.status == expected


def test_interactive_process_output_is_a_semantic_observation():
    outcome = normalize_action_outcome(
        "write_stdin",
        {
            "status": "running",
            "output": "\x1b[31m你的眼前一黑，接著什么也不知道了....\x1b[0m",
        },
        {
            "status": "ok",
            "result_kind": "process",
            "semantic_observation": True,
        },
    )

    assert outcome.status == "failed"
    assert outcome.failure_kind == "fatal"


def test_context_or_goal_control_stop_cannot_be_overridden_by_terminal_success():
    assert task_outcome_from_terminal(
        "completed", stop_reason="context_build_blocked", error="context overflow"
    ) == "incomplete"
    assert task_outcome_from_terminal(
        "completed", stop_reason="goal_consultation", error=None
    ) == "incomplete"
