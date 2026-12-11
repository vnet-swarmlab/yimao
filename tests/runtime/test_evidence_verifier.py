from sn_agent.runtime.evidence_verifier import verify_step_references
from sn_agent.runtime.trace import AgentStep, TraceRecorder


def _append(recorder: TraceRecorder, response: str) -> None:
    recorder.append_step(AgentStep(
        step=1,
        timestamp="t",
        action="execute",
        reasoning="",
        working_memory="",
        environment_response=response,
        action_status="success",
    ))


def test_reference_existence_alone_does_not_verify_unrelated_claim(tmp_path):
    recorder = TraceRecorder(tmp_path)
    _append(recorder, "actual_score 0 target_score 6 phase running")

    result = verify_step_references(
        recorder, [1], before_step=2, claim="actual_score changed from 0 to 6",
    )

    assert not result.verified
    assert "not a verbatim excerpt" in result.reason


def test_claim_terms_must_be_present_in_referenced_observation(tmp_path):
    recorder = TraceRecorder(tmp_path)
    _append(recorder, "artifact report.json status completed")

    result = verify_step_references(
        recorder, [1], before_step=2, claim="artifact report.json status completed",
    )

    assert result.verified
    assert result.references == ("step:1",)


def test_failed_step_can_only_support_negative_resolution(tmp_path):
    recorder = TraceRecorder(tmp_path)
    recorder.append_step(AgentStep(
        step=1,
        timestamp="t",
        action="execute",
        reasoning="",
        working_memory="",
        environment_response="process exited with code 2: missing resource",
        action_status="error",
        tool_events=[{"name": "exec", "status": "error"}],
    ))

    assert not verify_step_references(recorder, [1], before_step=2).verified
    assert verify_step_references(
        recorder, [1], before_step=2, allow_failed=True,
    ).verified


def test_timed_out_process_output_can_verify_external_observation(tmp_path):
    recorder = TraceRecorder(tmp_path)
    recorder.append_step(AgentStep(
        step=1,
        timestamp="t",
        action='[{"tool": "write_stdin", "arguments": {"wait_ms": 15000}}]',
        reasoning="",
        working_memory="",
        environment_response=repr({
            "status": "exited",
            "output": "目前权限：(player)\n欢迎光临「炎黄群侠传」",
            "exit_code": -9,
            "timed_out": True,
            "timeout_kind": "wall",
        }),
        action_status="failed",
        failure_category="tool_error",
        tool_events=[{"name": "write_stdin", "status": "error", "detail": "process exited with code -9"}],
    ))

    result = verify_step_references(
        recorder, [1], before_step=2, claim="欢迎光临「炎黄群侠传」",
    )

    assert result.verified
    assert result.references == ("step:1",)
    assert result.source_references == ("step:1",)


def test_failed_process_without_timeout_is_not_recovered(tmp_path):
    recorder = TraceRecorder(tmp_path)
    recorder.append_step(AgentStep(
        step=1,
        timestamp="t",
        action='[{"tool": "write_stdin", "arguments": {}}]',
        reasoning="",
        working_memory="",
        environment_response=repr({
            "status": "exited",
            "output": "欢迎光临「炎黄群侠传」",
            "exit_code": 2,
            "timed_out": False,
        }),
        action_status="failed",
        failure_category="tool_error",
        tool_events=[{"name": "write_stdin", "status": "error", "detail": "process exited with code 2"}],
    ))

    assert not verify_step_references(
        recorder, [1], before_step=2, claim="欢迎光临「炎黄群侠传」",
    ).verified


def test_timed_out_control_tool_output_is_not_recovered(tmp_path):
    recorder = TraceRecorder(tmp_path)
    recorder.append_step(AgentStep(
        step=1,
        timestamp="t",
        action='[{"tool": "handoff_to_goal", "arguments": {}}]',
        reasoning="",
        working_memory="",
        environment_response=repr({
            "status": "exited",
            "output": "欢迎光临「炎黄群侠传」",
            "exit_code": -9,
            "timed_out": True,
        }),
        action_status="failed",
        failure_category="tool_error",
        tool_events=[{"name": "handoff_to_goal", "status": "error", "detail": "process exited with code -9"}],
    ))

    assert not verify_step_references(
        recorder, [1], before_step=2, claim="欢迎光临「炎黄群侠传」",
    ).verified
