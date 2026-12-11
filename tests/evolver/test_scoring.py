from pathlib import Path

from sn_agent.evolver.scoring import (
    SCORERS,
    completion_score,
    register_scorer,
    task_outcome_score,
)
from sn_agent.runtime.agent import TaskResult


def _result(tmp_path: Path, *, stop_reason: str, steps: int) -> TaskResult:
    return TaskResult(
        final_content="x", session_id="s", run_dir=tmp_path, steps=steps,
        stop_reason=stop_reason,
    )


def test_completion_score_pass_beats_fail(tmp_path):
    done = completion_score(_result(tmp_path, stop_reason="completed", steps=3))
    stuck = completion_score(_result(tmp_path, stop_reason="max_iterations", steps=30))
    assert done > 0.9
    assert stuck == 0.0


def test_completion_score_fewer_steps_ranks_higher(tmp_path):
    fast = completion_score(_result(tmp_path, stop_reason="completed", steps=2))
    slow = completion_score(_result(tmp_path, stop_reason="completed", steps=40))
    assert fast > slow


def test_task_outcome_score_does_not_treat_plain_final_as_success(tmp_path):
    unverified = _result(tmp_path, stop_reason="completed", steps=2)
    verified = _result(tmp_path, stop_reason="completed", steps=2)
    verified.task_outcome = "succeeded"

    assert task_outcome_score(unverified) == 0.25
    assert task_outcome_score(verified) == 1.0


def test_integrations_can_register_scorers_without_core_changes(tmp_path):
    register_scorer("artifact", lambda result: float(result.steps))
    assert SCORERS["artifact"](_result(tmp_path, stop_reason="completed", steps=7)) == 7.0
