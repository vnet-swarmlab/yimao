from pathlib import Path

import pytest

from sn_agent.eval.judge import EvalSample, LLMJudge, ProgressJudge
from sn_agent.eval.progress import (
    ProgressSignal,
    objective_progress_delta,
    register_extractor,
)
from sn_agent.runtime.trace import AgentStep, TraceRecorder


class _FakeResponse:
    def __init__(self, content: str):
        self.content = content


class _FakeProvider:
    def __init__(self, content: str):
        self.content = content
        self.calls = 0

    async def chat_with_retry(self, *, messages, **kwargs):
        self.calls += 1
        return _FakeResponse(self.content)


def _artifact_delta(steps, reference):
    values = [
        step.environment_state["artifact_count"]
        for step in steps
        if isinstance(step.environment_state, dict)
        and isinstance(step.environment_state.get("artifact_count"), (int, float))
    ]
    if len(values) < 2:
        return None
    value = max(0.0, float(values[-1] - values[0]))
    normalized = min(1.0, value / reference) if reference > 0 else 0.0
    return ProgressSignal(value, normalized, f"artifact delta={value:g}", True)


register_extractor("artifact_delta", _artifact_delta)


def test_builtin_extractor_reads_generic_trace_progress():
    steps = [
        AgentStep(1, "t", "exec", "", "", "", objective_progress=0.2),
        AgentStep(2, "t", "exec", "", "", "", objective_progress=0.8),
    ]
    signal = objective_progress_delta(steps, reference=1.0)
    assert signal is not None
    assert signal.value == pytest.approx(0.6)
    assert signal.normalized == pytest.approx(0.6)


def _run_dir(tmp_path: Path, *values: int | None) -> Path:
    recorder = TraceRecorder(tmp_path)
    for index, value in enumerate(values, 1):
        state = {"artifact_count": value} if value is not None else None
        recorder.append_step(AgentStep(
            index, "t", "exec", "", "", "output", environment_state=state,
        ))
    return tmp_path


@pytest.mark.asyncio
async def test_registered_objective_progress_controls_verdict(tmp_path):
    provider = _FakeProvider('{"score": 0.1, "rationale": "process note"}')
    judge = ProgressJudge(
        provider, "m", extractors=["artifact_delta"], pass_threshold=0.3, reference=10,
    )
    verdict = await judge.evaluate(EvalSample(
        task_id="r1", task="build artifacts", candidate="done",
        run_dir=_run_dir(tmp_path, 2, 7),
    ))
    assert verdict.verdict == "pass"
    assert verdict.score == pytest.approx(0.5)
    assert "artifact delta=5" in verdict.rationale


@pytest.mark.asyncio
async def test_measured_stagnation_fails(tmp_path):
    provider = _FakeProvider('{"score": 0.9, "rationale": "looks fine"}')
    judge = ProgressJudge(
        provider, "m", extractors=["artifact_delta"], pass_threshold=0.3, reference=10,
    )
    verdict = await judge.evaluate(EvalSample(
        task_id="r1", task="build artifacts", candidate="stuck",
        run_dir=_run_dir(tmp_path, 2, 2),
    ))
    assert verdict.verdict == "fail"
    assert verdict.score == 0.0


@pytest.mark.asyncio
async def test_missing_signal_keeps_llm_diagnostic_only(tmp_path):
    provider = _FakeProvider('{"score": 0.8, "rationale": "verified"}')
    judge = ProgressJudge(provider, "m", extractors=["artifact_delta"], pass_threshold=0.3)
    verdict = await judge.evaluate(EvalSample(
        task_id="r1", task="answer", candidate="result",
        run_dir=_run_dir(tmp_path, None),
    ))
    assert provider.calls == 1
    assert verdict.verdict == "error"
    assert verdict.score is None


@pytest.mark.asyncio
async def test_llm_judge_unchanged():
    provider = _FakeProvider('{"verdict": "pass", "score": 1.0, "rationale": "ok"}')
    verdict = await LLMJudge(provider, "m").evaluate(
        EvalSample(task_id="r1", task="t", candidate="c")
    )
    assert verdict.verdict == "pass"
