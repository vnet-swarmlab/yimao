"""方案A：闭环信号测试——observation 消费 judge_verdict/failed_tools、证据包、judge 打分链。"""

import types

import asyncio

from sn_agent.eval.judge import Judge, JudgeVerdict
from sn_agent.evolver.attribution_engine import Attribution
from sn_agent.evolver.evidence import build_evidence_map, build_weakness_evidence
from sn_agent.evolver.gate_runner import judge_task_score
from sn_agent.evolver.observation_builder import build_batch_from_runs
from sn_agent.evolver.patch_generator import generate
from sn_agent.evolver.weakness_miner import Weakness
from sn_agent.runtime.agent import _summarize_failed_tools
from sn_agent.runtime.trace import AgentStep, RunTrace, TraceRecorder


class TestFailedToolsSummary:
    def test_aggregates_and_ranks(self):
        events = (
            [{"name": "exec", "status": "error", "detail": "timeout"}] * 3
            + [{"name": "web_fetch", "status": "error", "detail": "404"}]
            + [{"name": "exec", "status": "ok"}]
        )
        out = _summarize_failed_tools(events)
        assert out[0] == {"name": "exec", "detail": "timeout", "count": 3}
        assert len(out) == 2  # ok 事件不计


class TestObservationSignals:
    def test_run_judge_verdict_used(self, tmp_path):
        rec = TraceRecorder(tmp_path / "runs" / "r1")
        # 自称完成，但 judge 判 fail
        rec.write_run(RunTrace(session_id="r1", task_type="qa", status="completed",
                               judge_verdict="fail"))
        batch = build_batch_from_runs([tmp_path / "runs" / "r1"])
        assert batch.observations[0].outcome == "fail"

    def test_explicit_verdicts_override_run_verdict(self, tmp_path):
        rec = TraceRecorder(tmp_path / "runs" / "r1")
        rec.write_run(RunTrace(session_id="r1", status="error", judge_verdict="fail"))
        batch = build_batch_from_runs([tmp_path / "runs" / "r1"], verdicts={"r1": "pass"})
        assert batch.observations[0].outcome == "pass"

    def test_error_signature_from_failed_tools(self, tmp_path):
        rec = TraceRecorder(tmp_path / "runs" / "r1")
        rec.write_run(RunTrace(
            session_id="r1", status="error",
            failed_tools=[{"name": "exec", "detail": "timeout after 30s", "count": 2}],
        ))
        batch = build_batch_from_runs([tmp_path / "runs" / "r1"])
        assert batch.observations[0].error_signature.startswith("tool:exec:timeout")


class TestEvidencePack:
    def _weakness(self, task_ids):
        return Weakness("wk-1", "recurring_error", "qa", "tool:exec", 1.0,
                        len(task_ids), evidence=task_ids)

    def test_builds_tail_trace_evidence(self, tmp_path):
        rec = TraceRecorder(tmp_path / "runs" / "r1")
        rec.write_run(RunTrace(
            session_id="r1", status="error", error="炸了",
            failed_tools=[{"name": "exec", "detail": "timeout", "count": 1}],
        ))
        rec.append_step(AgentStep(1, "t", "run tests", "r", "wm", "FAILED: timeout"))
        text = build_weakness_evidence(self._weakness(["r1"]), tmp_path)
        assert "失败 run r1" in text
        assert "run tests" in text and "timeout" in text

    def test_evidence_map_and_generate_threading(self, tmp_path):
        rec = TraceRecorder(tmp_path / "runs" / "r1")
        rec.write_run(RunTrace(session_id="r1", status="error"))
        wk = self._weakness(["r1"])
        emap = build_evidence_map([wk], tmp_path)
        seen = {}

        def content_fn(attr, evidence):
            seen[attr.weakness_id] = evidence
            return "补丁内容"

        attrs = [Attribution("wk-1", "prompt_rule", "qa", 0.7, "why")]
        cands = generate(attrs, content_fn=content_fn, evidence_map=emap)
        assert cands[0].content == "补丁内容"
        assert "失败 run r1" in seen["wk-1"]  # 证据确实进入生成

    def test_missing_runs_yield_empty_evidence(self, tmp_path):
        assert build_weakness_evidence(self._weakness(["nope"]), tmp_path) == ""


class _VerdictJudge(Judge):
    def __init__(self, verdict, score=None):
        self._verdict, self._score = verdict, score

    @property
    def version(self):
        return "j"

    async def evaluate(self, sample):
        return JudgeVerdict(sample.task_id, sample.task_type, self._verdict,
                            self._score, "", "j")


class TestJudgeTaskScore:
    def _result(self, final="done"):
        return types.SimpleNamespace(session_id="s", final_content=final, run_dir=None)

    def test_pass_uses_score_or_one(self):
        assert judge_task_score(_VerdictJudge("pass", 0.8), "t", self._result()) == 0.8
        assert judge_task_score(_VerdictJudge("pass"), "t", self._result()) == 1.0

    def test_fail_zero_and_error_none(self):
        assert judge_task_score(_VerdictJudge("fail"), "t", self._result()) == 0.0
        assert judge_task_score(_VerdictJudge("error"), "t", self._result()) is None

    def test_empty_final_is_fail(self):
        assert judge_task_score(_VerdictJudge("pass"), "t", self._result(final="")) == 0.0


def test_real_gate_cases_share_one_event_loop(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sn_agent.evolver import gate_runner

    loop_ids: list[int] = []

    async def fake_run_task(_task, **kwargs):
        loop_ids.append(id(asyncio.get_running_loop()))
        return types.SimpleNamespace(
            session_id=kwargs["session_id"], final_content="done",
            run_dir=tmp_path, stop_reason="completed", error=None,
        )

    monkeypatch.setattr(gate_runner, "run_task", fake_run_task)
    config = SimpleNamespace(agents=SimpleNamespace(
        defaults=SimpleNamespace(workspace=str(tmp_path))
    ))
    result = gate_runner.run_gate(
        "candidate", ["task-1", "task-2"], config=config, data_dir=tmp_path,
        scorer=lambda _result: 1.0,
    )

    assert result.n_seeds == 2
    assert len(loop_ids) == 4
    assert len(set(loop_ids)) == 1


def test_real_gate_abstains_on_case_transport_error(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sn_agent.evolver import gate_runner

    async def failed_run(_task, **kwargs):
        return types.SimpleNamespace(
            session_id=kwargs["session_id"], final_content=None,
            run_dir=tmp_path, stop_reason="llm_error",
            error='Post "https://chatgpt.com/backend-api/codex/responses": EOF',
        )

    monkeypatch.setattr(gate_runner, "run_task", failed_run)
    config = SimpleNamespace(agents=SimpleNamespace(
        defaults=SimpleNamespace(workspace=str(tmp_path))
    ))
    result = gate_runner.run_gate(
        "candidate", ["task"], config=config, data_dir=tmp_path,
        scorer=lambda _result: 0.0,
    )

    assert result.accepted is False
    assert result.method == "abstain_gate_execution_error"
    assert "EOF" in result.detail
