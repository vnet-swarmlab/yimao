"""S0.4 LLM-as-judge 骨架测试。"""

import types

from sn_agent.eval.judge import (
    EvalSample,
    LLMJudge,
    evaluate_all,
    parse_judge_output,
)


class _FakeProvider:
    """最小 provider 桩：记录调用并返回预置 content。"""

    def __init__(self, content, raise_exc=None):
        self.content = content
        self.raise_exc = raise_exc
        self.calls = []

    async def chat_with_retry(self, **kwargs):
        self.calls.append(kwargs)
        if self.raise_exc:
            raise self.raise_exc
        return types.SimpleNamespace(content=self.content)


class TestParseJudgeOutput:
    def test_full_json_pass(self):
        v, s, r = parse_judge_output('{"verdict":"pass","score":0.9,"rationale":"ok"}')
        assert (v, s, r) == ("pass", 0.9, "ok")

    def test_fenced_json_fail(self):
        text = 'here:\n```json\n{"verdict":"fail","score":0.1}\n```'
        v, s, r = parse_judge_output(text)
        assert v == "fail" and s == 0.1

    def test_verdict_aliases(self):
        assert parse_judge_output('{"verdict":"YES"}')[0] == "pass"
        assert parse_judge_output('{"verdict":"no"}')[0] == "fail"

    def test_score_only_fallback(self):
        assert parse_judge_output('{"score":0.8}')[0] == "pass"
        assert parse_judge_output('{"score":0.2}')[0] == "fail"

    def test_score_clamped(self):
        assert parse_judge_output('{"verdict":"pass","score":5}')[1] == 1.0

    def test_unparseable_is_error(self):
        assert parse_judge_output("not json at all")[0] == "error"
        assert parse_judge_output("")[0] == "error"


class TestLLMJudge:
    async def test_evaluate_records_version_and_verdict(self):
        provider = _FakeProvider('{"verdict":"pass","score":1.0,"rationale":"good"}')
        judge = LLMJudge(provider, model="m", version="llm-judge-v0")
        sample = EvalSample(task_id="t1", task="做加法", candidate="42", task_type="coding")
        v = await judge.evaluate(sample)
        assert v.verdict == "pass"
        assert v.judge_version == "llm-judge-v0"
        assert v.task_id == "t1" and v.task_type == "coding"
        # judge 用 temperature=0 判定
        assert provider.calls[0]["temperature"] == 0.0

    async def test_provider_exception_yields_error_verdict(self):
        provider = _FakeProvider(None, raise_exc=RuntimeError("boom"))
        judge = LLMJudge(provider, model="m")
        v = await judge.evaluate(EvalSample(task_id="t2", task="x", candidate="y"))
        assert v.verdict == "error"
        assert "boom" in v.rationale

    async def test_evaluate_all_batches(self):
        provider = _FakeProvider('{"verdict":"pass"}')
        judge = LLMJudge(provider, model="m")
        samples = [
            EvalSample(task_id=f"t{i}", task="q", candidate="a") for i in range(3)
        ]
        verdicts = await evaluate_all(judge, samples)
        assert [v.task_id for v in verdicts] == ["t0", "t1", "t2"]
        assert all(v.verdict == "pass" for v in verdicts)
