"""S0.4 judge 人类校准 / 一致率测试。"""

from sn_agent.eval.calibration import (
    agreement_by_task_type,
    meets_threshold,
    normalize_label,
    run_calibration,
)
from sn_agent.eval.judge import EvalSample, Judge, JudgeVerdict


def _v(task_id, task_type, verdict):
    return JudgeVerdict(task_id, task_type, verdict, None, "", "llm-judge-v0")


class TestNormalizeLabel:
    def test_pass_fail_aliases(self):
        assert normalize_label("PASS") == "pass"
        assert normalize_label("no") == "fail"
        assert normalize_label("???") == "error"


class TestAgreement:
    def test_agreement_grouped_by_task_type(self):
        verdicts = [
            _v("a", "coding", "pass"),
            _v("b", "coding", "fail"),
            _v("c", "qa", "pass"),
        ]
        labels = {"a": "pass", "b": "pass", "c": "pass"}  # b 不一致
        report = agreement_by_task_type(verdicts, labels)
        assert report.by_task_type["coding"].n == 2
        assert report.by_task_type["coding"].agree == 1
        assert report.by_task_type["coding"].rate == 0.5
        assert report.by_task_type["qa"].rate == 1.0
        assert report.overall.n == 3 and report.overall.agree == 2

    def test_ignores_unlabeled_task_ids(self):
        verdicts = [_v("a", "qa", "pass"), _v("no_label", "qa", "pass")]
        report = agreement_by_task_type(verdicts, {"a": "pass"})
        assert report.by_task_type["qa"].n == 1

    def test_error_verdict_counts_as_disagreement(self):
        report = agreement_by_task_type([_v("a", "qa", "error")], {"a": "pass"})
        assert report.by_task_type["qa"].n == 1
        assert report.by_task_type["qa"].agree == 0


class TestMeetsThreshold:
    def _report(self, verdicts, labels):
        return agreement_by_task_type(verdicts, labels)

    def test_all_core_types_pass(self):
        verdicts = [_v(f"c{i}", "coding", "pass") for i in range(9)]
        labels = {f"c{i}": "pass" for i in range(9)}
        labels["c0"] = "fail"  # 8/9 ≈ 0.889 ≥ 0.85
        report = self._report(verdicts, labels)
        assert meets_threshold(report, threshold=0.85) is True

    def test_below_threshold_fails(self):
        verdicts = [_v(f"c{i}", "coding", "pass") for i in range(4)]
        labels = {f"c{i}": "pass" for i in range(4)}
        labels["c0"] = "fail"  # 3/4 = 0.75 < 0.85
        assert meets_threshold(self._report(verdicts, labels), threshold=0.85) is False

    def test_empty_report_not_met(self):
        from sn_agent.eval.calibration import AgreementReport

        assert meets_threshold(AgreementReport()) is False

    def test_min_samples_filters_thin_types(self):
        # coding 样本足够且达标，qa 只有 1 条不足 min_samples 被跳过
        verdicts = [_v(f"c{i}", "coding", "pass") for i in range(3)] + [_v("q", "qa", "fail")]
        labels = {f"c{i}": "pass" for i in range(3)} | {"q": "pass"}
        report = self._report(verdicts, labels)
        assert meets_threshold(report, core_task_types=["coding"], min_samples=3) is True


class _CannedJudge(Judge):
    """按 task_id → verdict 预置返回的假 judge。"""

    def __init__(self, mapping):
        self._mapping = mapping

    @property
    def version(self):
        return "canned-v0"

    async def evaluate(self, sample):
        return JudgeVerdict(
            sample.task_id, sample.task_type,
            self._mapping[sample.task_id], None, "", self.version,
        )


class TestRunCalibration:
    async def test_run_calibration_end_to_end(self):
        samples = [
            EvalSample("a", "任务A", "答案A", task_type="qa"),
            EvalSample("b", "任务B", "答案B", task_type="qa"),
        ]
        judge = _CannedJudge({"a": "pass", "b": "fail"})
        human = {"a": "pass", "b": "fail"}  # 全一致
        verdicts, report = await run_calibration(judge, samples, human)
        assert [v.verdict for v in verdicts] == ["pass", "fail"]
        assert report.by_task_type["qa"].rate == 1.0
        assert meets_threshold(report) is True
