"""Direction 2 · C3：judge 校准数据集读写 + 端到端校准。"""

from sn_agent.eval.calibration import meets_threshold, run_calibration
from sn_agent.eval.dataset import load_labeled_samples, save_labeled_samples
from sn_agent.eval.judge import EvalSample, Judge, JudgeVerdict


def test_save_load_roundtrip(tmp_path):
    samples = [
        EvalSample("t1", "任务1", "答案1", task_type="qa", reference="参考"),
        EvalSample("t2", "任务2", "答案2", task_type="coding"),
    ]
    labels = {"t1": "pass", "t2": "fail"}
    path = tmp_path / "cal.jsonl"
    save_labeled_samples(path, samples, labels)

    loaded, loaded_labels = load_labeled_samples(path)
    assert [s.task_id for s in loaded] == ["t1", "t2"]
    assert loaded[0].reference == "参考" and loaded[1].task_type == "coding"
    assert loaded_labels == {"t1": "pass", "t2": "fail"}


def test_unlabeled_rows_excluded_from_labels(tmp_path):
    path = tmp_path / "cal.jsonl"
    save_labeled_samples(path, [EvalSample("t1", "q", "a")], labels={})
    _, labels = load_labeled_samples(path)
    assert labels == {}


class _PerfectJudge(Judge):
    """回声人工标注的完美 judge（用于验证校准流程贯通）。"""

    def __init__(self, gold):
        self._gold = gold

    @property
    def version(self):
        return "perfect-v0"

    async def evaluate(self, sample):
        return JudgeVerdict(
            sample.task_id, sample.task_type, self._gold[sample.task_id], None, "", self.version,
        )


async def test_calibration_on_loaded_dataset(tmp_path):
    samples = [EvalSample(f"t{i}", "q", "a", task_type="qa") for i in range(4)]
    labels = {"t0": "pass", "t1": "pass", "t2": "fail", "t3": "pass"}
    path = tmp_path / "cal.jsonl"
    save_labeled_samples(path, samples, labels)

    loaded, loaded_labels = load_labeled_samples(path)
    judge = _PerfectJudge(loaded_labels)
    _, report = await run_calibration(judge, loaded, loaded_labels)
    assert report.by_task_type["qa"].rate == 1.0
    assert meets_threshold(report) is True
