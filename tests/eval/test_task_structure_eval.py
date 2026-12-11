from sn_agent.eval.task_structure_experiment import evaluate_task_structure
from sn_agent.eval.task_structure_metrics import (
    classification_metrics,
    eligibility_churn,
)
from sn_agent.eval.task_structure_oracle import (
    TaskStructureOracleDataset,
    TaskStructureOracleStep,
)
from sn_agent.eval.task_structure_report import render_markdown_report


def _record(step: int, *, eligible: tuple[str, ...]) -> TaskStructureOracleStep:
    return TaskStructureOracleStep(
        case_id="case",
        run_id="run",
        turn_id=1,
        decision_step_id=step,
        transition="clarify",
        task_epoch=1,
        task_frame={"objective": "task"},
        coord={"task_type": "coding"},
        eligible_rule_ids=eligible,
        required_rule_ids=("required",),
        stale_rule_ids=("stale",),
        annotators=("a", "b"),
        adjudicator="c",
    )


def test_task_structure_oracle_round_trip(tmp_path):
    dataset = TaskStructureOracleDataset([_record(1, eligible=("required",))])
    path = dataset.save(tmp_path / "oracle.jsonl")

    loaded = TaskStructureOracleDataset.load(path)

    assert loaded.records[0].record_id == dataset.records[0].record_id
    assert loaded.get("case", "run", 1, 1) is not None


def test_metrics_and_report_cover_task_structure_dimensions():
    gold = [_record(1, eligible=("required",)), _record(2, eligible=("required", "x"))]
    predictions = [
        {
            "transition": "clarify",
            "task_epoch": 1,
            "coord": {"task_type": "coding"},
            "eligible_rule_ids": ["required"],
        },
        {
            "transition": "replace",
            "task_epoch": 1,
            "coord": {"task_type": "coding"},
            "eligible_rule_ids": ["required", "stale"],
        },
    ]

    result = evaluate_task_structure(predictions, gold)
    report = render_markdown_report({"fullV2": result})

    assert result.transition_accuracy == 0.5
    assert result.required_rule_recall == 1.0
    assert result.stale_rule_leakage == 1 / 3
    assert "Required Recall" in report


def test_classification_and_churn_empty_boundaries():
    assert classification_metrics([], []).accuracy == 1.0
    assert eligibility_churn([]) == 0.0
