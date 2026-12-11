from dataclasses import asdict

from sn_agent.eval.context_experiment import evaluate_context_step
from sn_agent.eval.context_metrics import completeness, set_metrics
from sn_agent.eval.context_oracle import ContextOracleDataset, ContextOracleStep


def _oracle():
    return ContextOracleStep(
        task_id="task-1",
        step_id="step-2",
        task_snapshot={"epoch": 1},
        eligible_rule_ids=("r1", "r2"),
        trigger_gold={"r1": True},
        required_item_ids=("system", "r1"),
        ideal_item_ids=("system", "r1", "fact"),
        annotators=("a", "b"),
        adjudicator="c",
    )


def test_oracle_round_trip(tmp_path):
    dataset = ContextOracleDataset([_oracle()])
    path = dataset.save(tmp_path / "steps.jsonl")

    loaded = ContextOracleDataset.load(path)

    assert loaded.get("task-1", "step-2") == _oracle()


def test_eligibility_and_compiler_metrics_are_separate():
    record = evaluate_context_step(
        _oracle(),
        arm="A",
        predicted_rule_ids={"r1", "extra"},
        admitted_item_ids={"system", "r1"},
        predicted_triggers={"r1": True},
    )

    assert record.metrics["eligibility"]["precision"] == 0.5
    assert record.metrics["eligibility"]["recall"] == 0.5
    assert record.metrics["required_item_completeness"] == 1.0
    assert record.metrics["ideal_item_recall"] == 2 / 3
    assert record.metrics["trigger_accuracy"] == 1.0


def test_empty_set_metrics_are_well_defined():
    assert asdict(set_metrics(set(), set()))["f1"] == 1.0
    assert completeness(set(), set()) == 1.0
