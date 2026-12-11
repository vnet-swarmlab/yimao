"""Pure evaluation helpers for Task Structure shadow predictions."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sn_agent.eval.task_structure_metrics import (
    churn_by_epoch,
    classification_metrics,
    coord_accuracy,
    set_metrics,
)
from sn_agent.eval.task_structure_oracle import (
    TaskStructureOracleDataset,
    TaskStructureOracleStep,
)


@dataclass(frozen=True, slots=True)
class TaskStructureEvaluation:
    transition_accuracy: float
    transition_macro_f1: float
    epoch_accuracy: float
    coord_accuracy: float
    eligibility_precision: float
    eligibility_recall: float
    eligibility_f1: float
    required_rule_recall: float
    stale_rule_leakage: float
    eligibility_churn: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_shadow_predictions(path: str | Path) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        predictions.append(
            {
                "case_id": record.get("case_id"),
                "run_id": record.get("session_id"),
                "turn_id": record.get("turn_id"),
                "decision_step_id": record.get("decision_step_id"),
                "transition": record.get("transition"),
                "task_epoch": record.get("task_epoch"),
                "task_frame": record.get("task_frame", {}),
                "coord": record.get("coord", {}),
                "eligible_rule_ids": record.get("candidate_rule_ids", ()),
            }
        )
    return predictions


def evaluate_shadow_against_oracle(
    trace_path: str | Path,
    oracle: TaskStructureOracleDataset,
    *,
    require_complete: bool = True,
) -> TaskStructureEvaluation:
    by_key = {
        (
            str(item.get("case_id")),
            str(item.get("run_id")),
            int(item.get("turn_id", 0)),
            int(item.get("decision_step_id", 0)),
        ): item
        for item in load_shadow_predictions(trace_path)
    }
    missing = [record.key for record in oracle.records if record.key not in by_key]
    if missing and require_complete:
        raise ValueError(f"shadow trace is missing {len(missing)} oracle records")
    matched_gold = [record for record in oracle.records if record.key in by_key]
    predictions = [by_key[record.key] for record in matched_gold]
    return evaluate_task_structure(predictions, matched_gold)


def evaluate_task_structure(
    predictions: list[dict[str, Any]],
    gold: list[TaskStructureOracleStep],
) -> TaskStructureEvaluation:
    if len(predictions) != len(gold):
        raise ValueError("predictions and gold must have equal length")
    transitions = classification_metrics(
        [str(item.get("transition", "")) for item in predictions],
        [item.transition for item in gold],
    )
    epoch_accuracy = (
        sum(
            int(prediction.get("task_epoch", -1)) == record.task_epoch
            for prediction, record in zip(predictions, gold)
        )
        / len(gold)
        if gold
        else 1.0
    )
    coords = coord_accuracy(
        [dict(item.get("coord", {})) for item in predictions],
        [item.coord for item in gold],
    )
    predicted_sets = [
        {str(rule_id) for rule_id in item.get("eligible_rule_ids", ())} for item in predictions
    ]
    gold_sets = [set(item.eligible_rule_ids) for item in gold]
    per_step = [
        set_metrics(predicted, expected) for predicted, expected in zip(predicted_sets, gold_sets)
    ]
    tp = sum(item.true_positive for item in per_step)
    fp = sum(item.false_positive for item in per_step)
    fn = sum(item.false_negative for item in per_step)
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    required_total = sum(len(item.required_rule_ids) for item in gold)
    required_hits = sum(
        len(predicted & set(record.required_rule_ids))
        for predicted, record in zip(predicted_sets, gold)
    )
    predicted_total = sum(len(item) for item in predicted_sets)
    stale_hits = sum(
        len(predicted & set(record.stale_rule_ids))
        for predicted, record in zip(predicted_sets, gold)
    )
    churn = churn_by_epoch(
        [
            (int(prediction.get("task_epoch", 0)), rule_ids)
            for prediction, rule_ids in zip(predictions, predicted_sets)
        ]
    )
    return TaskStructureEvaluation(
        transition_accuracy=transitions.accuracy,
        transition_macro_f1=transitions.macro_f1,
        epoch_accuracy=epoch_accuracy,
        coord_accuracy=coords,
        eligibility_precision=precision,
        eligibility_recall=recall,
        eligibility_f1=f1,
        required_rule_recall=(required_hits / required_total if required_total else 1.0),
        stale_rule_leakage=stale_hits / predicted_total if predicted_total else 0.0,
        eligibility_churn=(sum(churn.values()) / len(churn) if churn else 0.0),
        sample_count=len(gold),
    )
