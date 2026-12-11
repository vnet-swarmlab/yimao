"""Metrics that keep eligibility quality separate from compiler quality."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SetMetrics:
    precision: float
    recall: float
    f1: float
    true_positive: int
    false_positive: int
    false_negative: int


def set_metrics(predicted: set[str], gold: set[str]) -> SetMetrics:
    true_positive = len(predicted & gold)
    false_positive = len(predicted - gold)
    false_negative = len(gold - predicted)
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else (1.0 if not gold else 0.0)
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 1.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return SetMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
    )


def completeness(admitted_item_ids: set[str], required_item_ids: set[str]) -> float:
    if not required_item_ids:
        return 1.0
    return len(admitted_item_ids & required_item_ids) / len(required_item_ids)


def trigger_accuracy(predicted: dict[str, bool], gold: dict[str, bool]) -> float:
    comparable = [key for key in gold if key in predicted]
    if not comparable:
        return 0.0 if gold else 1.0
    return sum(predicted[key] == gold[key] for key in comparable) / len(gold)
