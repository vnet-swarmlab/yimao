"""Metrics for task transitions, Coord, Eligibility, freshness, and stability."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from sn_agent.eval.context_metrics import SetMetrics, set_metrics


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    accuracy: float
    macro_f1: float
    support: int


def classification_metrics(
    predicted: list[str],
    gold: list[str],
) -> ClassificationMetrics:
    if len(predicted) != len(gold):
        raise ValueError("predicted and gold must have equal length")
    if not gold:
        return ClassificationMetrics(1.0, 1.0, 0)
    labels = sorted(set(predicted) | set(gold))
    f1_values: list[float] = []
    for label in labels:
        tp = sum(p == label and g == label for p, g in zip(predicted, gold))
        fp = sum(p == label and g != label for p, g in zip(predicted, gold))
        fn = sum(p != label and g == label for p, g in zip(predicted, gold))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_values.append(
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    return ClassificationMetrics(
        accuracy=sum(p == g for p, g in zip(predicted, gold)) / len(gold),
        macro_f1=sum(f1_values) / len(f1_values),
        support=len(gold),
    )


def coord_accuracy(
    predicted: list[dict[str, object]],
    gold: list[dict[str, object]],
) -> float:
    if len(predicted) != len(gold):
        raise ValueError("predicted and gold must have equal length")
    if not gold:
        return 1.0
    return sum(p == g for p, g in zip(predicted, gold)) / len(gold)


def required_rule_recall(
    predicted_rule_ids: set[str],
    required_rule_ids: set[str],
) -> float:
    if not required_rule_ids:
        return 1.0
    return len(predicted_rule_ids & required_rule_ids) / len(required_rule_ids)


def stale_rule_leakage(
    predicted_rule_ids: set[str],
    stale_rule_ids: set[str],
) -> float:
    if not predicted_rule_ids:
        return 0.0
    return len(predicted_rule_ids & stale_rule_ids) / len(predicted_rule_ids)


def eligibility_metrics(
    predicted_rule_ids: set[str],
    eligible_rule_ids: set[str],
) -> SetMetrics:
    return set_metrics(predicted_rule_ids, eligible_rule_ids)


def eligibility_churn(rule_sets: list[set[str]]) -> float:
    """Average Jaccard distance between adjacent decision steps."""
    if len(rule_sets) < 2:
        return 0.0
    distances: list[float] = []
    for previous, current in zip(rule_sets, rule_sets[1:]):
        union = previous | current
        similarity = len(previous & current) / len(union) if union else 1.0
        distances.append(1.0 - similarity)
    return sum(distances) / len(distances)


def churn_by_epoch(
    records: list[tuple[int, set[str]]],
) -> dict[int, float]:
    grouped: dict[int, list[set[str]]] = defaultdict(list)
    for epoch, rule_ids in records:
        grouped[epoch].append(rule_ids)
    return {epoch: eligibility_churn(rule_sets) for epoch, rule_sets in sorted(grouped.items())}
