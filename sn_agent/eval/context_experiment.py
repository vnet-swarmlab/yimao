"""Small, deterministic harness for eligibility/compiler ceiling experiments."""

from __future__ import annotations

from dataclasses import asdict

from sn_agent.eval.context_metrics import (
    completeness,
    set_metrics,
    trigger_accuracy,
)
from sn_agent.eval.context_oracle import ContextOracleStep
from sn_agent.eval.context_records import ContextEvaluationRecord

EXPERIMENT_ARMS = {
    "A": ("legacy", "legacy-equivalent"),
    "B": ("oracle", "legacy-equivalent"),
    "C": ("oracle", "ideal-uncompressed"),
}


def evaluate_context_step(
    oracle: ContextOracleStep,
    *,
    arm: str,
    predicted_rule_ids: set[str],
    admitted_item_ids: set[str],
    predicted_triggers: dict[str, bool] | None = None,
    eligibility_provider: str | None = None,
    compiler_id: str | None = None,
) -> ContextEvaluationRecord:
    if arm not in EXPERIMENT_ARMS:
        raise ValueError(f"unknown context experiment arm: {arm}")
    default_eligibility, default_compiler = EXPERIMENT_ARMS[arm]
    eligibility = set_metrics(predicted_rule_ids, set(oracle.eligible_rule_ids))
    metrics = {
        "eligibility": asdict(eligibility),
        "required_item_completeness": completeness(
            admitted_item_ids,
            set(oracle.required_item_ids),
        ),
        "ideal_item_recall": completeness(
            admitted_item_ids,
            set(oracle.ideal_item_ids),
        ),
        "trigger_accuracy": trigger_accuracy(
            predicted_triggers or {},
            oracle.trigger_gold,
        ),
    }
    return ContextEvaluationRecord.build(
        task_id=oracle.task_id,
        step_id=oracle.step_id,
        arm=arm,
        eligibility_provider=eligibility_provider or default_eligibility,
        compiler_id=compiler_id or default_compiler,
        metrics=metrics,
        oracle_record_id=oracle.record_id,
    )
