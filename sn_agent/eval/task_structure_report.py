"""Small, deterministic report renderer for Task Structure experiments."""

from __future__ import annotations

from sn_agent.eval.task_structure_experiment import TaskStructureEvaluation


def render_markdown_report(
    arms: dict[str, TaskStructureEvaluation],
) -> str:
    headers = (
        "Arm",
        "Transition F1",
        "Epoch Acc.",
        "Coord Acc.",
        "Eligibility F1",
        "Required Recall",
        "Stale Leakage",
        "Churn",
        "N",
    )
    lines = [
        "# Task Structure 实验报告",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for name, result in arms.items():
        lines.append(
            "| "
            + " | ".join(
                (
                    name,
                    f"{result.transition_macro_f1:.3f}",
                    f"{result.epoch_accuracy:.3f}",
                    f"{result.coord_accuracy:.3f}",
                    f"{result.eligibility_f1:.3f}",
                    f"{result.required_rule_recall:.3f}",
                    f"{result.stale_rule_leakage:.3f}",
                    f"{result.eligibility_churn:.3f}",
                    str(result.sample_count),
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
