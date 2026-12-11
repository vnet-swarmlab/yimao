"""Deterministic metrics M-1…M-6 for comparing context governance v2 and v3 runs.

Usage::

    python -m sn_agent.eval.context_v3_metrics data/runs/<id> [data/runs/<id> ...] --out report

Writes ``report.csv`` and ``report.md``. Old (v2) and new (v3) run directories
are both accepted; v3-only columns are empty for v2 runs. See
``docs/context-governance-v3/prd.md`` §9.2.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from sn_agent.runtime.ledger.updater import failure_signature, step_failed
from sn_agent.runtime.trace import AgentStep

COLUMNS = [
    "run", "format", "task_outcome", "final_progress", "steps", "completed_goals", "steps_per_completed_goal",
    "repeated_failures", "total_tokens", "curator_tokens", "median_step_input_tokens",
    "curation_runs", "curation_failures", "rejected_ops", "uncurated_evictions",
]


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def run_metrics(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    steps = [AgentStep.from_json(json.dumps(row)) for row in _rows(root / "history.jsonl")]
    session = _json(root / "session.json")
    goals = _json(root / "goal_state.json")
    nodes = ((goals.get("tree") or {}).get("nodes") or []) if isinstance(goals.get("tree"), dict) else []
    completed = sum(1 for node in nodes if node.get("status") == "completed")

    signatures = Counter(failure_signature(step) for step in steps if step_failed(step))  # M-2
    usage = _rows(root / "llm_usage.jsonl")

    def tokens(rows):
        return sum(int((row.get("usage") or {}).get("total_tokens") or 0) for row in rows)

    step_inputs = [int((step.usage or {}).get("prompt_tokens") or 0) for step in steps if step.usage]
    v3 = (root / "ledger.json").exists()
    rejections = _rows(root / "ledger_rejections.jsonl")
    ledger_log = _rows(root / "ledger.jsonl")
    manifests = _rows(root / "context_manifests.jsonl")
    progress = next((step.objective_progress for step in reversed(steps) if step.objective_progress is not None), None)
    return {
        "run": root.name,
        "format": "v3" if v3 else "v2",
        "task_outcome": session.get("task_outcome"),
        "final_progress": progress,
        "steps": len(steps),
        "completed_goals": completed,
        "steps_per_completed_goal": round(len(steps) / completed, 2) if completed else None,
        "repeated_failures": sum(count - 1 for count in signatures.values() if count > 1),
        "total_tokens": tokens(usage),
        "curator_tokens": tokens(row for row in usage if row.get("category") == "curator") if v3 else None,
        "median_step_input_tokens": statistics.median(step_inputs) if step_inputs else None,
        "curation_runs": len({row["step"] for row in ledger_log if row.get("writer") == "curator"}) if v3 else None,
        "curation_failures": sum(1 for row in rejections if row.get("type") == "curation_failed") if v3 else None,
        "rejected_ops": sum(1 for row in rejections if row.get("rule")) if v3 else None,
        "uncurated_evictions": sum(1 for row in manifests if row.get("uncurated_eviction")) if v3 else None,
    }


def write_report(rows: list[dict[str, Any]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join("" if row[c] is None else str(row[c]) for c in COLUMNS) + " |" for row in rows]
    out.with_suffix(".md").write_text("# 上下文治理对比指标\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("context_v3_metrics"))
    args = parser.parse_args(argv)
    write_report([run_metrics(run) for run in args.runs], args.out)
    print(f"wrote {args.out.with_suffix('.csv')} and {args.out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
