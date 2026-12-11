"""Persist actionable, task-scoped evolution decisions without stopping collection."""
from __future__ import annotations

from sn_agent.eval.outcomes import completion_verdict
from sn_agent.evolver.control_store import write_document
from sn_agent.evolver.sentinel import _read_ledger


def refresh_policy(data_dir) -> dict:
    groups: dict[str, list] = {}
    for row in _read_ledger(data_dir):
        groups.setdefault(row.get("task_type") or "general", []).append(row)
    decisions = {}
    for family, rows in groups.items():
        # Compare only a fixed evaluator population; old incompatible measurements
        # cannot manufacture discrimination after a metric migration.
        version = rows[-1].get("progress_version")
        rows = [row for row in rows[-50:] if row.get("progress_version") == version]
        known = [row for row in rows if completion_verdict(row) in {"pass", "fail"}]
        quality = [completion_verdict(row) for row in known]
        efficiency = [row.get("turn_steps") for row in known if completion_verdict(row) == "pass"]
        if len(known) < 5:
            state, reason, resume = "hold", "insufficient_outcomes", "至少 5 个同口径任务结果"
        elif len(set(quality)) == 1 and len(set(v for v in efficiency if v is not None)) <= 1:
            state, reason, resume = "hold", "metrics_saturated", "新增有区分度的任务或预注册指标"
        else:
            state, reason, resume = "evaluate", "evidence_available", "完成发布包配对评测"
        decisions[family] = {"state": state, "reason_code": reason, "resume_condition": resume,
                             "samples": len(rows), "known_outcomes": len(known),
                             "progress_version": version, "allow_collection": True,
                             "allow_drafts": True, "allow_promotion": False}
    if not decisions:
        decisions["general"] = {"state": "collect", "reason_code": "no_evidence",
                                "resume_condition": "收集带版本及任务结果的运行",
                                "allow_collection": True, "allow_drafts": True,
                                "allow_promotion": False}
    write_document(data_dir, "governance", decisions)
    return decisions
