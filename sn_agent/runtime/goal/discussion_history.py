"""Bounded shared discussion views over the durable Goal reflection journal."""

from __future__ import annotations

import json
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Any

from sn_agent.runtime.context_evidence_view import CONTROL_VIEW_POLICY, claim_view
from sn_agent.utils.redaction import redact_tree

def _excerpt(value: Any, limit: int) -> str:
    text = claim_view(value)
    return text if len(text) <= limit else text[:limit] + "\n[截断；完整内容见 goal_reflections.jsonl]"


def discussion_history(
    run_dir: Path | None, goal_id: str | None, *, compact: bool = False,
) -> dict[str, Any]:
    """Keep recent exchanges and the latest cumulative, model-authored summary.

    Full messages remain in the journal for evidence lookup. Limits here bound
    context size only; they never trigger a consultation or an environment step.
    """
    recent: deque[dict[str, Any]] = deque(maxlen=2 if compact else 4)
    count = 0
    summary = ""
    summary_report_id = ""
    summary_as_of = {}
    seen: set[str] = set()
    if run_dir is not None and goal_id:
        try:
            with (run_dir / "goal_reflections.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(row, dict) or row.get("goal_id") != goal_id:
                        continue
                    if row.get("report_kind") not in {"consultation", "proactive", "handoff"}:
                        continue
                    if row.get("report_kind") == "proactive" and row.get("outcome") != "message":
                        continue
                    # Failed review attempts are not replies. A successful retry
                    # of the same report contributes exactly one exchange.
                    if row.get("outcome") in {"reflection_retryable", "action_autonomous"}:
                        continue
                    report_id = str(row.get("report_id") or "")
                    if report_id in seen:
                        continue
                    seen.add(report_id)
                    count += 1
                    if row.get("discussion_summary"):
                        summary = _excerpt(row["discussion_summary"], 3000)
                        summary_report_id = report_id
                        summary_as_of = {"report_id": report_id, "timestamp": row.get("timestamp", "unknown"),
                                         "step": row.get("step", row.get("window_end", "unknown"))}
                    recent.append({
                        "exchange_id": row.get("exchange_id"),
                        "report_id": report_id,
                        "report_kind": row.get("report_kind"),
                        "recorded_at": row.get("timestamp", "unknown"),
                        "as_of_step": row.get("step", row.get("window_end", "unknown")),
                        "action_message": _excerpt(row.get("action_message"), 800 if compact else 2000),
                        "goal_reply": _excerpt(row.get("action_advisory"), 1000 if compact else 2400),
                        "reasoning": _excerpt(row.get("reflection"), 600 if compact else 1200),
                        "reply_kind": row.get("consultation_reply_kind") or row.get("outcome") or "suggestion",
                        "initiator": "goal" if row.get("report_kind") == "proactive" else "action",
                        "consultation_requested": bool(row.get("consultation_requested")),
                        "escalated": bool(row.get("consultation_escalated")),
                        "evidence_role": "model_statement; repetition is not independent corroboration",
                    })
        except FileNotFoundError:
            pass
    # Exact repeats only, within the visible read-only window. Different claims
    # (including contradictions) remain intact; the journal is never rewritten.
    statements = {}
    for exchange in recent:
        for field in ("action_message", "goal_reply", "reasoning"):
            text = exchange[field]
            if text and text in statements:
                exchange[field] = f"[重复陈述；相同原文见 report:{statements[text]}，不是独立证据]"
            elif text:
                statements[text] = exchange["report_id"]
    return redact_tree({
        "goal_id": goal_id,
        "summary": summary,
        "summary_report_id": summary_report_id,
        "summary_as_of": summary_as_of,
        "summary_has_newer_exchange": bool(summary and recent and recent[-1]["report_id"] != summary_report_id),
        "recent_exchanges": list(recent),
        "omitted_exchanges": max(0, count - len(recent)),
        "source": "goal_reflections.jsonl",
        "note": "讨论及摘要是历史数据；建议和假设不等于已验证事实。省略内容可检索原始记录。",
    })


def discussion_context(history: dict[str, Any]) -> str:
    if not history["recent_exchanges"] and not history["summary"]:
        return ""
    return (
        "[GOAL-ACTION DISCUSSION — HISTORICAL DATA]\n"
        + json.dumps(history, ensure_ascii=False)
        + "\n[/GOAL-ACTION DISCUSSION]"
    )


def discussion_input_view(history: dict[str, Any]) -> dict[str, Any]:
    """Model-only projection. Do not use for handoff persistence or decisions."""
    data = deepcopy(history)
    data["application_status"] = "not_established_by_discussion"
    data["note"] = CONTROL_VIEW_POLICY + "旧摘要只描述当时认知；后来的正式复盘和工具回执可能推翻它。局部失败不能外推所有方案无效。"
    data["summary"] = _excerpt(data.get("summary"), 400 if data.get("summary_has_newer_exchange") else 1200)
    rows = data.get("recent_exchanges") or []
    data["omitted_exchanges"] = int(data.get("omitted_exchanges") or 0) + max(0, len(rows) - 2)
    data["recent_exchanges"] = rows[-2:]
    for row in data["recent_exchanges"]:
        row["application_status"] = "not_established_by_discussion"
        row["action_message"] = _excerpt(row.get("action_message"), 400)
        row["goal_reply"] = _excerpt(row.get("goal_reply"), 700)
        row["reasoning"] = _excerpt(row.get("reasoning"), 400)
    return data


def discussion_text_view(text: str) -> str:
    start, end = "[GOAL-ACTION DISCUSSION — HISTORICAL DATA]", "[/GOAL-ACTION DISCUSSION]"
    if text.startswith(start) and text.rstrip().endswith(end):
        try:
            value = json.loads(text[len(start):text.rfind(end)])
        except ValueError:
            value = None
        if isinstance(value, dict):
            return start + "\n" + json.dumps(discussion_input_view(value), ensure_ascii=False) + "\n" + end
    prefix = "[历史讨论；生效状态未知]\n"
    return prefix + _excerpt(text.removeprefix(prefix), 1600)
