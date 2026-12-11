"""Read-only, live dashboard for a durable Goal/Action run."""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from loguru import logger

from sn_agent.runtime.goal.live_thinking import live_goal_thinking
from sn_agent.runtime.goal.context_page import CONTEXT_PAGE
from sn_agent.runtime.goal.usage_page import USAGE_PAGE
from sn_agent.runtime.llm_usage_monitor import build_usage_data
from sn_agent.utils.redaction import redact_tree


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}


def _recent_goal_events(path: Path, *, limit: int = 80) -> list[dict[str, Any]]:
    """Read a bounded event tail and expose only goal-control lifecycle events."""

    if not path.is_file():
        return []
    selected: deque[dict[str, Any]] = deque(maxlen=max(1, limit))
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
                if not isinstance(event, dict):
                    continue
                event_type = str(event.get("event_type") or "")
                if not (
                    event_type.startswith("goal_")
                    or event_type.startswith("task_")
                    or event_type in {"planning_failed", "plan_projected"}
                ):
                    continue
                payload = event.get("payload")
                payload = payload if isinstance(payload, dict) else {}
                selected.append({
                    "operation": event_type,
                    "reason": str(
                        payload.get("reason")
                        or payload.get("detail")
                        or payload.get("terminal_outcome")
                        or ""
                    ),
                    "before": str(payload.get("from") or ""),
                    "after": str(payload.get("to") or payload.get("status") or ""),
                    "steps": [event.get("step")],
                })
    except OSError:
        return []
    return list(selected)


def _latest_observation(path: Path) -> dict[str, Any] | None:
    """Return the latest free-form Action Agent report without inventing domain facts."""

    if not path.is_file():
        return None
    latest: dict[str, Any] | None = None
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    value = json.loads(line)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
                if isinstance(value, dict):
                    latest = value
    except OSError:
        return None
    return latest


def _goal_reflections(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Read Goal Agent decisions grouped by the goal they reviewed, newest first."""

    grouped: dict[str, list[dict[str, Any]]] = {}
    if not path.is_file():
        return grouped
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    value = json.loads(line)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
                if not isinstance(value, dict):
                    continue
                goal_id = str(value.get("goal_id") or "").strip()
                reflection = str(value.get("reflection") or "").strip()
                if not goal_id or not reflection:
                    continue
                grouped.setdefault(goal_id, []).append(value)
                for parent in value.get("parent_completions") or []:
                    if not isinstance(parent, dict) or not parent.get("goal_id") or not parent.get("reflection"):
                        continue
                    grouped.setdefault(str(parent["goal_id"]), []).append({
                        "goal_id": parent["goal_id"], "outcome": "completed",
                        "reflection": parent["reflection"], "evidence_refs": parent.get("evidence_refs", []),
                        "timestamp": value.get("timestamp"), "report_id": value.get("report_id"),
                    })
    except OSError:
        return {}
    for items in grouped.values():
        items.reverse()
    return grouped


def _json_lines(path: Path):
    """Tolerate missing files and partially appended live records."""
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(row, dict):
                    yield row
    except OSError:
        return


def _communications(root: Path, *, limit: int = 80) -> dict[str, Any]:
    """Join actual reports and replies; never present an observer snapshot as Action speech."""
    reports = list(deque(_json_lines(root / "observations.jsonl"), maxlen=limit))
    report_ids = {row.get("report_id") for row in reports}
    replies: dict[str, dict[str, Any]] = {}
    proactive: deque[dict[str, Any]] = deque(maxlen=limit)
    checks: dict[str, int] = {}
    latest_check: dict[str, Any] | None = None
    seen_messages: set[str] = set()
    # Legacy consultations may have only a reflection record, without an observation file.
    orphan_replies: deque[dict[str, Any]] = deque(maxlen=limit)
    for row in _json_lines(root / "goal_reflections.jsonl"):
        report_id = str(row.get("report_id") or "")
        if row.get("report_kind") == "proactive":
            outcome = str(row.get("outcome") or "unknown")
            checks[outcome] = checks.get(outcome, 0) + 1
            latest_check = {key: row.get(key) for key in (
                "outcome", "step", "window_start", "window_end", "timestamp", "error_type",
                "review_request",
            )}
            if outcome != "message" or not row.get("action_advisory") or report_id in seen_messages:
                continue
            seen_messages.add(report_id)
            proactive.append({
                "id": report_id, "goal_id": row.get("goal_id"),
                "kind": ("review_request" if row.get("review_request") else
                         "discussion_request" if row.get("consultation_requested") else "advisory"),
                "review_request": row.get("review_request"),
                "timestamp": row.get("delivered_at") or row.get("timestamp"),
                "step": row.get("delivered_step") or row.get("step"),
                "window_start": row.get("window_start"),
                "window_end": row.get("window_end") or row.get("step"),
                "action_message": "", "goal_message": row["action_advisory"],
                "reply_kind": row.get("consultation_reply_kind"), "status": "delivered",
            })
        elif report_id in report_ids:
            replies[report_id] = row
        elif row.get("report_kind") == "consultation" and row.get("action_message"):
            orphan_replies.append(row)

    # Action reports have evidence references rather than timestamps. Resolve
    # their last step against canonical history, not against the later Goal reply.
    report_steps: dict[str, int] = {}
    for report in reports:
        steps = []
        for evidence in report.get("evidence", []):
            if isinstance(evidence, dict) and (match := re.fullmatch(r"step:(\d+)", str(evidence.get("reference")))):
                steps.append(int(match.group(1)))
        if steps:
            report_steps[str(report.get("report_id"))] = max(steps)
    wanted = set(report_steps.values())
    timestamps = {
        row.get("step"): row.get("timestamp")
        for row in _json_lines(root / "history.jsonl") if row.get("step") in wanted
    } if wanted else {}
    current = _json(root / "action_handoff.json").get("current_goal_task") or {}
    exchanges = list(proactive)
    for report in reports:
        report_id = str(report.get("report_id") or "")
        reply = replies.get(report_id, {})
        extras = report.get("extras") if isinstance(report.get("extras"), dict) else {}
        kind = extras.get("report_kind") or reply.get("report_kind") or "handoff"
        step = report_steps.get(report_id)
        pending_goal = (
            current.get("goal_id") if isinstance(current, dict)
            and current.get("task_id") == report.get("authorization_id") else None
        )
        exchanges.append({
            "id": report_id, "goal_id": reply.get("goal_id") or pending_goal,
            "kind": "consultation" if kind == "consultation" else "handoff",
            "timestamp": timestamps.get(step) or reply.get("timestamp"),
            "reply_timestamp": reply.get("timestamp"), "step": step,
            "action_message": report.get("summary", ""),
            "goal_message": reply.get("action_advisory", ""),
            "reflection": reply.get("reflection", ""),
            "next_instruction": reply.get("next_instruction", ""),
            "status": reply.get("outcome") or "waiting_for_goal",
            "escalated": bool(reply.get("consultation_escalated")),
        })
    for reply in orphan_replies:
        exchanges.append({
            "id": reply.get("report_id"), "goal_id": reply.get("goal_id"),
            "kind": "consultation", "timestamp": reply.get("timestamp"),
            "action_message": reply.get("action_message", ""),
            "goal_message": reply.get("action_advisory", ""),
            "reflection": reply.get("reflection", ""), "status": reply.get("outcome"),
            "escalated": bool(reply.get("consultation_escalated")),
        })
    # Retry records replace an exchange, rather than duplicating its messages.
    unique = {str(item["id"]): item for item in exchanges}
    ordered = sorted(unique.values(), key=lambda item: (str(item.get("timestamp") or ""), str(item["id"])))
    return {"exchanges": ordered[-limit:], "limit": limit,
            "live_thinking": live_goal_thinking(root),
            "checks": checks, "latest_check": latest_check}


def _legacy_projection(state: dict[str, Any]) -> dict[str, Any]:
    tree = state.get("tree", {})
    nodes = tree.get("nodes", []) if isinstance(tree, dict) else []
    nodes = [item for item in nodes if isinstance(item, dict)]
    by_id = {str(item.get("goal_id")): item for item in nodes}
    focus_id = str(tree.get("focused_goal_id") or "")
    chain: list[str] = []
    cursor = focus_id
    while cursor and cursor in by_id and cursor not in chain:
        chain.append(cursor)
        cursor = str(by_id[cursor].get("parent_id") or "")
    chain.reverse()
    conditions = state.get("conditions", {})
    goal_system = state.get("goal_system", {})
    reducer = goal_system.get("reducer", {}) if isinstance(goal_system, dict) else {}
    metadata = reducer.get("metadata", {}) if isinstance(reducer, dict) else {}
    metadata = metadata if isinstance(metadata, dict) else {}
    goals = [{
        "id": str(item.get("goal_id", "")),
        "label": str(item.get("description", "")),
        "parent": item.get("parent_id"),
        "relation": item.get("relation"),
        "status": str(item.get("status", "open")),
        "verification_status": str(item.get("verification_status", "unverified")),
        "evidence": item.get("evidence", []),
        "completion": conditions.get(str(item.get("goal_id"))) if isinstance(conditions, dict) else None,
        "focused": str(item.get("goal_id")) == focus_id,
        "in_chain": str(item.get("goal_id")) in chain,
        "concretization_state": (
            metadata.get(str(item.get("goal_id")), {}).get("concretization_state")
            if isinstance(metadata.get(str(item.get("goal_id"))), dict) else None
        ),
        "progress": (
            metadata.get(str(item.get("goal_id")), {}).get("progress")
            if isinstance(metadata.get(str(item.get("goal_id"))), dict) else None
        ),
        "priority": (
            metadata.get(str(item.get("goal_id")), {}).get("priority")
            if isinstance(metadata.get(str(item.get("goal_id"))), dict) else None
        ),
        "knowledge_readiness": (
            metadata.get(str(item.get("goal_id")), {}).get("knowledge_readiness")
            if isinstance(metadata.get(str(item.get("goal_id"))), dict) else None
        ),
    } for item in nodes]
    root = by_id.get(str(tree.get("root_id") or ""), {})
    scheduler = goal_system.get("scheduler", {}) if isinstance(goal_system, dict) else {}
    decision = scheduler.get("last_decision") if isinstance(scheduler, dict) else None
    current_task = scheduler.get("current") if isinstance(scheduler, dict) else None
    catalog = goal_system.get("catalog", {}) if isinstance(goal_system, dict) else {}
    methods = catalog.get("methods", []) if isinstance(catalog, dict) else []
    methods_by_id = {
        str(item.get("method_id")): item for item in methods if isinstance(item, dict)
    }
    selected_method = (
        methods_by_id.get(str(decision.get("method_id") or ""))
        if isinstance(decision, dict) else None
    )
    current_action_id = (
        str(current_task.get("current_action_id") or "")
        if isinstance(current_task, dict) else ""
    )
    selected_actions = (
        selected_method.get("action_graph", [])
        if isinstance(selected_method, dict) else []
    )
    current_action = next(
        (
            action for action in selected_actions
            if isinstance(action, dict)
            and str(action.get("action_id") or "") == current_action_id
        ),
        None,
    )
    return {
        "schema": "tree-v2" if goal_system else "tree",
        "ultimate_goal": str(root.get("description", "")),
        "focus_id": focus_id,
        "goals": goals,
        "events": [],
        "goal_system_mode": (
            goal_system.get("settings", {}).get("mode")
            if isinstance(goal_system.get("settings"), dict) else None
        ),
        "current_strategy": ({
            "id": selected_method.get("method_id"),
            "description": selected_method.get("name"),
            "status": decision.get("status"),
            "reason": decision.get("reason"),
            "expected_change": (
                current_action.get("intent", "") if isinstance(current_action, dict) else ""
            ),
        } if isinstance(selected_method, dict) and isinstance(decision, dict) else None),
    }


def _stack_projection(state: dict[str, Any]) -> dict[str, Any]:
    stack = [item for item in state.get("stack", []) if isinstance(item, dict)]
    finished = [item for item in state.get("finished", []) if isinstance(item, dict)]
    goals = []
    for index, item in enumerate(stack):
        goals.append({
            "id": str(item.get("id", "")), "label": str(item.get("label", "")),
            "parent": item.get("parent"), "relation": "requires" if index else None,
            "status": str(item.get("status", "active")), "evidence": item.get("evidence", []),
            "completion": item.get("completion"),
            "reason": item.get("reason", ""), "focused": index == len(stack) - 1,
            "in_chain": True,
        })
    for item in finished:
        goals.append({
            "id": str(item.get("id", "")), "label": str(item.get("label", "")),
            "parent": item.get("parent"), "relation": "finished",
            "status": str(item.get("status", "completed")), "evidence": item.get("evidence", []),
            "completion": item.get("completion"), "focused": False, "in_chain": False,
        })
    events = []
    for item in state.get("decisions", [])[-60:]:
        if isinstance(item, dict):
            events.append({
                "operation": item.get("applied") or item.get("proposed") or "keep",
                "reason": item.get("reason", ""), "before": item.get("focus_before", ""),
                "after": item.get("focus_after", ""), "steps": item.get("evidence_steps", []),
            })
    for item in state.get("director_failures", [])[-20:]:
        if isinstance(item, dict):
            events.append({
                "operation": "director_failure",
                "reason": f"{item.get('kind', '')}: {item.get('detail', '')}",
                "before": item.get("focus", ""), "after": "目标与计划保持不变",
                "steps": [item.get("step")],
            })
    return {
        "schema": "stack", "ultimate_goal": str(state.get("ultimate_goal", "")),
        "focus_id": str(stack[-1].get("id", "")) if stack else "", "goals": goals,
        "events": events,
        "current_strategy": state.get("active_strategy") if isinstance(state.get("active_strategy"), dict) else None,
        "strategy_history": [
            item for item in state.get("strategy_history", [])[-20:]
            if isinstance(item, dict)
        ],
    }


def _ledger_panel(root: Path) -> dict[str, Any]:
    """R-49: anchor, focus card, facts and recent rejections; v2 runs have no ledger."""
    ledger = _json(root / "ledger.json")
    if not ledger:
        return {"available": False}
    rejections = [row for row in _json_lines(root / "ledger_rejections.jsonl")][-20:]
    steps = list(_json_lines(root / "history.jsonl"))
    return {
        "available": True,
        "anchor": ledger.get("anchor", []),
        "interpretations": [i for i in ledger.get("interpretations", []) if i.get("status") == "active"],
        "facts": [f for f in ledger.get("facts", []) if f.get("status") != "invalid"],
        "questions": [q for q in ledger.get("questions", []) if q.get("status") == "open"],
        "failures": ledger.get("failures", []),
        "next_intent": ledger.get("next_intent"),
        "curation": ledger.get("curation", {}),
        "rejections": rejections,
        "focus_card": str((steps[-1] if steps else {}).get("working_memory") or ""),
    }


def build_context_data(run_dir: str | Path) -> dict[str, Any]:
    """The latest request's state view and focus card, as FocusContextCompiler wrote them."""
    root = Path(run_dir)
    view = _json(root / "context_view.json")
    return redact_tree({**view, "available": bool(view), "session_id": root.name})


def build_dashboard_data(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    session = _json(root / "session.json")
    state = _json(root / "goal_state.json")
    plan = _json(root / "task_plan.json")
    external = _json(root / "external_tasks.json")
    runtime_facts = _json(root / "runtime_facts.json")
    handoff = _json(root / "action_handoff.json")
    view = _stack_projection(state) if "stack" in state else _legacy_projection(state)
    reflections = _goal_reflections(root / "goal_reflections.jsonl")
    for goal in view.get("goals", []):
        if isinstance(goal, dict):
            goal["reflections"] = reflections.get(str(goal.get("id") or ""), [])
    if view.get("schema") in {"tree", "tree-v2"}:
        view["events"] = _recent_goal_events(root / "events.jsonl")
    raw_lease = handoff.get("current_goal_task") or handoff.get("active_task_lease")
    lease = raw_lease if isinstance(raw_lease, dict) else None
    view.update({
        "run": root.name,
        "session": {key: session.get(key) for key in (
            "status", "run_status", "task_outcome", "steps", "started_at",
            "finished_at", "task", "model",
        )},
        "updated_at": (root / "goal_state.json").stat().st_mtime
        if (root / "goal_state.json").exists() else 0,
        "plan": plan,
        "external_tasks": external.get("tasks", []),
        "runtime_facts": runtime_facts.get("facts", {}),
        "action_agent": {
            "state": str(handoff.get("state") or "idle"),
            "current_goal": lease,
            "pending_ask": (
                handoff.get("pending_ask")
                if isinstance(handoff.get("pending_ask"), dict) else None
            ),
        },
        "latest_observation": _latest_observation(root / "observations.jsonl"),
        "communications": _communications(root),
        "ledger": _ledger_panel(root),
    })
    return redact_tree(view)


PAGE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>目标监控</title>
<style>
:root{color-scheme:dark;--bg:#0e1116;--panel:#161b22;--line:#2d3540;--text:#e6edf3;--muted:#8b98a5;--cyan:#56d4cd;--green:#7ee787;--amber:#e3b341;--red:#ff7b72}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
.top{position:sticky;top:0;z-index:3;background:rgba(14,17,22,.97);border-bottom:1px solid var(--line);padding:16px 24px}
.live{color:var(--cyan);font-size:12px}.title{font-size:18px;font-weight:650;margin-top:4px}.meta{color:var(--muted);margin-top:6px}
.top-link{position:absolute;right:24px;top:16px;color:var(--cyan);text-decoration:none;font-size:12px}.top-link a{color:var(--cyan);text-decoration:none}.top-link a:hover{text-decoration:underline}
.task-heading{margin-top:4px;min-width:0}.task-heading>summary{display:flex;align-items:center;gap:10px;list-style:none;cursor:pointer;border-radius:4px}.task-heading>summary::-webkit-details-marker{display:none}.task-heading>summary:focus-visible{outline:2px solid var(--cyan);outline-offset:4px}.task-heading .title{flex:1;min-width:0;margin:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.task-heading-toggle{flex:none;color:var(--cyan);font-size:12px}.task-heading-toggle::before{content:'▸ 展开'}.task-heading[open] .task-heading-toggle::before{content:'▾ 收起'}.task-heading-content{white-space:pre-wrap;overflow-wrap:anywhere;max-height:30vh;overflow:auto;scrollbar-gutter:stable;margin-top:10px;padding:10px 12px;border:1px solid var(--line);border-radius:6px;background:var(--panel)}
.layout{display:grid;grid-template-columns:minmax(420px,1fr) minmax(320px,430px);gap:18px;padding:20px 24px 60px;max-width:1380px;margin:auto}
.panel{border:1px solid var(--line);background:var(--panel);border-radius:10px;padding:16px}.panel h2{font-size:12px;color:var(--muted);letter-spacing:.08em;margin:0 0 14px}
.goal-tree{font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;padding:2px 0 8px}
.tree-node,.tree-row{min-width:0}.tree-row{display:flex;align-items:flex-start;min-height:38px;border-radius:7px;padding:2px 6px}.tree-row:hover{background:rgba(255,255,255,.025)}
.tree-node.focus>.tree-row{background:rgba(86,212,205,.11);outline:1px solid rgba(86,212,205,.5)}
.tree-prefix{flex:0 0 auto;white-space:pre;color:#596572;line-height:34px;user-select:none}
.branch-toggle,.branch-spacer{width:24px;height:32px;flex:0 0 24px;margin:0 2px 0 0}.branch-toggle{border:0;background:transparent;color:var(--cyan);cursor:pointer;border-radius:5px;padding:0;font:16px/32px ui-monospace,monospace}.branch-toggle:hover{background:rgba(86,212,205,.12)}
.status-dot{width:9px;height:9px;border-radius:50%;background:var(--muted);flex:0 0 9px;margin:12px 10px 0 1px}.focus>.tree-row .status-dot{background:var(--cyan)}.completed>.tree-row .status-dot{background:var(--green)}.blocked>.tree-row .status-dot{background:var(--red)}
.goal-details{min-width:0;flex:1}.goal-details>summary{list-style:none;cursor:pointer;line-height:32px;user-select:none;white-space:normal}.goal-details>summary::-webkit-details-marker{display:none}.goal-details>summary::after{content:'›';display:inline-block;margin-left:8px;color:var(--muted);transform:rotate(0);transition:transform .12s}.goal-details[open]>summary::after{transform:rotate(90deg)}
.tree-goal-id{color:var(--cyan);font-weight:650;margin-right:9px}.tree-title{color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-weight:600;overflow-wrap:anywhere}
.goal-inspector{font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;min-width:300px;max-width:760px;margin:1px 8px 12px 0;padding:12px 14px;border:1px solid var(--line);border-radius:8px;background:#11161d;color:var(--muted)}
.tree-children.branch-collapsed{display:none}.tags{display:flex;gap:7px;flex-wrap:wrap;color:var(--muted);font-size:12px}.tags span{padding:2px 7px;border:1px solid var(--line);border-radius:999px}
.evidence,.completion,.strategy{margin-top:9px;padding-top:9px;border-top:1px solid var(--line);color:var(--muted);white-space:pre-wrap}.goal-reflections{margin-top:11px;padding-top:7px;border-top:1px solid var(--line)}.reflection-heading{font-size:12px;color:var(--cyan);margin-bottom:4px}.goal-reflection{padding:9px 0;border-top:1px solid rgba(139,152,165,.18)}.goal-reflection:first-of-type{border-top:0}.reflection-meta{font:11px ui-monospace,monospace;color:var(--cyan);margin-bottom:4px}.reflection-text{color:var(--text);white-space:pre-wrap}.reflection-next{margin-top:6px;font-size:12px;color:var(--muted);white-space:pre-wrap}
.goal-id{color:var(--muted);font:11px ui-monospace,monospace}.goal-label{font-weight:600;margin-top:3px}.event{border-left:2px solid var(--line);padding:0 0 15px 12px;margin-left:4px}.event b{color:var(--cyan)}.event p{margin:4px 0;color:var(--muted)}.empty{color:var(--muted)}
.communications-panel{grid-column:1/-1}.communication-heading{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}.communication-heading h2{color:var(--text);font-size:16px;letter-spacing:0;margin:0}.communication-filters{display:flex;gap:12px;align-items:center;color:var(--muted);font-size:12px}.communication-filters select{background:var(--bg);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:6px}.communication-filters input{accent-color:var(--cyan)}
.communication-stats{color:var(--muted);font-size:12px;margin:9px 0 14px}.communication-feed{max-height:570px;overflow:auto;overflow-anchor:none;padding-right:6px;scrollbar-gutter:stable}.exchange{padding:14px;border:1px solid var(--line);border-radius:8px;margin-bottom:12px;background:#11161d}.exchange:last-child{margin-bottom:0}.exchange-meta{display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:12px;color:var(--muted);margin-bottom:10px}.exchange-tag{border-radius:5px;background:#203135;color:var(--cyan);padding:2px 7px}.exchange-tag.urgent{color:var(--amber);background:#382f1d}.exchange-tag.handoff{color:var(--green);background:#203323}.exchange time{margin-left:auto;font-size:11px}
.communication-message{border-left:2px solid var(--cyan);padding:4px 12px;margin:9px 0}.communication-message.from-action{border-color:#a5a0ff}.speaker{font-size:12px;font-weight:650;color:var(--cyan);margin-bottom:5px}.from-action .speaker{color:#bcb8ff}.communication-text{white-space:pre-wrap;overflow-wrap:anywhere}.communication-detail summary{cursor:pointer;color:var(--muted);overflow-wrap:anywhere}.communication-detail[open]>summary{margin-bottom:8px}.communication-detail summary small{color:var(--cyan);margin-left:8px}.communication-detail.judgment{font-size:12px;border-top:1px solid var(--line);padding-top:8px;margin-top:10px}.exchange-status{color:var(--muted);font-size:12px;margin-top:8px}.exchange-status.attention{color:var(--amber)}
@media(max-width:820px){.layout{grid-template-columns:1fr;padding:14px}.top{padding:14px}.goal-inspector{min-width:240px}.tree-prefix{font-size:12px}}
.goal-thinking{border:1px solid #414063;border-left:3px solid #a5a0ff;border-radius:6px;padding:10px 12px;margin:12px 0;background:#151822}.goal-thinking summary{color:#c4c0ff;font-size:13px}.thinking-note{color:var(--muted);font-size:11px;margin-bottom:8px}.thinking-content{white-space:pre-wrap;overflow-wrap:anywhere;max-height:240px;overflow:auto;font-size:13px;line-height:1.65;scrollbar-gutter:stable}
</style>
</head>
<body>
<header class="top"><div class="live">● LIVE · 每2秒刷新</div><span class="top-link"><a href="/usage">Token 监控 →</a> · <a href="/context">上下文监控 →</a> · <a href="/memory">长期记忆 →</a></span><details class="task-heading"><summary><span class="title" id="ultimate">读取目标中…</span><span class="task-heading-toggle" aria-hidden="true"></span></summary><div class="task-heading-content" id="ultimate-full" role="region" aria-label="完整任务原文" tabindex="0"></div></details><div class="meta" id="meta"></div></header>
<main class="layout">
  <section class="panel communications-panel" aria-label="Action 与 Goal 交流">
    <div class="communication-heading"><h2>Action ↔ Goal 交流</h2><div class="communication-filters">
      <label><input id="communication-current" type="checkbox"> 只看当前目标</label>
      <select id="communication-kind" aria-label="交流类型"><option value="all">全部交流</option><option value="consultation">Action 咨询</option><option value="advisory">Goal 留言</option><option value="discussion_request">Goal 要求讨论</option><option value="review_request">Goal 请求复盘</option><option value="handoff">正式交接</option></select>
    </div></div>
    <div class="communication-stats" id="communication-stats"></div>
    <div id="goal-live-thinking" aria-label="Goal 实时思考"></div>
    <div class="communication-feed" id="communications" role="region" aria-label="交流记录"><div class="empty">读取交流记录中…</div></div>
  </section>
  <section class="panel"><h2>目标树与当前焦点</h2><div id="goals"></div></section>
  <aside>
    <section class="panel"><h2>当前策略</h2><div id="strategy"></div></section>
    <section class="panel" style="margin-top:18px"><h2>Action Agent</h2><div id="action-agent"></div></section>
    <section class="panel" style="margin-top:18px"><h2>Observation + Evidence</h2><div id="latest-observation"></div></section>
    <section class="panel" style="margin-top:18px"><h2>任务状态账本</h2><div id="ledger"></div></section>
    <section class="panel" style="margin-top:18px"><h2>当前客观事实</h2><div id="facts"></div></section>
    <section class="panel" style="margin-top:18px"><h2>当前焦点的执行计划</h2><div id="plan"></div></section>
    <section class="panel" style="margin-top:18px"><h2>目标变化记录</h2><div id="events"></div></section>
  </aside>
</main>
<script>
const esc=value=>String(value??'').replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const panelHTML=new Map();
const expandedGoalDetails=new Set();
const collapsedGoalBranches=new Set();
let goalSignature='';
let requestInFlight=false;
let latestDashboard=null;
let communicationSignature='';
const expandedCommunicationDetails=new Set();

const localTime=value=>{if(!value)return '';const date=new Date(value);return Number.isNaN(date.getTime())?String(value):date.toLocaleString('zh-CN',{hour12:false});};
function communicationText(text,key,label=''){
  text=String(text||'');
  if(!text)return '';
  if(!label&&text.length<=260)return `<div class="communication-text">${esc(text)}</div>`;
  const preview=label||text.slice(0,180)+(text.length>180?'…':'');
  return `<details class="communication-detail${label?' judgment':''}" data-detail-id="${esc(key)}"${expandedCommunicationDetails.has(key)?' open':''}><summary>${esc(preview)}<small>展开 / 收起</small></summary><div class="communication-text">${esc(text)}</div></details>`;
}
const knownGoalThinking=new Set();
function goalThinkingHTML(item){
  const key='thinking-'+item.id;
  const phase={fast_consultation:'快速咨询',consultation:'咨询',consultation_after_evidence_lookup:'咨询',fast_reflection:'普通快速复盘',reflection:'正式复盘',reflection_after_evidence_lookup:'正式复盘',initial_planning:'处理用户输入',ask_user_reply:'处理用户回复'}[item.phase]||'Goal 分析';
  const state={waiting:'等待模型响应',thinking:'正在思考',responding:'正在生成回复',retrying:'请求重试中'}[item.status]||'处理中';
  const empty=item.status==='responding'?'模型正在生成回复，未返回可展示的思考内容。':'等待模型返回思考片段；部分模型不提供思考内容。';
  return `<details class="communication-detail goal-thinking" data-detail-id="${esc(key)}"${expandedCommunicationDetails.has(key)?' open':''}><summary>Goal 思考 · ${esc(phase)} · ${esc(state)} · ${Math.floor(item.elapsed_seconds||0)} 秒 <small>展开 / 收起</small></summary><div class="thinking-note">实时内容尚非最终结论，仅在当前请求期间展示，不保存。${item.attempt>1?' 第 '+esc(item.attempt)+' 次尝试。':''}${item.truncated?' 较长内容仅显示最近部分。':''}</div><div class="thinking-content" data-thinking-scroll="${esc(key)}">${esc(item.text||empty)}</div></details>`;
}
function renderCommunications(data,reset=false){
  const communications=data.communications||{},all=communications.exchanges||[];
  const focus=data.action_agent?.current_goal?.goal_id||data.focus_id;
  const currentOnly=document.getElementById('communication-current').checked;
  const kind=document.getElementById('communication-kind').value;
  const rows=all.filter(item=>(!currentOnly||item.goal_id===focus)&&(kind==='all'||item.kind===kind)).slice().reverse();
  const live=(communications.live_thinking||[]).filter(item=>!currentOnly||!item.goal_id||item.goal_id===focus);
  const checks=communications.checks||{},last=communications.latest_check||{};
  const checkLabel={silent:'无新意见',message:'已送达留言',progress_error:'检查失败',cancelled:'已取消',stale:'旧结果已丢弃'};
  const lastStep=last.window_end??last.step;
  const lastLabel=last.review_request?'已请求正式复盘':checkLabel[last.outcome]||last.outcome;
  const checkInfo=last.outcome?` · 最近后台检查${lastStep!=null?'截至第 '+lastStep+' 步':''}：${lastLabel}`:'';
  const requests=all.filter(item=>item.kind==='discussion_request').length;
  const reviews=all.filter(item=>item.kind==='review_request').length;
  document.getElementById('communication-stats').textContent=`显示 ${rows.length} / ${all.length} 条交流 · 最新在上 · 最多保留最近 ${communications.limit||80} 条 · Goal 要求讨论 ${requests} 次 · 请求复盘 ${reviews} 次${checkInfo}${checks.progress_error?' · 检查失败累计 '+checks.progress_error+' 次':''}`;
  const signature=JSON.stringify([rows,live,kind,currentOnly,focus]);
  if(!reset&&signature===communicationSignature)return;
  communicationSignature=signature;
  const host=document.getElementById('communications'),oldTop=host.scrollTop,oldHeight=host.scrollHeight;
  const liveHost=document.getElementById('goal-live-thinking');
  const panel=host.closest('.communications-panel'),scrolls=new Map();
  panel.querySelectorAll('[data-thinking-scroll]').forEach(node=>scrolls.set(node.dataset.thinkingScroll,{top:node.scrollTop,bottom:node.scrollHeight-node.scrollTop-node.clientHeight<24}));
  // Capture DOM state before replacing nodes; toggle events may still be queued.
  panel.querySelectorAll('details[data-detail-id]').forEach(details=>{
    const key=details.dataset.detailId;
    if(details.open)expandedCommunicationDetails.add(key);else expandedCommunicationDetails.delete(key);
  });
  const liveKeys=new Set(live.map(item=>'thinking-'+item.id));
  for(const key of knownGoalThinking){if(!liveKeys.has(key)){knownGoalThinking.delete(key);expandedCommunicationDetails.delete(key);}}
  for(const key of liveKeys){if(!knownGoalThinking.has(key)){knownGoalThinking.add(key);expandedCommunicationDetails.add(key);}}
  const visibleReports=new Set(rows.map(item=>item.id));
  liveHost.innerHTML=live.filter(item=>!visibleReports.has(item.report_id)).map(item=>goalThinkingHTML(item)).join('');
  const labels={consultation:'Action 咨询',advisory:'Goal 留言',discussion_request:'Goal 要求讨论',review_request:'Goal 请求复盘',handoff:'正式交接'};
  host.innerHTML=rows.map(item=>{
    const tag=['discussion_request','review_request'].includes(item.kind)?'urgent':item.kind==='handoff'?'handoff':'';
    const windowText=item.window_end!=null?`观察 ${item.window_start!=null?item.window_start+'–':''}${item.window_end} 步`:'';
    const action=item.action_message?`<div class="communication-message from-action"><div class="speaker">Action → Goal</div>${communicationText(item.action_message,item.id+'-action')}</div>`:'';
    const goal=item.goal_message?`<div class="communication-message"><div class="speaker">Goal → Action${item.reply_timestamp?' · '+esc(localTime(item.reply_timestamp)):''}</div>${communicationText(item.goal_message,item.id+'-goal')}</div>`:'';
  const statuses={action_autonomous:'Goal 三次失败，Action 自主推进',handoff_recovery:'Goal 三次失败，Action 仅补证',waiting_for_goal:'等待 Goal 回复',reflection_retryable:'Goal 回复失败，等待重试',completed:'Goal 已确认完成',continue:'继续当前目标',ask:'等待用户回答'};
    const status=item.status==='delivered'?'':(statuses[item.status]||item.status||'');
    const thinking=live.filter(trace=>trace.report_id===item.id).map(goalThinkingHTML).join('');
    return `<article class="exchange"><div class="exchange-meta"><span class="exchange-tag ${tag}">${esc(labels[item.kind]||item.kind)}</span>${item.goal_id?`<span>目标 ${esc(item.goal_id)}</span>`:''}${item.step!=null?`<span>第 ${esc(item.step)} 步</span>`:''}${windowText?`<span>${esc(windowText)}</span>`:''}${item.escalated?'<span class="exchange-tag urgent">进入目标审核</span>':''}<time>${esc(localTime(item.timestamp))}</time></div>${action}${goal}${status?`<div class="exchange-status${['waiting_for_goal','reflection_retryable'].includes(item.status)?' attention':''}">${esc(status)}</div>`:''}${thinking}${communicationText(item.reflection,item.id+'-reflection',item.status==='action_autonomous'?'框架恢复通知':'Goal 判断')}${communicationText(item.next_instruction,item.id+'-next','后续目标')}</article>`;
  }).join('')||`<div class="empty">${all.length?'当前筛选下暂无交流。':'尚无交流记录。Action 咨询、Goal 留言和正式交接将在这里实时出现。'}</div>`;
  panel.querySelectorAll('details[data-detail-id]').forEach(details=>details.addEventListener('toggle',()=>{
    if(!details.isConnected)return;
    const key=details.dataset.detailId;
    if(details.open)expandedCommunicationDetails.add(key);else expandedCommunicationDetails.delete(key);
  }));
  panel.querySelectorAll('[data-thinking-scroll]').forEach(node=>{const old=scrolls.get(node.dataset.thinkingScroll);node.scrollTop=!old||old.bottom?node.scrollHeight:old.top;});
  host.scrollTop=reset?0:oldTop>8?Math.max(0,oldTop+host.scrollHeight-oldHeight):0;
}
for(const id of ['communication-current','communication-kind'])document.getElementById(id).addEventListener('change',()=>{
  if(latestDashboard)renderCommunications(latestDashboard,true);
});

function updateHTML(id,html){
  if(panelHTML.get(id)===html)return;
  document.getElementById(id).innerHTML=html;
  panelHTML.set(id,html);
}

function reflectionHTML(goal){
  const reflections=goal.reflections||[];
  const items=reflections.length?reflections.map(item=>{
    const outcome=item.outcome==='initial_planning'?'初始规划':(item.outcome||'reflection');
    return `<div class="goal-reflection"><div class="reflection-meta">${esc(item.timestamp||'')} · ${esc(outcome)}</div><div class="reflection-text">${esc(item.reflection||'')}</div>${item.next_instruction?`<div class="reflection-next">下一目标：${esc(item.next_instruction)}</div>`:''}</div>`;
  }).join(''):'<div class="empty">暂无目标反思</div>';
  return `<div class="goal-reflections"><div class="reflection-heading">目标反思 (${reflections.length})</div>${items}</div>`;
}

function inspectorHTML(goal){
  const tags=[`状态 ${goal.status||'open'}`];
  if(goal.status==='completed')tags.push(`验证 ${goal.verification_status||'unverified'}`);
  if(goal.relation)tags.push(`关系 ${goal.relation}`);
  if(goal.parent)tags.push(`父目标 ${goal.parent}`);
  if(goal.concretization_state){
    tags.push(`具象化 ${goal.concretization_state}`);
    tags.push(`进度 ${Math.round(Number(goal.progress||0)*100)}%`);
    tags.push(`就绪 ${Number(goal.knowledge_readiness||0).toFixed(2)}`);
  }
  const evidence=goal.evidence||[];
  return `<div class="goal-inspector"><div class="tags">${tags.map(tag=>`<span>${esc(tag)}</span>`).join('')}</div>${goal.completion?`<div class="completion">完成条件：${esc(JSON.stringify(goal.completion))}</div>`:''}${evidence.length?`<div class="evidence">证据：${esc(evidence.join('\n'))}</div>`:'<div class="evidence">证据：暂无</div>'}${reflectionHTML(goal)}</div>`;
}

function renderGoalTree(goals){
  const signature=JSON.stringify(goals||[]);
  if(signature===goalSignature)return;
  goalSignature=signature;
  const byId=new Map((goals||[]).map(goal=>[String(goal.id||''),goal]));
  const children=new Map();
  for(const goal of goals||[]){
    const parent=String(goal.parent||'');
    if(parent&&byId.has(parent)){
      if(!children.has(parent))children.set(parent,[]);
      children.get(parent).push(goal);
    }
  }
  const roots=(goals||[]).filter(goal=>!goal.parent||!byId.has(String(goal.parent)));
  const rendered=new Set();
  const nodeHTML=(goal,ancestorLast=[],isLast=true,depth=0)=>{
    const id=String(goal.id||'');
    if(rendered.has(id))return '';
    rendered.add(id);
    const ownChildren=children.get(id)||[];
    const prefix=depth===0?'':ancestorLast.map(last=>last?'    ':'│   ').join('')+(isLast?'└── ':'├── ');
    const collapsed=collapsedGoalBranches.has(id);
    const branch=ownChildren.length?`<button class="branch-toggle" type="button" aria-label="${collapsed?'展开':'折叠'}子目标" aria-expanded="${collapsed?'false':'true'}">${collapsed?'▸':'▾'}</button>`:'<span class="branch-spacer"></span>';
    const detailsOpen=expandedGoalDetails.has(id)?' open':'';
    const childHTML=ownChildren.map((child,index)=>nodeHTML(child,[...ancestorLast,isLast],index===ownChildren.length-1,depth+1)).join('');
    return `<div class="tree-node ${esc(goal.status||'open')}${goal.focused?' focus':''}" data-goal-id="${esc(id)}"><div class="tree-row"><span class="tree-prefix">${esc(prefix)}</span>${branch}<i class="status-dot"></i><details class="goal-details"${detailsOpen}><summary><span class="tree-goal-id">${esc(id)}</span><span class="tree-title">${esc(goal.label||'')}</span></summary>${inspectorHTML(goal)}</details></div>${ownChildren.length?`<div class="tree-children${collapsed?' branch-collapsed':''}">${childHTML}</div>`:''}</div>`;
  };
  let html=roots.map((goal,index)=>nodeHTML(goal,[],index===roots.length-1,0)).join('');
  for(const goal of goals||[])if(!rendered.has(String(goal.id||'')))html+=nodeHTML(goal,[],true,0);
  const host=document.getElementById('goals');
  host.innerHTML=html?`<div class="goal-tree">${html}</div>`:'<div class="empty">尚未建立目标</div>';
  host.querySelectorAll('.branch-toggle').forEach(button=>button.addEventListener('click',event=>{
    event.preventDefault();event.stopPropagation();
    const node=button.closest('.tree-node');
    const id=String(node?.dataset.goalId||'');
    const branchContainer=node?.querySelector(':scope > .tree-children');
    if(!branchContainer)return;
    const nowCollapsed=branchContainer.classList.toggle('branch-collapsed');
    button.textContent=nowCollapsed?'▸':'▾';
    button.setAttribute('aria-expanded',nowCollapsed?'false':'true');
    button.setAttribute('aria-label',nowCollapsed?'展开子目标':'折叠子目标');
    if(nowCollapsed)collapsedGoalBranches.add(id);else collapsedGoalBranches.delete(id);
  }));
  host.querySelectorAll('.goal-details').forEach(details=>details.addEventListener('toggle',()=>{
    const id=String(details.closest('.tree-node')?.dataset.goalId||'');
    if(details.open)expandedGoalDetails.add(id);else expandedGoalDetails.delete(id);
  }));
}

function render(data){
  latestDashboard=data;
  renderCommunications(data);
  const session=data.session||{};
  const ultimateText=data.ultimate_goal||session.task||'尚无终极目标';
  for(const id of ['ultimate','ultimate-full']){
    const element=document.getElementById(id);
    if(element.textContent!==ultimateText)element.textContent=ultimateText;
  }
  const lifecycle=session.run_status||session.status||'unknown';
  const outcome=session.task_outcome||'unverified';
  const active=(data.external_tasks||[]).filter(task=>['running','active','pending'].includes(task.status));
  const activeText=active.length?' · '+active.map(task=>task.summary||task.id).join(' | '):'';
  document.getElementById('meta').textContent=`${data.run} · ${lifecycle} · 任务 ${outcome} · ${session.steps||0} steps · ${data.schema}${activeText}`;
  renderGoalTree(data.goals||[]);
  const ledger=data.ledger||{};
  updateHTML('ledger',!ledger.available?'<div class="empty">旧格式 run，无账本</div>':
    `<details open><summary>用户指令锚点（${(ledger.anchor||[]).length}）</summary>${(ledger.anchor||[]).map(a=>`<div class="strategy">${esc(a.id)} · ${esc(a.kind)}：${esc(a.text)}</div>`).join('')}</details>`+
    `<details open><summary>焦点卡</summary><pre class="communication-text">${esc(ledger.focus_card||'（尚无）')}</pre></details>`+
    `<details><summary>事实（${(ledger.facts||[]).length}）</summary>${(ledger.facts||[]).map(f=>`<div class="strategy">${esc(f.id)} [${esc(f.scope)} · ${esc(f.status)}] ${esc(f.text)} <small>${esc((f.evidence_refs||[]).join(', '))}</small></div>`).join('')}</details>`+
    `<details><summary>待验证（${(ledger.questions||[]).length}）· 失败（${(ledger.failures||[]).length}）</summary>${(ledger.questions||[]).map(q=>`<div class="strategy">${esc(q.id)} ${esc(q.text)}</div>`).join('')}${(ledger.failures||[]).map(x=>`<div class="strategy">${esc(x.id)} ×${esc(x.count)} ${esc(x.description||x.summary)}</div>`).join('')}</details>`+
    `<details><summary>最近拒绝记录（${(ledger.rejections||[]).length}）· 上次整理 step ${esc((ledger.curation||{}).last_success_step||0)}</summary>${(ledger.rejections||[]).map(r=>`<div class="strategy">${esc(r.rule||r.type||'')} ${esc(r.op||'')}：${esc(r.reason||'')}</div>`).join('')}</details>`);

  const strategy=data.current_strategy||{};
  updateHTML('strategy',strategy.description?`<div class="goal-id">${esc(strategy.id||'')} · ${esc(strategy.status||'unknown')}</div><div class="goal-label">${esc(strategy.description)}</div>${strategy.reason?`<div class="strategy">理由：${esc(strategy.reason)}</div>`:''}${strategy.expected_change?`<div class="strategy">预期变化：${esc(strategy.expected_change)}</div>`:''}${strategy.completion?`<div class="completion">策略判断：${esc(JSON.stringify(strategy.completion))}</div>`:''}`:'<div class="empty">当前目标暂无独立策略。</div>');

  const action=data.action_agent||{},lease=action.current_goal||{},ask=action.pending_ask||{};
  updateHTML('action-agent',`<div class="goal-id">状态 ${esc(action.state||'idle')}</div>${ask.question?`<div class="strategy">Goal 正在等待用户：${esc(ask.question)}</div>`:''}${lease.instruction?`<div class="goal-label">${esc(lease.instruction)}</div><div class="tags"><span>当前目标 ${esc(lease.goal_id||'')}</span></div>`:'<div class="empty">尚未设置 Current Goal。</div>'}`);

  const observation=data.latest_observation||{};
  updateHTML('latest-observation',observation.summary?`<div class="goal-label">${esc(observation.summary)}</div><div class="evidence">证据：${esc((observation.evidence||[]).map(item=>`${item.reference}${item.verified?' ✓':' ✗'}`).join('\n')||'未提供')}</div>`:'<div class="empty">Action Agent 尚未回传观察。</div>');

  const facts=Object.entries(data.runtime_facts||{}).slice(0,18);
  updateHTML('facts',facts.length?facts.map(([key,value])=>`<div class="event"><b>${esc(key)}</b><p>${esc(JSON.stringify(value.value??value))}</p></div>`).join(''):'<div class="empty">尚未从结构化工具结果沉淀事实。</div>');

  const plan=data.plan||{},steps=plan.steps||[],tasks=data.external_tasks||[];
  const taskHTML=tasks.map(task=>`<div class="event"><b>长期任务 · ${esc(task.status)}</b><p>${esc(task.summary||task.id)}</p>${task.resume_hint?`<small>${esc(task.resume_hint)}</small>`:''}</div>`).join('');
  const planStrategy=plan.strategy_id?`<div class="goal-id">策略 ${esc(plan.strategy_id)} ${esc(plan.strategy_label||'')}</div>`:'';
  const stepHTML=steps.map((step,index)=>`<div class="event"><b>${index+1}. ${esc(step.status)}</b>${step.status==='completed'?`<small> · ${esc(step.verification_status||'unverified')}</small>`:''}<p>${esc(step.step)}</p>${step.evidence?`<small>证据：${esc(step.evidence)}</small>`:''}${step.retry_when?`<small>重试条件：${esc(step.retry_when)}</small>`:''}</div>`).join('');
  updateHTML('plan',taskHTML+(`<div class="goal-id">${esc(plan.focus_id||'')} ${esc(plan.focus_label||'')}</div>${planStrategy}${plan.note?`<p>${esc(plan.note)}</p>`:''}${stepHTML}`||'<div class="empty">当前焦点尚未制定执行计划。</div>'));

  const events=data.events||[];
  updateHTML('events',events.length?events.slice().reverse().map(event=>`<div class="event"><b>${esc(event.operation)}</b><p>${esc(event.reason)}</p>${event.before||event.after?`<small>${esc(event.before)} → ${esc(event.after)}</small>`:''}</div>`).join(''):'<div class="empty">当前格式暂无独立决策事件；目标状态变化仍会实时刷新。</div>');
}

async function tick(){
  if(requestInFlight)return;
  requestInFlight=true;
  try{
    const response=await fetch('/api/data?t='+Date.now(),{cache:'no-store'});
    if(!response.ok)throw new Error(`HTTP ${response.status}`);
    render(await response.json());
  }catch(error){
    document.getElementById('meta').textContent='读取失败，等待重试';
  }finally{
    requestInFlight=false;
    window.setTimeout(tick,2000);
  }
}
tick();
</script>
</body>
</html>'''


class _QuietServer(ThreadingHTTPServer):
    """看板是旁路诊断，任何请求异常都不得干扰任务终端。

    浏览器关标签、刷新、或中止轮询都会在服务端写响应时抛出连接断开异常。
    默认的 ``handle_error`` 把整个栈打到 stderr，于是一次关标签就在
    agent 的终端里插进十几行 traceback（实测即为此）。连接断开是 HTTP
    服务的常态，直接忽略；其余异常降级到日志文件，仍可排查但不上屏。
    """

    def handle_error(self, request, client_address) -> None:  # noqa: ANN001
        error = sys.exc_info()[1]
        if isinstance(error, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        logger.debug("Goal dashboard request failed from {}: {!r}", client_address, error)


class GoalDashboard:
    def __init__(self, run_dir: str | Path, host: str = "127.0.0.1", port: int = 8787) -> None:
        self.run_dir, self.host, self.port = Path(run_dir), host, port
        self.server: ThreadingHTTPServer | None = None

    def start(self) -> str:
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                return

            def do_GET(self) -> None:
                # 用量路由按不含查询串的路径精确匹配。
                route = urlsplit(self.path).path
                if self.path.startswith("/api/data"):
                    body = json.dumps(build_dashboard_data(dashboard.run_dir), ensure_ascii=False).encode()
                    kind = "application/json; charset=utf-8"
                elif route == "/api/usage":
                    body = json.dumps(build_usage_data(dashboard.run_dir), ensure_ascii=False).encode()
                    kind = "application/json; charset=utf-8"
                elif route == "/api/context":
                    body = json.dumps(build_context_data(dashboard.run_dir), ensure_ascii=False).encode()
                    kind = "application/json; charset=utf-8"
                elif route in ("/context", "/context/"):
                    body, kind = CONTEXT_PAGE.encode(), "text/html; charset=utf-8"
                elif route in ("/usage", "/usage/"):
                    body, kind = USAGE_PAGE.encode(), "text/html; charset=utf-8"
                elif route in ("/memory", "/memory/"):
                    from sn_agent.runtime.goal.memory_page import build_memory_page

                    body, kind = build_memory_page(dashboard.run_dir).encode(), "text/html; charset=utf-8"
                elif self.path in ("/", "/index.html"):
                    body, kind = PAGE.encode(), "text/html; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                try:
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    # 客户端已断开：这次响应没人要了，不是错误。
                    return

        self.server = _QuietServer((self.host, self.port), Handler)
        self.port = int(self.server.server_address[1])
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://{self.host}:{self.port}/"

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="实时查看Agent目标变化")
    parser.add_argument("run_dir")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args(argv)
    dashboard = GoalDashboard(args.run_dir, host=args.host, port=args.port)
    print(dashboard.start(), flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        dashboard.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
