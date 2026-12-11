"""Repeated-task baseline: completion rate, steps, wall time and tokens per suite task.

Usage::

    python -m sn_agent.eval.baseline [--suite sn_agent/eval/suites/mud_v1.json] [--since 2026-11-04] \
        [--code <fingerprint prefix>] --out report/baseline

Runs are matched to suite tasks by their task text (whitespace ignored). Writes ``<out>.csv``
(one row per run) and ``<out>.md`` (per-task summary plus the runs).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from sn_agent.eval.context_v3_metrics import _json, _rows

DEFAULT_SUITE = Path(__file__).parent / "suites" / "mud_v1.json"
COLUMNS = ["task", "run", "code", "started", "outcome", "minutes", "steps", "goals_done", "goals_total",
           "deaths", "llm_calls", "total_tokens", "cached_tokens", "memory_ok", "memory_total", "milestones"]
_DEATH = "你的眼前一黑"


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _ts(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _num(value: float | None) -> str:
    return "—" if value is None else f"{value:g}"


_GAME_TOOLS = {"write_stdin", "exec"}  # tools whose output comes from the game (directly or via a script)
# Memory text names the NPCs too ("平一指(ping yizhi)" in a fact): a match there is not a visit.
_MEMORY_ECHO = re.compile(r"历史世界知识|跨运行|历史任务记忆|事实：")


def _game_receipt(row: dict[str, Any]) -> str:
    try:
        tools = {call.get("tool") for call in json.loads(row.get("action") or "[]")}
    except (ValueError, AttributeError, TypeError):
        tools = set()
    text = str(row.get("environment_response") or "")
    return "" if (tools and not tools <= _GAME_TOOLS) or _MEMORY_ECHO.search(text) else text


def _milestones(history: list[dict[str, Any]], patterns: dict[str, str]) -> dict[str, int]:
    """First step whose game receipt matches each pattern (§ suite ``milestones``).

    2026-11-04: memory query receipts and state-view echoes no longer count; before this fix the
    memory runs "found" 平一指 at step 36 by reading his name in a fact.
    """
    found = {}
    for name, pattern in patterns.items():
        step = next((row.get("step") for row in history
                     if re.search(pattern, _game_receipt(row))), None)
        if step is not None:
            found[name] = step
    return found


def run_row(run_dir: Path, task_id: str, milestones: dict[str, str] | None = None) -> dict[str, Any]:
    session = _json(run_dir / "session.json")
    history = _rows(run_dir / "history.jsonl")
    tree = _json(run_dir / "goal_state.json").get("tree") or {}
    nodes = tree.get("nodes") or []
    root = next((n for n in nodes if n.get("goal_id") == tree.get("root_id")), None)
    outcome = session.get("task_outcome") or "unknown"
    if root and root.get("status") == "completed":
        outcome = "succeeded"
    start = _ts(session.get("started_at"))
    end = _ts(session.get("finished_at")) if outcome == "succeeded" else None
    end = end or (_ts(history[-1].get("timestamp")) if history else None)
    usage = [row.get("usage") or {} for row in _rows(run_dir / "llm_usage.jsonl")]
    memory: dict[str, bool] = {}
    for row in _rows(run_dir / "task_memory_runtime" / "task_memory_agent_runs.jsonl"):
        if row.get("operation") in {"query", "curate"}:
            memory[row["memory_run_id"]] = memory.get(row["memory_run_id"], True) and not row.get("error")
    return {
        "task": task_id, "run": run_dir.name,
        "code": str((session.get("build_identity") or {}).get("code_fingerprint") or "")[:8],
        "started": start.astimezone().strftime("%m-%d %H:%M") if start else "",
        "outcome": outcome,
        "minutes": round((end - start).total_seconds() / 60, 1) if start and end else None,
        "steps": len(history),
        "goals_done": sum(1 for n in nodes if n.get("status") == "completed" and n is not root),
        "goals_total": max(0, len(nodes) - 1),
        "deaths": sum(_DEATH in str(row.get("environment_response") or "") for row in history),  # steps, not echoes
        "llm_calls": len(usage),
        "total_tokens": sum(int(u.get("total_tokens") or 0) for u in usage),
        "cached_tokens": sum(int(u.get("cached_tokens") or 0) for u in usage),
        "memory_ok": sum(memory.values()), "memory_total": len(memory),
        "milestones": _milestones(history, milestones or {}),
    }


def collect(runs_dir: Path, suite: dict[str, Any], *, since: str = "", code: str = "") -> list[dict[str, Any]]:
    by_text = {_norm(item["task"]): item for item in suite["tasks"]}
    rows = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name >= since.replace("-", "")):
        item = by_text.get(_norm(_json(run_dir / "session.json").get("task") or ""))
        if item is None:
            continue
        row = run_row(run_dir, item["id"], {**suite.get("milestones", {}), **item.get("milestones", {})})
        if row["steps"] and row["code"].startswith(code):
            rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]], suite: dict[str, Any]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task"]].append(row)

    def median(values):
        values = [v for v in values if v is not None]
        return round(statistics.median(values), 1) if values else None

    out = []
    for item in suite["tasks"]:
        runs = grouped.get(item["id"], [])
        won = [r for r in runs if r["outcome"] == "succeeded"]
        out.append({
            "task": item["id"], "runs": len(runs), "succeeded": len(won),
            "success_rate": f"{len(won) / len(runs):.0%}" if runs else "",
            # Successful runs measure efficiency; unfinished ones only bound it from below.
            "median_minutes": median(r["minutes"] for r in won), "median_steps": median(r["steps"] for r in won),
            "median_tokens_m": median(r["total_tokens"] / 1e6 for r in won),
            "median_goals_done": median(r["goals_done"] for r in runs), "deaths": sum(r["deaths"] for r in runs),
            # Milestones count every run that reached them: the steps spent getting there.
            "milestones": " · ".join(
                f"{name} {_num(median(r['milestones'].get(name) for r in runs))}"
                f"（{sum(name in r['milestones'] for r in runs)}/{len(runs)}）"
                for name in {**suite.get("milestones", {}), **item.get("milestones", {})}) if runs else "",
        })
    return out


def write_report(rows: list[dict[str, Any]], summary: list[dict[str, Any]], out: Path, title: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**row, "milestones": " ".join(f"{k}@{v}" for k, v in row["milestones"].items())} for row in rows]
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    def table(items, columns):
        lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        return lines + ["| " + " | ".join("" if i[c] is None else str(i[c]) for c in columns) + " |" for i in items]

    text = [f"# 评测基线：{title}", "", "## 按任务汇总", "",
            "时长、步数、token 只统计成功的运行；未完成的运行只说明“至少需要这么多”。", ""]
    text += table(summary, list(summary[0]) if summary else [])
    text += ["", "## 各次运行", ""] + table(rows, COLUMNS)
    out.with_suffix(".md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--since", default="", help="只统计该日期及之后启动的运行，如 2026-11-04")
    parser.add_argument("--code", default="", help="只统计 code_fingerprint 以此开头的运行")
    parser.add_argument("--out", type=Path, default=Path("report/baseline"))
    args = parser.parse_args(argv)
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    rows = collect(args.runs_dir, suite, since=args.since, code=args.code)
    write_report(rows, summarize(rows, suite), args.out, suite["name"])
    print(f"{len(rows)} runs → {args.out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
