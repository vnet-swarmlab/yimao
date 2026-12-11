"""Seed long-term world memory from past runs (docs/memory-v1/prd.md §5.11).

Usage::

    python -m sn_agent.runtime.world_memory.importer data/runs/<run> [...] [--root .world-memory]

Replays each run's receipts through the extractor and integrates its ledger world facts. A run
already present in the store is skipped, so the command can be repeated.

``--procedures`` also distills each ended sub-goal into procedure memory (§5.6) with the ledger
curator model. Runs from before step segments existed get them from node timestamps, mapped onto
the timestamps of ``history.jsonl``.
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import json
from pathlib import Path
from types import SimpleNamespace

from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree
from sn_agent.runtime.ledger.refs import HistoryIndex
from sn_agent.runtime.world_memory.service import WorldMemory
from sn_agent.runtime.world_memory.store import WorldStore


def import_run(root: Path, run_dir: Path) -> str:
    session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    memory = WorldMemory(root, run_dir.name, lambda: session.get("task") or "")
    seen = memory.store.db.execute("SELECT 1 FROM room_runs WHERE run_id = ? UNION "
                                   "SELECT 1 FROM fact_evidence WHERE run_id = ? LIMIT 1",
                                   (run_dir.name, run_dir.name)).fetchone()
    if seen:
        return "skipped (already imported)"
    steps = 0
    for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        observations = [o for layer in (memory.extractor, memory.reported)
                        for o in layer.feed(row.get("action"), row.get("environment_response"), row.get("step", 0))]
        memory.store.record(run_dir.name, row.get("step", 0), observations)
        steps += 1
    facts = 0
    ledger = run_dir / "ledger.json"
    if ledger.exists():
        facts = memory.integrate(json.loads(ledger.read_text(encoding="utf-8")), steps)
    return f"{steps} steps, {facts} world facts → {memory.store.scope}"


def segments(run_dir: Path, tree: GoalEvolutionTree) -> list:
    """Ended sub-goals with step segments, oldest end first (so same-kind merges accumulate)."""
    stamps = []
    for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row.get("step"), int) and row.get("timestamp"):
            stamps.append((row["timestamp"], row["step"]))
    stamps.sort()
    times = [t for t, _ in stamps]
    ended = []
    for node in tree.all_goals():
        if node.goal_id == tree.root_id or not node.is_terminal() or not stamps:
            continue
        if node.ended_step is None:
            end = stamps[max(0, bisect.bisect_right(times, node.updated_at) - 1)][1]
            start = stamps[min(len(stamps) - 1, bisect.bisect_left(times, node.created_at))][1]
            if node.started_step is not None:  # the last goal ends in a review after the final step
                start = node.started_step
            node.started_step, node.ended_step = min(start, end), end
        ended.append(node)
    return sorted(ended, key=lambda n: n.ended_step)


async def import_procedures(root: Path, run_dir: Path, llm) -> str:
    session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    memory = WorldMemory(root, run_dir.name, lambda: session.get("task") or "")
    if memory.store.db.execute("SELECT 1 FROM proc_evidence WHERE run_id = ? LIMIT 1", (run_dir.name,)).fetchone():
        return "procedures skipped (already imported)"
    try:
        tree = GoalEvolutionTree.from_dict(json.loads((run_dir / "goal_state.json").read_text(encoding="utf-8"))["tree"])
    except (OSError, ValueError, KeyError):
        return "procedures skipped (no goal tree)"
    ledger_path = run_dir / "ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    history = HistoryIndex(run_dir)
    lines, reports = history.summaries(10 ** 9), history.reports(10 ** 9)
    made = 0
    for node in segments(run_dir, tree):
        made += bool(await memory.distill_goal(node, ledger, lines, llm, reports=reports))
        memory.store.set_downstream(run_dir.name, [c.goal_id for c in tree.children(node.goal_id)],
                                    node.status == "completed")
    return f"{made} procedure evidence"


def curator_llm():
    """The ledger curator model from the user's config, as the live run would use it."""
    from sn_agent.config.loader import load_config
    from sn_agent.runtime.providers.factory import make_provider

    config = load_config()
    curator = config.context_governance.curator
    copy = config.model_copy(deep=True)
    copy.agents.defaults.model = curator.model or config.agents.defaults.model
    if curator.provider:
        copy.agents.defaults.provider = curator.provider
    return SimpleNamespace(provider=make_provider(copy), model=copy.agents.defaults.model,
                           retry_mode=getattr(config.agents.defaults, "provider_retry_mode", None),
                           timeout_seconds=curator.timeout_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".world-memory"))
    parser.add_argument("--procedures", action="store_true", help="也从完成的子目标提炼流程经验（调用整理模型）")
    parser.add_argument("--merge-facts", action="store_true", help="导入后把同一事实的不同说法合并成一条")
    args = parser.parse_args(argv)
    llm = curator_llm() if args.procedures else None
    # Oldest run first (run ids start with their start time), whichever directory holds it.
    for run in sorted((p for p in args.runs if (p / "history.jsonl").exists()), key=lambda p: p.name):
        print(run.name, import_run(args.root, run))
        if llm is not None:
            print(run.name, asyncio.run(import_procedures(args.root, run, llm)))
    if args.merge_facts:
        for path in sorted(args.root.glob("*.sqlite")):
            print(path.stem, "merged", WorldStore(args.root, path.stem).merge_facts(), "facts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
