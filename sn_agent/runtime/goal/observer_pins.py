"""Facts the background observer pins from the ledger as useful for the current goal branch.

The observer only reads the last twenty steps. Rather than writing its own summaries (which can
state something the receipts never said), it *selects* ledger facts by id. The program then shows
the pinned facts verbatim from the ledger, so the observer can omit a fact but cannot invent one,
and a fact the ledger later invalidates drops out of the pinned view by itself.

Pins belong to the goal that was current when they were chosen. The observer and formal review see
only the current branch (the goal and its ancestors); a finished goal's pins are dropped, while an
unfinished parallel branch keeps its pins in storage without showing them.

The ledger is a curated view, so "not pinned" or "not in the ledger" never means "not done".
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from sn_agent.runtime.ledger.store import LEDGER_SNAPSHOT
from sn_agent.utils.atomic_file import atomic_write_text

PINS_FILE = "observer_pins.json"
MAX_BRANCH_PINS = 30
MAX_CANDIDATES = 80
CANDIDATE_TEXT_CHARS = 60
_FACT_ID = re.compile(r"^F([1-9][0-9]*)$")

PINS_POLICY = (
    "ledger_pins 是账本里已验证的事实：pinned 是你已置顶、对当前目标分支有用的事实全文；"
    "candidates 是这一轮要筛选的事实（只给编号和前 60 字；列出的算已筛选，omitted_candidates 是还没轮到的条数，"
    "会在后续几次观察里继续给你）。"
    "每次观察用 pin 填写应置顶的事实编号（如 F49），用 unpin 填写已不再有用或与当前目标无关的置顶编号。"
    "只能填账本里真实存在的编号，不要写事实内容；置顶的是对判断当前目标进展、避免重复和遗漏有用的事实，"
    "不是越多越好，已置顶的无需再填，没有变化就留空数组。"
    "账本是整理出来的摘要，可能没记下某些操作：说“某事没做过/没有回执”之前，必须先核对 pinned 和窗口轨迹，"
    "置顶里没有不等于没做过，也不能因为回执被节选就断定原文没有。"
)


def _fact_number(fact_id: Any) -> int:
    match = _FACT_ID.match(str(fact_id))
    return int(match[1]) if match else 0


def read_verified_facts(run_dir: Path | str | None) -> dict[str, dict[str, Any]]:
    """Verified ledger facts by id; empty when the run has no (readable) ledger."""
    if run_dir is None:
        return {}
    path = Path(run_dir) / LEDGER_SNAPSHOT
    try:
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, ValueError):
        return {}
    facts = (state or {}).get("facts", [])
    return {
        str(fact["id"]): fact for fact in facts
        if isinstance(fact, dict) and fact.get("status") == "verified" and _fact_number(fact.get("id"))
    }


def _chain(tree: Any, goal_id: str | None) -> list[str]:
    """Goal ids from the outermost non-root ancestor down to the current goal."""
    if goal_id is None:
        return []
    try:
        return [node.goal_id for node in tree.active_chain(goal_id) if node.goal_id != tree.root_id]
    except Exception:
        return []


def _finished(tree: Any, goal_id: str) -> bool:
    try:
        return tree.get(goal_id).is_terminal()
    except Exception:
        return True  # a goal the tree no longer knows has nothing left to show


class ObserverPins:
    """Per-run pins keyed by goal id; persisted so a resumed run keeps them."""

    def __init__(self, run_dir: Path | str | None) -> None:
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.path = self.run_dir / PINS_FILE if self.run_dir is not None else None
        self.goals: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
            self.goals = {
                str(goal_id): {
                    "pins": [str(item) for item in entry.get("pins", []) if _fact_number(item)],
                    "screened": sorted({int(n) for n in entry.get("screened", [])}),
                }
                for goal_id, entry in state.get("goals", {}).items()
            }
        except (OSError, ValueError, TypeError, AttributeError):
            self.goals = {}

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            atomic_write_text(self.path, json.dumps({"goals": self.goals}, ensure_ascii=False, indent=1))
        except OSError:
            pass  # pins are an aid; a failed write must not stop observation

    def _entry(self, goal_id: str) -> dict[str, Any]:
        return self.goals.setdefault(goal_id, {"pins": [], "screened": []})

    def visible_ids(self, tree: Any, goal_id: str | None) -> list[str]:
        """Pinned ids on the current branch, outermost goal first; finished goals show nothing."""
        ids: list[str] = []
        for chain_id in _chain(tree, goal_id):
            if chain_id in self.goals and not _finished(tree, chain_id):
                ids.extend(item for item in self.goals[chain_id]["pins"] if item not in ids)
        return ids

    def pinned_facts(self, tree: Any, goal_id: str | None) -> list[dict[str, Any]]:
        """Pinned facts as the ledger states them now; invalidated or missing ones drop out."""
        facts = read_verified_facts(self.run_dir)
        return [
            {"id": fact_id, "text": facts[fact_id]["text"], "evidence_refs": list(facts[fact_id].get("evidence_refs", []))[-3:]}
            for fact_id in self.visible_ids(tree, goal_id) if fact_id in facts
        ]

    def candidates(self, tree: Any, goal_id: str) -> tuple[list[dict[str, Any]], int]:
        """Verified facts this goal has not screened yet, newest first, compact.

        At most MAX_CANDIDATES per call; the rest stay unscreened and come up in later calls, so a
        long ledger is covered completely instead of silently cutting off its oldest facts.
        Returns the rows (listed in id order) and how many unscreened facts were left for later.
        """
        facts = read_verified_facts(self.run_dir)
        screened = set(self.goals.get(goal_id, {}).get("screened", []))
        pinned = set(self.visible_ids(tree, goal_id))
        fresh = sorted(
            (fact for fact_id, fact in facts.items() if _fact_number(fact_id) not in screened and fact_id not in pinned),
            key=lambda fact: _fact_number(fact["id"]), reverse=True,
        )
        shown, left = fresh[:MAX_CANDIDATES], len(fresh) - len(fresh[:MAX_CANDIDATES])
        rows = [{
            "id": fact["id"],
            "text": str(fact["text"])[:CANDIDATE_TEXT_CHARS] + ("…" if len(str(fact["text"])) > CANDIDATE_TEXT_CHARS else ""),
        } for fact in sorted(shown, key=lambda fact: _fact_number(fact["id"]))]
        return rows, left

    def apply(
        self, tree: Any, goal_id: str, pin: Iterable[Any], unpin: Iterable[Any], *,
        screened: Iterable[Any] = (),
    ) -> dict[str, int]:
        """Record the observer's choice. Unknown ids are skipped, never fatal."""
        stats = {"pinned": 0, "unpinned": 0, "skipped": 0}
        chain = _chain(tree, goal_id)
        if not chain:
            return stats
        facts = read_verified_facts(self.run_dir)
        entry = self._entry(goal_id)
        for raw in pin or []:
            fact_id = str(raw).strip().upper()
            if fact_id not in facts or fact_id in self.visible_ids(tree, goal_id):
                stats["skipped"] += 1
                continue
            entry["pins"].append(fact_id)
            stats["pinned"] += 1
        for raw in unpin or []:
            fact_id = str(raw).strip().upper()
            owner = next((cid for cid in chain if fact_id in self.goals.get(cid, {}).get("pins", [])), None)
            if owner is None:
                stats["skipped"] += 1
                continue
            self.goals[owner]["pins"].remove(fact_id)
            stats["unpinned"] += 1
        # A branch keeps a bounded set: past the cap the oldest pins of this goal go first.
        if len(entry["pins"]) > MAX_BRANCH_PINS:
            del entry["pins"][:-MAX_BRANCH_PINS]
        entry["screened"] = sorted(set(entry["screened"]) | {n for n in map(_fact_number, screened) if n})
        self._save()
        return stats

    def prune(self, tree: Any) -> int:
        """Drop entries of goals that are finished or gone; unfinished parallel branches are kept."""
        stale = [goal_id for goal_id in self.goals if _finished(tree, goal_id)]
        for goal_id in stale:
            del self.goals[goal_id]
        if stale:
            self._save()
        return len(stale)
