"""Long-term world memory per game server (docs/memory-v1/prd.md §5.3, §5.8).

One SQLite file per scope under ``<launch dir>/.world-memory/``; WAL lets parallel runs write.
Every write is also appended to ``<scope>.changes.jsonl``. Evidence is kept per run, so
confidence is computed from how many runs support or refute an item, never stored as a score.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from sn_agent.runtime.trace import utc_now_iso
from sn_agent.runtime.world_memory.envs import layer_for

LEVELS = {"observed": 0.9, "verified": 0.8, "assumed": 0.4, "imported": 0.3}
SURE_LEVELS = {"observed", "verified"}
ASSUMED_DECAY, DECAY_AFTER_RUNS, HIDE_BELOW = 0.7, 3, 0.15  # §5.8, appendix A
_SCHEMA = """
CREATE TABLE IF NOT EXISTS rooms (room_id TEXT PRIMARY KEY, title TEXT, descr TEXT, exits TEXT);
CREATE TABLE IF NOT EXISTS room_runs (room_id TEXT, run_id TEXT, count INTEGER, last_step INTEGER,
    PRIMARY KEY (room_id, run_id));
CREATE TABLE IF NOT EXISTS edges (from_id TEXT, dir TEXT, to_id TEXT, run_id TEXT, count INTEGER,
    PRIMARY KEY (from_id, dir, to_id, run_id));
CREATE TABLE IF NOT EXISTS npcs (name TEXT, room_id TEXT, run_id TEXT, PRIMARY KEY (name, room_id, run_id));
CREATE TABLE IF NOT EXISTS facts (fact_key TEXT PRIMARY KEY, text TEXT);
CREATE TABLE IF NOT EXISTS fact_evidence (fact_key TEXT, run_id TEXT, step INTEGER, polarity INTEGER,
    level TEXT, PRIMARY KEY (fact_key, run_id, polarity));
CREATE TABLE IF NOT EXISTS fact_shown (fact_key TEXT, run_id TEXT, PRIMARY KEY (fact_key, run_id));
CREATE TABLE IF NOT EXISTS fact_alias (alias TEXT PRIMARY KEY, fact_key TEXT);
CREATE TABLE IF NOT EXISTS procedures (proc_id TEXT PRIMARY KEY, title TEXT, preconditions TEXT, key_steps TEXT);
CREATE TABLE IF NOT EXISTS proc_evidence (proc_id TEXT, run_id TEXT, goal_id TEXT, goal TEXT, step INTEGER,
    success INTEGER, steps INTEGER, downstream INTEGER, PRIMARY KEY (proc_id, run_id, goal_id));
CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, task_key TEXT, success INTEGER, steps INTEGER,
    minutes REAL, score REAL);
CREATE TABLE IF NOT EXISTS leads (lead TEXT PRIMARY KEY, run_id TEXT, tried_by TEXT, seen INTEGER DEFAULT 1);
"""


# Compass moves and their way back: a move seen one way votes for the reverse edge too.
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east", "up": "down", "down": "up",
            "northeast": "southwest", "southwest": "northeast", "northwest": "southeast", "southeast": "northwest",
            "enter": "out", "out": "enter", "northup": "southdown", "southdown": "northup",
            "southup": "northdown", "northdown": "southup", "eastup": "westdown", "westdown": "eastup",
            "westup": "eastdown", "eastdown": "westup"}

_ADDRESS = re.compile(r"(\d{1,3}(?:\.\d{1,3}){3})\s*[: ]\s*(\d{2,5})")
_HOST = re.compile(r"\b((?:[a-z0-9-]+\.)+[a-z]{2,})\s*[: ]\s*(\d{2,5})\b", re.I)


def task_key(task: str) -> str:
    """Runs of one task share its first line; numbers in it (episode, address) are not the task.

    ponytail: first line with digits masked; a task worded differently counts as another task.
    """
    first = next((line for line in (task or "").splitlines() if line.strip()), "")
    return re.sub(r"\d+", "#", re.sub(r"\s+", "", first))


def scope_for(text: str, declared: str | None = None) -> str:
    """Which store a task's memory lives in (stage 2 M).

    An environment that declares itself (``worldMemory.scope``) wins; else the server in the user's
    words, e.g. ``198.51.100.10 6666`` → ``198.51.100.10_6666`` (RFC 5737 placeholder IP; existing
    stores keep their names) or an explicit host with a port; else the task itself, so tasks without
    a server no longer share one ``default`` store. ``default`` is left for a run whose task is not
    known yet.
    """
    if declared:
        return re.sub(r"[^\w.-]+", "_", declared)
    if found := _ADDRESS.search(text or ""):
        return f"{found.group(1)}_{found.group(2)}"
    if found := _HOST.search(text or ""):  # explicit host:port; ponytail: web/app envs use worldMemory.scope
        return f"{found.group(1).lower()}_{found.group(2)}"
    key = task_key(text)
    return f"task-{hashlib.sha1(key.encode()).hexdigest()[:10]}" if key else "default"


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


# Facts that belong to one past run, not to the world (G-4): an old character's account and
# password, and the run's own workspace scripts (every run starts with an empty workspace).
_RUN_LOCAL = re.compile(
    r"密码[^，。；、]{0,6}?[A-Za-z0-9_]{4,}|(?:账号|英文名|ID)\s*[A-Za-z][A-Za-z0-9_]{3,}|workspace/|scripts/|\.py\b")


def run_local(text: str) -> bool:
    return bool(_RUN_LOCAL.search(text or ""))


# Memory or a script comment restated without a receipt: echoes, not new knowledge (learn4: 9–14 a store).
_ECHO_TEXT = re.compile(r"^据[^：，,]{0,12}(记忆|脚本|注释|报告)|未经回执|（未验证）|\(未验证\)")


def echo_text(text: str) -> bool:
    return bool(_ECHO_TEXT.search(text or ""))


# A step reference with its ranges and lists ("step:92–95、99–108"): revisions of one fact differ in these.
_STEP_REF = re.compile(r"step:\s*\d+(?:\s*[–\-~、,，/]\s*(?:step:\s*)?\d+)*")
MAX_OPEN_LEADS = 200  # per store; the least-noted oldest go first
LEAD_SHARE = 0.5  # share of the shorter lead's words two leads have in common to be one lead
MERGE_SHARE = 0.75  # 2026-11-04 probe on 4988 facts: 0.75 merged 814, all sampled pairs true duplicates;
                    # at 0.6 different road segments and shops started to merge


def _signature(text: str) -> tuple[Counter, int, frozenset]:
    """Bigrams, their mass and the numbers of a fact; step references differ between runs."""
    plain = _STEP_REF.sub("", text or "")
    words = _terms(plain)
    return words, sum(words.values()), frozenset(re.findall(r"\d+", plain))


def _same_fact(a: tuple, b: tuple) -> bool:
    """Two wordings of one fact: same numbers, similar length, most bigrams of the shorter shared."""
    (wa, sa, na), (wb, sb, nb) = a, b
    return na == nb and min(sa, sb) >= 0.6 * max(sa, sb) and sum((wa & wb).values()) >= MERGE_SHARE * min(sa, sb)


def _terms(text: str) -> Counter:
    text = text or ""
    cjk = re.findall(r"[一-鿿]+", text)
    grams = [run[i:i + 2] for run in cjk for i in range(max(1, len(run) - 1))]
    return Counter(grams + re.findall(r"[a-z0-9_]{2,}", text.lower()))


def confidence(level: str, support: int, refute: int) -> float:
    """(1 − (1 − b)^s) × s / (s + r), capped at 0.99 (§5.8)."""
    if support <= 0:
        return 0.0
    base = LEVELS.get(level, LEVELS["imported"])
    return round(min(0.99, (1 - (1 - base) ** support) * support / (support + refute)), 2)


class WorldStore:
    def __init__(self, root: str | Path, scope: str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.scope = scope
        self.layer = layer_for(scope)  # MUD wording filters and examples, when this is a MUD server
        self.changes = self.root / f"{scope}.changes.jsonl"
        self.db = sqlite3.connect(self.root / f"{scope}.sqlite", timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(_SCHEMA)
        if "seen" not in {row[1] for row in self.db.execute("PRAGMA table_info(leads)")}:  # stores before T
            self.db.execute("ALTER TABLE leads ADD COLUMN seen INTEGER DEFAULT 1")
        self._graph: dict[str, list[tuple[str, str]]] | None = None
        self._canon: list[tuple[str, tuple]] | None = None  # (fact_key, signature), loaded on first new text
        self._idf: dict[str, float] | None = None

    def _log(self, run_id: str, step: int, op: str, data: dict[str, Any]) -> None:
        with self.changes.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"ts": utc_now_iso(), "run": run_id, "step": step, "op": op, **data},
                                    ensure_ascii=False) + "\n")

    def map_text(self, text: str) -> bool:
        """What this environment's map already holds; without a layer nothing is filtered (Z-machine
        route facts were its only way-finding while its rooms table was empty)."""
        return bool(self.layer and self.layer.map_text(text))

    # -- writes ------------------------------------------------------------------
    def record(self, run_id: str, step: int, observations: list[tuple]) -> None:
        """Rooms, NPCs and edges from the extractor (level: observed)."""
        if not observations:
            return
        with self.db:
            for item in observations:
                if item[0] == "room":
                    room = item[1]
                    self.db.execute("INSERT INTO rooms VALUES (?, ?, ?, ?) ON CONFLICT DO UPDATE SET "
                                    "descr = COALESCE(NULLIF(excluded.descr, ''), descr)",
                                    (room["id"], room["title"], room["desc"], json.dumps(room["exits"])))
                    self.db.execute("INSERT INTO room_runs VALUES (?, ?, 1, ?) ON CONFLICT DO UPDATE SET "
                                    "count = count + 1, last_step = excluded.last_step",
                                    (room["id"], run_id, step))
                    for name in room["npcs"]:
                        self.db.execute("INSERT OR IGNORE INTO npcs VALUES (?, ?, ?)", (name, room["id"], run_id))
                elif item[0] == "edge":
                    self.db.execute("INSERT INTO edges VALUES (?, ?, ?, ?, 1) ON CONFLICT DO UPDATE SET "
                                    "count = count + 1", (item[1], item[2], item[3], run_id))
        self._graph = None
        self._log(run_id, step, "observe", {"items": [list(o) if o[0] == "edge" else ["room", o[1]["id"]]
                                                      for o in observations]})

    def _resolve(self, text: str) -> str:
        """The key a wording belongs to: itself, a known alias, or a same-fact wording already stored."""
        key = _norm(text)
        row = self.db.execute("SELECT fact_key FROM fact_alias WHERE alias = ?", (key,)).fetchone()
        if row or self.db.execute("SELECT 1 FROM facts WHERE fact_key = ?", (key,)).fetchone():
            return row[0] if row else key
        if self._canon is None:
            self._canon = [(k, _signature(t)) for k, t in self.db.execute("SELECT fact_key, text FROM facts")]
        sig = _signature(text)
        same = next((k for k, other in self._canon if _same_fact(sig, other)), None)
        if same is None:
            self._canon.append((key, sig))
            return key
        self.db.execute("INSERT OR IGNORE INTO fact_alias VALUES (?, ?)", (key, same))
        return same

    def add_fact(self, run_id: str, step: int, text: str, level: str, *, refute: bool = False,
                 same_as: str | None = None) -> str | None:
        """``same_as``: the curator judged ``text`` a restatement of that stored fact; it gets the evidence."""
        known = bool(same_as) and self.db.execute(
            "SELECT 1 FROM facts WHERE fact_key = ?", (same_as,)).fetchone() is not None
        if not known and (not _norm(text) or run_local(text) or self.map_text(text) or echo_text(text)):
            return None
        with self.db:
            key = same_as if known else self._resolve(text)
            self.db.execute("INSERT OR IGNORE INTO facts VALUES (?, ?)", (key, text))
            self.db.execute("INSERT OR REPLACE INTO fact_evidence VALUES (?, ?, ?, ?, ?)",
                            (key, run_id, step, -1 if refute else 1, level))
        self._log(run_id, step, "fact", {"text": text, "level": level, "refute": refute, "key": key})
        return key

    def refute(self, run_id: str, step: int, key: str) -> None:
        """A receipt in this run showed a stored fact wrong."""
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO fact_evidence VALUES (?, ?, ?, -1, 'verified')", (key, run_id, step))
        self._log(run_id, step, "refute", {"key": key})

    def supersede(self, run_id: str, old: str, new: str) -> None:
        """A run revised the wording of one of its facts: its support moves to the new text, and
        an old text no other run supports goes, so revisions do not pile up as separate facts."""
        with self.db:
            self.db.execute("DELETE FROM fact_evidence WHERE fact_key = ? AND run_id = ?", (old, run_id))
            if self.db.execute("SELECT 1 FROM fact_evidence WHERE fact_key = ?", (old,)).fetchone() is None:
                self.db.execute("DELETE FROM facts WHERE fact_key = ?", (old,))
                self.db.execute("DELETE FROM fact_shown WHERE fact_key = ?", (old,))
                self.db.execute("UPDATE fact_alias SET fact_key = ? WHERE fact_key = ?", (new, old))
                self.db.execute("INSERT OR REPLACE INTO fact_alias VALUES (?, ?)", (old, new))
                if self._canon is not None:
                    self._canon = [(k, sig) for k, sig in self._canon if k != old]
        self._log(run_id, 0, "supersede", {"old": old, "new": new})

    def merge_facts(self) -> int:
        """Fold same-fact wordings already stored into one fact each (best supported, shortest wins)."""
        rows = self.db.execute(
            "SELECT f.fact_key, f.text FROM facts f JOIN fact_evidence e USING (fact_key) GROUP BY 1 "
            "ORDER BY COUNT(DISTINCT e.run_id) DESC, LENGTH(f.text)").fetchall()
        canon: list[tuple[str, tuple]] = []
        merged = 0
        with self.db:
            for key, text in rows:
                sig = _signature(text)
                same = next((k for k, other in canon if _same_fact(sig, other)), None)
                if same is None:
                    canon.append((key, sig))
                    continue
                self.db.execute("INSERT OR IGNORE INTO fact_evidence SELECT ?, run_id, step, polarity, level "
                                "FROM fact_evidence WHERE fact_key = ?", (same, key))
                self.db.execute("DELETE FROM fact_evidence WHERE fact_key = ?", (key,))
                self.db.execute("DELETE FROM facts WHERE fact_key = ?", (key,))
                self.db.execute("UPDATE fact_alias SET fact_key = ? WHERE fact_key = ?", (same, key))
                self.db.execute("INSERT OR REPLACE INTO fact_alias VALUES (?, ?)", (key, same))
                merged += 1
        self._canon = None
        self._log("merge", 0, "merge_facts", {"merged": merged})
        return merged

    def add_procedure(self, run_id: str, goal_id: str, step: int, title: str, preconditions: list[str],
                      key_steps: list[str]) -> str:
        proc_id = f"P-{run_id[-6:]}-{goal_id}"  # unique across parallel runs, traceable to its source
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO procedures VALUES (?, ?, ?, ?)", (proc_id, title, json.dumps(
                preconditions, ensure_ascii=False), json.dumps(key_steps, ensure_ascii=False)))
        self._log(run_id, step, "procedure", {"proc_id": proc_id, "title": title,
                                               "preconditions": preconditions, "key_steps": key_steps})
        return proc_id

    def set_key_steps(self, proc_id: str, run_id: str, step: int, key_steps: list[str]) -> None:
        with self.db:
            self.db.execute("UPDATE procedures SET key_steps = ? WHERE proc_id = ?",
                            (json.dumps(key_steps, ensure_ascii=False), proc_id))
        self._log(run_id, step, "procedure_steps", {"proc_id": proc_id, "key_steps": key_steps})

    def set_title(self, proc_id: str, run_id: str, step: int, title: str) -> None:
        with self.db:
            self.db.execute("UPDATE procedures SET title = ? WHERE proc_id = ?", (title, proc_id))
        self._log(run_id, step, "procedure_title", {"proc_id": proc_id, "title": title})

    def add_proc_evidence(self, proc_id: str, run_id: str, goal_id: str, goal: str, step: int, *,
                          success: bool, steps: int) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO proc_evidence VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                            (proc_id, run_id, goal_id, goal, step, int(success), steps))
        self._log(run_id, step, "proc_evidence", {"proc_id": proc_id, "goal_id": goal_id,
                                                   "success": success, "steps": steps})

    def set_downstream(self, run_id: str, goal_ids: list[str], completed: bool) -> None:
        """The parent goal ended: did the procedures used under it lead anywhere (§5.8)? Set once:
        a "did not lift the block" (service ``_unreleased``) is not overwritten when the parent ends."""
        if goal_ids:
            with self.db:
                self.db.execute(f"UPDATE proc_evidence SET downstream = ? WHERE run_id = ? AND downstream IS NULL "
                                f"AND goal_id IN "
                                f"({','.join('?' * len(goal_ids))})", (int(completed), run_id, *goal_ids))

    def procedures(self) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT p.proc_id, p.title, p.preconditions, p.key_steps, COUNT(e.run_id), SUM(e.success), "
            "SUM(e.downstream IS NOT NULL), SUM(e.downstream), GROUP_CONCAT(CASE WHEN e.success THEN e.steps END), "
            "GROUP_CONCAT(e.goal, '\n') FROM procedures p JOIN proc_evidence e USING (proc_id) GROUP BY p.proc_id"
        ).fetchall()
        out = []
        for pid, title, pre, keys, tries, wins, used, led, steps, goals in rows:
            local, downstream = (wins + 1) / (tries + 2), ((led or 0) + 1) / (used + 2)
            costs = sorted(int(n) for n in (steps or "").split(",") if n)
            out.append({"id": pid, "title": title, "preconditions": json.loads(pre), "key_steps": json.loads(keys),
                        "tries": tries, "wins": wins, "median_steps": costs[len(costs) // 2] if costs else None,
                        "goals": goals or "", "confidence": round(local * downstream, 2)})
        return out

    # -- runs and leads (docs/memory-v1/exploration-plan.md A, C) -------------------------------
    def add_run(self, run_id: str, task_key: str, *, success: bool, steps: int, minutes: float | None,
                score: float | None) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?)",
                            (run_id, task_key, int(success), steps, minutes, score))
        self._log(run_id, steps, "run", {"task_key": task_key, "success": success, "steps": steps, "score": score})

    def runs_for(self, task_key: str) -> list[dict[str, Any]]:
        """Earlier runs of the same task, oldest first (run ids start with their start time)."""
        rows = self.db.execute("SELECT run_id, success, steps, minutes, score FROM runs WHERE task_key = ? "
                               "ORDER BY run_id", (task_key,)).fetchall()
        return [{"run_id": r, "success": bool(ok), "steps": n, "minutes": m, "score": sc} for r, ok, n, m, sc in rows]

    def run_goals(self, run_id: str) -> list[tuple[str, str, int]]:
        """(procedure id, title, steps) a run completed, in the order it completed them."""
        return self.db.execute(
            "SELECT proc_id, p.title, e.steps FROM proc_evidence e JOIN procedures p USING (proc_id) "
            "WHERE e.run_id = ? AND e.success ORDER BY e.step", (run_id,)).fetchall()

    def add_leads(self, run_id: str, leads: list[str]) -> None:
        """Things a run saw but left alone; a restatement counts the stored lead once more per run.

        Leads are reworded every run, so they group looser than facts (Z3 pentari at half the words:
        1782 leads → 976, the stuck point 「oaken chest 上锁…尚未找到开启方式」 noted in 22 runs).
        """
        known = [(row[0], row[1], _terms(row[0])) for row in self.db.execute("SELECT lead, run_id FROM leads")]
        with self.db:
            for lead in leads:
                words = _terms(lead)
                if not words:
                    continue
                same = next((k for k in known if sum((words & k[2]).values())
                             >= LEAD_SHARE * min(sum(words.values()), sum(k[2].values()))), None)
                if same is None:
                    self.db.execute("INSERT OR IGNORE INTO leads (lead, run_id, tried_by) VALUES (?, ?, NULL)",
                                    (lead, run_id))
                    known.append((lead, run_id, words))
                elif same[1] != run_id:
                    self.db.execute("UPDATE leads SET seen = seen + 1, run_id = ? WHERE lead = ?", (run_id, same[0]))
                    known[known.index(same)] = (same[0], run_id, same[2])
            # Z round 3 kept 1461 open leads per game; the one that mattered never surfaced.
            self.db.execute("DELETE FROM leads WHERE tried_by IS NULL AND lead NOT IN (SELECT lead FROM leads "
                            "WHERE tried_by IS NULL ORDER BY seen DESC, run_id DESC LIMIT ?)", (MAX_OPEN_LEADS,))

    def open_leads(self, k: int = 5) -> list[str]:
        """Leads no exploration was pointed at yet: noted by most runs first, then newest."""
        return [row[0] for row in self.db.execute(
            "SELECT lead FROM leads WHERE tried_by IS NULL ORDER BY seen DESC, run_id DESC LIMIT ?", (k,))]

    def mark_tried(self, run_id: str, leads: list[str]) -> None:
        with self.db:
            self.db.executemany("UPDATE leads SET tried_by = ? WHERE lead = ?", [(run_id, lead) for lead in leads])

    def related_leads(self, query: str, k: int = 2) -> list[str]:
        """Open leads sharing the most words with ``query``."""
        terms = _terms(query)
        scored = [(sum(min(n, _terms(lead)[t]) for t, n in terms.items()), lead) for (lead,) in self.db.execute(
            "SELECT lead FROM leads WHERE tried_by IS NULL")]
        return [lead for score, lead in sorted(scored, key=lambda x: -x[0]) if score][:k]

    def search_procedures(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        """Bag-of-bigrams ranking over title, steps and the goals each procedure served (§5.6 粗筛),
        weighted by how well the procedure worked: of two same-text matches the proven one wins."""
        terms = _terms(query)
        scored = []
        for proc in self.procedures():
            words = _terms(" ".join([proc["title"], *proc["key_steps"], proc["goals"]]))
            overlap = sum(min(n, words[t]) for t, n in terms.items() if t in words)
            if overlap:
                scored.append((overlap / math.sqrt(sum(words.values()) or 1) * (0.5 + proc["confidence"]), proc))
        return [proc for _, proc in sorted(scored, key=lambda item: -item[0])[:k]]

    # -- map -----------------------------------------------------------------------
    def room(self, room_id: str) -> dict[str, Any]:
        row = self.db.execute("SELECT title, descr, exits FROM rooms WHERE room_id = ?", (room_id,)).fetchone()
        return {"id": room_id, "title": row[0], "desc": row[1], "exits": json.loads(row[2])} if row else {}

    def graph(self, *, share: float = 0.6) -> dict[str, list[tuple[str, str]]]:
        """(room, direction) → room by majority vote across runs; reverse moves also vote."""
        if self._graph is not None:
            return self._graph
        exits = {rid: set(json.loads(e)) for rid, e in self.db.execute("SELECT room_id, exits FROM rooms")}
        votes: dict[tuple[str, str], Counter] = defaultdict(Counter)
        for a, d, b, n in self.db.execute("SELECT from_id, dir, to_id, SUM(count) FROM edges GROUP BY 1, 2, 3"):
            votes[(a, d)][b] += n
            back = OPPOSITE.get(d)
            if back and back in exits.get(b, ()):
                votes[(b, back)][a] += n
        graph: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for (a, d), counter in votes.items():
            # Identical road segments merge into one room: the way out is the best non-self target.
            counter.pop(a, None)
            if counter:
                b, n = counter.most_common(1)[0]
                if n >= share * sum(counter.values()):
                    graph[a].append((d, b))
        self._graph = dict(graph)
        return self._graph

    def find_rooms(self, name: str) -> list[str]:
        """Rooms titled ``name`` or holding an NPC called ``name``, most observed first."""
        rows = self.db.execute(
            "SELECT r.room_id, COALESCE(SUM(rr.count), 0) FROM rooms r LEFT JOIN room_runs rr USING (room_id) "
            "WHERE r.title = ? OR r.room_id IN (SELECT room_id FROM npcs WHERE name = ?) "
            "GROUP BY r.room_id ORDER BY 2 DESC", (name, name)).fetchall()
        return [row[0] for row in rows]

    def known_names(self) -> set[str]:
        """Route targets: NPC names and room titles that name one place (not 杂货铺 in every city)."""
        titles = {row[0] for row in self.db.execute(
            "SELECT title FROM rooms GROUP BY title HAVING COUNT(DISTINCT descr) = 1")}
        return titles | {row[0] for row in self.db.execute("SELECT DISTINCT name FROM npcs")}

    def titles_by_use(self) -> list[str]:
        """Every room title, the most observed first."""
        return [row[0] for row in self.db.execute(
            "SELECT r.title FROM rooms r LEFT JOIN room_runs rr USING (room_id) GROUP BY r.title "
            "ORDER BY COALESCE(SUM(rr.count), 0) DESC")]

    def route(self, start: str, goals: list[str]) -> list[tuple[str, str]] | None:
        """Shortest move list ``[(direction, room_id), ...]`` from ``start`` to any of ``goals``."""
        graph, targets = self.graph(), set(goals)
        seen: dict[str, tuple[str, str] | None] = {start: None}
        frontier = deque([start])
        while frontier:
            here = frontier.popleft()
            if here in targets:
                path = []
                while seen[here] is not None:
                    prev, d = seen[here]
                    path.append((d, here))
                    here = prev
                return path[::-1]
            for d, there in graph.get(here, ()):
                if there not in seen:
                    seen[there] = (here, d)
                    frontier.append(there)
        return None

    def describe_route(self, path: list[tuple[str, str]]) -> str:
        """Compress runs of one direction: ``west×3→关洛道`` means keep going until the exits change."""
        parts: list[list[Any]] = []
        for d, room_id in path:
            title = self.room(room_id).get("title", "?")
            if parts and parts[-1][0] == d and parts[-1][2] == title:
                parts[-1][1] += 1
            else:
                parts.append([d, 1, title])
        return " ".join(f"{d}{'×' + str(n) if n > 1 else ''}→{title}" for d, n, title in parts)

    # -- facts ---------------------------------------------------------------------
    def mark_shown(self, run_id: str, keys: list[str]) -> None:
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO fact_shown VALUES (?, ?)", [(k, run_id) for k in keys])

    def facts(self) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT f.fact_key, f.text, SUM(e.polarity > 0), SUM(e.polarity < 0), "
            "GROUP_CONCAT(CASE WHEN e.polarity > 0 THEN e.level END), "
            "MAX(CASE WHEN e.polarity > 0 THEN e.run_id END), MAX(CASE WHEN e.polarity < 0 THEN e.run_id END) FROM facts f "
            "JOIN fact_evidence e USING (fact_key) GROUP BY f.fact_key").fetchall()
        # Runs that were shown a fact after its latest support (run ids start with their start time).
        shown: dict[str, list[str]] = defaultdict(list)
        for key, run in self.db.execute("SELECT fact_key, run_id FROM fact_shown"):
            shown[key].append(run)
        out = []
        for key, text, support, refute, levels, last, refuted in rows:
            best = max((lv for lv in (levels or "").split(",") if lv), key=lambda lv: LEVELS.get(lv, 0),
                       default="imported")
            if refuted and refuted >= (last or ""):
                # Refuted after its last support: back to 待验证 however many runs once backed it
                # (s/(s+r) left a 10-run fact at 0.91 after the run that disproved it).
                best = "assumed"
            score = confidence(best, support, refute)
            if best == "assumed":  # a guess shown again and again without being confirmed fades
                misses = sum(run > (last or "") for run in shown.get(key, ()))
                score = round(score * ASSUMED_DECAY ** max(0, misses - DECAY_AFTER_RUNS + 1), 2)
            out.append({"key": key, "text": text, "level": best, "support": support, "refute": refute,
                        "confidence": score})
        return out

    def stats(self, run_id: str) -> dict[str, int]:
        """For the /memory page: store size and what this run was shown, then refuted (§9 risk)."""
        one = lambda sql, *args: self.db.execute(sql, args).fetchone()[0]  # noqa: E731
        return {
            "facts": one("SELECT COUNT(*) FROM facts"), "rooms": one("SELECT COUNT(*) FROM rooms"),
            "procedures": one("SELECT COUNT(*) FROM procedures"),
            "shown": one("SELECT COUNT(*) FROM fact_shown WHERE run_id = ?", run_id),
            "shown_then_refuted": one("SELECT COUNT(*) FROM fact_shown s JOIN fact_evidence e USING (fact_key, run_id) "
                                      "WHERE s.run_id = ? AND e.polarity < 0", run_id),
            "facts_added": one("SELECT COUNT(DISTINCT fact_key) FROM fact_evidence WHERE run_id = ?", run_id),
            "procedure_evidence": one("SELECT COUNT(*) FROM proc_evidence WHERE run_id = ?", run_id),
        }

    def idf(self, facts: list[dict[str, Any]]) -> dict[str, float]:
        """Rare words weigh more: the server address or 账号 are in hundreds of facts, 平一指 in few.

        ponytail: computed once per store; new facts of this run shift it little.
        """
        if self._idf is None:
            df: Counter = Counter()
            for fact in facts:
                df.update(set(_terms(fact["text"])))
            self._idf = {t: math.log(1 + len(facts) / n) for t, n in df.items()}
        return self._idf

    def search_facts(self, query: str, k: int = 12, *, guesses: bool = False) -> list[dict[str, Any]]:
        """Confirmed facts by relevance × confidence; with ``guesses``, only unconfirmed ones, by
        relevance alone. Mixed in one ranking, a guess's 0.4 kept it out of sight (run a8b23a:
        「长安城内没有铁匠铺」ranked 37th while the focus was finding a smithy in 长安)."""
        # The store is per server already: its address in the task says nothing about relevance.
        terms = _terms(_ADDRESS.sub("", query))
        visible = [f for f in self.facts() if f["confidence"] >= HIDE_BELOW and not run_local(f["text"]) and not self.map_text(f["text"]) and not echo_text(f["text"])]
        idf = self.idf(visible)
        scored = []
        for fact in visible:
            if (fact["level"] not in SURE_LEVELS) != guesses:
                continue
            words = _terms(fact["text"])
            overlap = sum(min(n, words[t]) * idf.get(t, 1.0) for t, n in terms.items() if t in words)
            if overlap:
                weight = 1.0 if guesses else fact["confidence"]
                scored.append((overlap / math.sqrt(sum(words.values()) or 1) * weight, fact))
        picked: list[tuple[dict[str, Any], Counter]] = []
        for _, fact in sorted(scored, key=lambda item: -item[0]):
            words = _terms(fact["text"])
            # Runs word the same fact differently; show one of each near-duplicate group.
            if any(sum((words & seen).values()) >= 0.5 * min(sum(words.values()), sum(seen.values()))
                   for _, seen in picked):
                continue
            picked.append((fact, words))
            if len(picked) >= k:
                break
        return [fact for fact, _ in picked]
