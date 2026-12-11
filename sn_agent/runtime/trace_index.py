"""Rebuildable, incremental offsets and observation search over append-only traces."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class TraceIndex:
    """Derived data only: history.jsonl remains authoritative.

    A partial final line is retried after the writer finishes it. Replacement,
    truncation and same-size rewrites invalidate the index. No model context or
    working-memory text is indexed as an environment observation.
    """

    def __init__(self, history: Path):
        self.history = history
        self.path = history.with_name("trace_index.sqlite3")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY, value TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS steps (step INTEGER PRIMARY KEY, "
                       "offset INTEGER, length INTEGER, line INTEGER, observation TEXT)")
            self._sync(db)
            yield db
            db.commit()
        finally:
            db.close()

    def _sync(self, db):
        stat = self.history.stat()
        identity = [stat.st_dev, stat.st_ino]
        row = db.execute("SELECT value FROM meta WHERE id=1").fetchone()
        old = json.loads(row[0]) if row else {}
        reset = (old.get("version") != 2 or old.get("identity") != identity or stat.st_size < old.get("size", 0)
                 or (stat.st_size == old.get("size") and stat.st_mtime_ns != old.get("mtime")))
        if reset:
            db.execute("DELETE FROM steps")
            old = {}
        offset = old.get("offset", 0)
        line_number = old.get("line", 0)
        with self.history.open("rb") as stream:
            stream.seek(offset)
            while True:
                start = stream.tell()
                raw = stream.readline()
                if not raw or not raw.endswith(b"\n"):
                    break
                line_number += 1
                offset = stream.tell()
                try:
                    item = json.loads(raw)
                    number = int(item.get("step", 0))
                    from sn_agent.runtime.evidence_verifier import CONTROL_TOOLS, observation_events
                    from sn_agent.runtime.trace import AgentStep

                    observation = "\n".join(
                        str(event.get("observation") or "")
                        for event in observation_events(AgentStep.from_json(raw))
                        if event.get("name") not in CONTROL_TOOLS
                    )
                except (ValueError, TypeError, AttributeError):
                    continue
                db.execute("INSERT OR REPLACE INTO steps VALUES (?, ?, ?, ?, ?)",
                           (number, start, len(raw), line_number, observation))
        db.execute("INSERT OR REPLACE INTO meta VALUES (1, ?)", (json.dumps({
            "version": 2, "identity": identity, "size": stat.st_size, "mtime": stat.st_mtime_ns,
            "offset": offset, "line": line_number,
        }),))

    def read(self, number: int) -> str | None:
        if not self.history.exists():
            return None
        with self.connect() as db:
            row = db.execute("SELECT offset, length FROM steps WHERE step=?", (number,)).fetchone()
        if row is None:
            return None
        with self.history.open("rb") as stream:
            stream.seek(row[0])
            return stream.read(row[1]).decode("utf-8")

    def line_number(self, number: int) -> int | None:
        if not self.history.exists():
            return None
        with self.connect() as db:
            row = db.execute("SELECT line FROM steps WHERE step=?", (number,)).fetchone()
            return row[0] if row else None

    def numbers(self, limit: int | None = None) -> list[int]:
        if not self.history.exists():
            return []
        with self.connect() as db:
            sql = "SELECT step FROM steps ORDER BY offset DESC"
            rows = db.execute(sql + (" LIMIT ?" if limit is not None else ""),
                              (limit,) if limit is not None else ()).fetchall()
        return [row[0] for row in reversed(rows)]

    def max_number(self) -> int:
        if not self.history.exists():
            return 0
        with self.connect() as db:
            return db.execute("SELECT coalesce(max(step), 0) FROM steps").fetchone()[0]

    def search(self, terms: tuple[str, ...], *, limit: int = 32):
        if not terms or not self.history.exists():
            return []
        with self.connect() as db:
            # instr treats %, _ and backslashes literally, unlike SQL LIKE.
            scores = " + ".join("(instr(lower(observation), ?) > 0)" for _ in terms)
            return db.execute(
                f"SELECT step, line, observation, ({scores}) AS score FROM steps "
                "WHERE score > 0 ORDER BY score DESC, step DESC LIMIT ?",
                (*[term.casefold() for term in terms], limit),
            ).fetchall()
