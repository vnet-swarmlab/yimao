"""Transactional evolution control documents and candidate ledger.

SQLite is authoritative after import. JSON files are atomic compatibility exports;
readers recover them from committed state after an interrupted filesystem export.
Bundle files remain immutable and are never rewritten by this store.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile

_ACTIVE: ContextVar[dict] = ContextVar("evolution_transactions", default={})


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def transaction(data_dir):
    root = str(Path(data_dir).resolve())
    active = _ACTIVE.get()
    if root in active:
        yield active[root]
        return
    path = Path(root) / "evolver" / "control.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS documents (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS exports (path TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    db.execute("BEGIN IMMEDIATE")
    token = _ACTIVE.set({**active, root: db})
    try:
        yield db
        db.commit()
        _flush_exports(db)
    except BaseException:
        db.rollback()
        raise
    finally:
        _ACTIVE.reset(token)
        db.close()


def serialized(fn):
    @wraps(fn)
    def wrapped(data_dir, *args, **kwargs):
        with transaction(data_dir):
            return fn(data_dir, *args, **kwargs)
    return wrapped


def read_document(data_dir, key: str, *, legacy: Path | None = None):
    root = str(Path(data_dir).resolve())
    db = _ACTIVE.get().get(root)
    path = Path(root) / "evolver" / "control.sqlite3"
    if db is not None:
        row = db.execute("SELECT payload FROM documents WHERE key=?", (key,)).fetchone()
        if row:
            return json.loads(row[0])
    elif path.exists():
        with closing(sqlite3.connect(path)) as reader:
            has_exports = reader.execute("SELECT 1 FROM sqlite_master WHERE name='exports'").fetchone()
            if has_exports and reader.execute("SELECT 1 FROM exports LIMIT 1").fetchone():
                _flush_exports(reader)
            row = reader.execute("SELECT payload FROM documents WHERE key=?", (key,)).fetchone()
            if row:
                return json.loads(row[0])
    if legacy is not None and legacy.exists():
        payload = json.loads(legacy.read_text(encoding="utf-8"))
        write_document(data_dir, key, payload)
        return payload
    return None


def write_document(data_dir, key: str, payload: object, *, export: Path | None = None):
    with transaction(data_dir) as db:
        db.execute("INSERT INTO documents VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET payload=excluded.payload",
                   (key, json.dumps(payload, ensure_ascii=False)))
        if export is not None:
            db.execute("INSERT INTO exports VALUES (?, ?) ON CONFLICT(path) DO UPDATE SET payload=excluded.payload",
                       (str(export.resolve()), json.dumps(payload, ensure_ascii=False)))


@serialized
def candidate_record(data_dir, key: str, payload: dict):
    previous = read_document(data_dir, "candidate:" + key) or {}
    write_document(data_dir, "candidate:" + key, {**previous, **payload})


def _flush_exports(db):
    """Recoverable outbox: files only reflect committed control transactions."""
    db.execute("BEGIN IMMEDIATE")
    try:
        for path, encoded in db.execute("SELECT path, payload FROM exports").fetchall():
            atomic_json(Path(path), json.loads(encoded))
        db.execute("DELETE FROM exports")
        db.commit()
    except BaseException:
        db.rollback()
        raise


_WRITERS: ContextVar[frozenset] = ContextVar("evolution_writers", default=frozenset())


def exclusive_writer(data_index=0):
    """One generator/cycle per data root; never hold a database lock over LLM work."""
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            from sn_agent.utils.file_lock import lock_file, unlock_file

            root = str(Path(kwargs.get("data_dir", args[data_index] if len(args) > data_index else ".")).resolve())
            if root in _WRITERS.get():
                return fn(*args, **kwargs)
            lock = Path(root) / "evolver" / "writer.lock"
            lock.parent.mkdir(parents=True, exist_ok=True)
            with lock.open("a", encoding="utf-8") as stream:
                try:
                    lock_file(stream, shared=False, blocking=False)
                except BlockingIOError as exc:
                    raise RuntimeError("Another evolution writer is active; retry later") from exc
                token = _WRITERS.set(_WRITERS.get() | {root})
                try:
                    return fn(*args, **kwargs)
                finally:
                    _WRITERS.reset(token)
                    unlock_file(stream)
        return wrapped
    return decorate
