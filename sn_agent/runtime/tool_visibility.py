"""Run-local schema leases. Registration and execution permissions are unchanged."""
from __future__ import annotations

import json
from pathlib import Path

from sn_agent.utils.atomic_file import atomic_write_text, exclusive_file_lock


def visibility_state(path, *, epoch, step, ttl=32, activate=(), source="search", used=None,
                     persist=True):
    """Merge events under a file lock; old lists migrate once, including on resume.

    Steps are recorder decision numbers, never build counts. Replaying an old
    receipt cannot renew a lease: last_used_step only advances to that receipt.
    Shadow callers evaluate a copy and never write the live state.
    """
    path = Path(path)
    epoch, step = max(1, int(epoch)), max(0, int(step))

    def merge():
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(state, dict) or int(state.get("task_epoch", 0)) != epoch:
                state = {}
        except (OSError, ValueError, TypeError):
            state = {}
        if state.get("version") != 2:
            state = {"version": 2, "task_epoch": epoch, "tools": {
                str(name): {"source": "legacy", "activated_step": step, "last_used_step": 0}
                for name in state.get("activated", [])}, "migrated_at_step": step}
        entries = state.setdefault("tools", {})
        for name in activate:
            old = entries.get(name, {})
            entries[name] = {**old, "source": source, "activated_step": step,
                             "last_used_step": old.get("last_used_step", 0)}
        for name, used_step in (used or {}).items():
            if name in entries:
                entries[name]["last_used_step"] = max(entries[name].get("last_used_step", 0),
                                                     min(step, int(used_step)))
        active = {name for name, event in entries.items()
                  if step - max(event["activated_step"], event.get("last_used_step", 0)) <= ttl}
        state["activated"] = sorted(active)  # compatibility for existing readers
        return state

    if not persist:
        return merge()
    with exclusive_file_lock(path.with_suffix(".lock")):
        state = merge()
        atomic_write_text(path, json.dumps(state, ensure_ascii=False, sort_keys=True))
        return state
