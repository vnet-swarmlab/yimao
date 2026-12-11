"""Ephemeral Goal stream previews shared with the in-process dashboard.

Only active requests are retained. No reasoning text is written to disk or
included in the context sent to either agent.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from sn_agent.runtime.trace import utc_now_iso
from sn_agent.utils.redaction import redact_tree

_LOCK = threading.Lock()
_ACTIVE: dict[str, dict[str, "LiveGoalThinking"]] = {}
_MAX_PREVIEW_CHARS = 24_000


class LiveGoalThinking:
    def __init__(self, run_dir: Path, context: dict[str, Any], *, attempt: int):
        self.key = str(run_dir.resolve())
        self.started = time.monotonic()
        self.data = {
            "id": uuid4().hex, "report_id": context.get("report_id"),
            "goal_id": context.get("goal_id"), "phase": context.get("phase"),
            "step": context.get("step"), "attempt": attempt,
            "started_at": utc_now_iso(), "status": "waiting",
            "text": "", "reasoning_chars": 0, "truncated": False,
        }
        with _LOCK:
            _ACTIVE.setdefault(self.key, {})[self.data["id"]] = self

    async def on_reasoning(self, text: str) -> None:
        if not isinstance(text, str) or not text:
            return
        with _LOCK:
            self.data["status"] = "thinking"
            self.data["reasoning_chars"] += len(text)
            self.data["text"] = (self.data["text"] + text)[-_MAX_PREVIEW_CHARS:]
            self.data["truncated"] = self.data["reasoning_chars"] > _MAX_PREVIEW_CHARS

    async def on_content(self, text: str) -> None:
        if text:
            with _LOCK:
                self.data["status"] = "responding"

    async def on_retry(self, _event: dict[str, Any]) -> None:
        # A new transport attempt must not concatenate a failed draft with the
        # next attempt. The provider's retry mechanism remains authoritative.
        with _LOCK:
            self.data.update(status="retrying", text="", reasoning_chars=0, truncated=False)

    def close(self) -> None:
        with _LOCK:
            requests = _ACTIVE.get(self.key)
            if requests is not None:
                requests.pop(self.data["id"], None)
                if not requests:
                    _ACTIVE.pop(self.key, None)


def live_goal_thinking(run_dir: Path) -> list[dict[str, Any]]:
    with _LOCK:
        snapshots = [
            {**trace.data, "elapsed_seconds": round(time.monotonic() - trace.started, 1)}
            for trace in _ACTIVE.get(str(run_dir.resolve()), {}).values()
        ]
    # Redact the assembled preview, including credentials split across deltas.
    return redact_tree(snapshots)
