"""Places and moves an environment reports itself (stage 2 J).

An adapter that puts ``"location": "<place>"`` in its tool receipts (Z-machine does) gets rooms and
the moves between them: the command that took the player from one reported place to another is an
edge. ponytail: edges only one way, as walked; an adapter listing exits would add the way back.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

PLACE = re.compile(r'"location"\s*:\s*"([^"]+)"')


def _command(action: Any) -> str:
    """The first string argument of the step's first tool call: the command sent to the environment."""
    try:
        calls = json.loads(action) if isinstance(action, str) else action
    except ValueError:
        return ""
    for call in calls if isinstance(calls, list) else []:
        for value in (call.get("arguments") or {}).values() if isinstance(call, dict) else ():
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
    return ""


class ReportedPlaces:
    def __init__(self) -> None:
        self.last_room: dict[str, Any] | None = None

    def feed(self, action: Any, receipt: Any, step: int) -> list[tuple]:
        places = PLACE.findall(str(receipt or ""))
        if not places:
            return []
        title = places[-1]
        room = {"id": hashlib.sha1(f"reported|{title}".encode()).hexdigest()[:12], "title": title,
                "desc": "", "exits": [], "npcs": []}
        out: list[tuple] = [("room", room)]
        prev, command = self.last_room, _command(action)
        if prev is not None and prev["id"] != room["id"] and command:
            out.append(("edge", prev["id"], command, room["id"]))
        self.last_room = room
        return out
