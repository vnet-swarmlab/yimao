"""Generic structured fact state derived from tool results."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sn_agent.utils.redaction import redact_tree

_MAX_FACTS = 300
_MAX_DEPTH = 5
_MAX_LIST_ITEMS = 12
_MAX_TEXT = 500


@dataclass(slots=True)
class RuntimeFact:
    path: str
    value: Any
    updated_at: int
    source_tool: str = ""
    evidence_refs: tuple[str, ...] = ()


class RuntimeFactStore:
    """Persist a generic current-state projection of structured tool output.

    The store deliberately avoids domain-specific interpretation. It keeps
    objective scalar leaves by their JSON path so control components can read
    the same structured state instead of each re-parsing recent text.
    """

    def __init__(self, state_path: str | Path | None = None) -> None:
        self._facts: dict[str, RuntimeFact] = {}
        self._sequence = 0
        self._state_path: Path | None = None
        if state_path is not None:
            self.set_state_path(state_path, load=True)

    def set_state_path(self, path: str | Path | None, *, load: bool = False) -> None:
        self._state_path = Path(path) if path is not None else None
        if not load or self._state_path is None or not self._state_path.is_file():
            return
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            return
        facts = payload.get("facts", {}) if isinstance(payload, dict) else {}
        if not isinstance(facts, dict):
            return
        for path_key, item in facts.items():
            if not isinstance(item, dict):
                continue
            path_text = str(path_key or "").strip()
            if not path_text:
                continue
            updated_at = int(item.get("updated_at", 0) or 0)
            self._facts[path_text] = RuntimeFact(
                path=path_text,
                value=item.get("value"),
                updated_at=updated_at,
                source_tool=str(item.get("source_tool") or ""),
                evidence_refs=tuple(item.get("evidence_refs") or ()),
            )
            self._sequence = max(self._sequence, updated_at)

    def observe(self, value: Any, *, persist: bool = True, source_tool: str = "") -> None:
        payload = self._decode(value)
        leaves = self._extract(payload)
        if not leaves:
            return
        self._sequence += 1
        refs = tuple(str(ref) for ref in payload.get("evidence_refs", ())) if isinstance(payload, dict) else ()
        for path, leaf in leaves.items():
            self._facts[path] = RuntimeFact(path=path, value=leaf, updated_at=self._sequence,
                                            source_tool=source_tool, evidence_refs=refs)
        if len(self._facts) > _MAX_FACTS:
            ordered = sorted(self._facts.values(), key=lambda item: item.updated_at)
            for item in ordered[: len(self._facts) - _MAX_FACTS]:
                self._facts.pop(item.path, None)
        if persist:
            self._persist()

    def snapshot(self, *, limit: int = 80) -> dict[str, Any]:
        ordered = sorted(self._facts.values(), key=lambda item: item.updated_at, reverse=True)
        facts = {
            item.path: {"value": item.value, "updated_at": item.updated_at,
                        "source_tool": item.source_tool, "evidence_refs": list(item.evidence_refs)}
            for item in ordered[:limit]
        }
        return {"sequence": self._sequence, "facts": facts}

    def compact(self, *, limit: int = 80) -> dict[str, Any]:
        ordered = sorted(self._facts.values(), key=lambda item: item.updated_at, reverse=True)
        return {item.path: item.value for item in ordered[:limit]}

    def _persist(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(redact_tree(self.snapshot(limit=_MAX_FACTS)), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self._state_path)

    @staticmethod
    def _decode(value: Any) -> Any:
        if isinstance(value, (dict, list)):
            return value
        if not isinstance(value, str):
            return None
        text = value.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    def _extract(self, value: Any) -> dict[str, Any]:
        leaves: dict[str, Any] = {}
        self._walk(value, "", leaves, depth=0)
        return leaves

    def _walk(self, value: Any, path: str, leaves: dict[str, Any], *, depth: int) -> None:
        if depth > _MAX_DEPTH:
            return
        if isinstance(value, dict):
            for key, child in value.items():
                key_text = str(key or "").strip()
                if not key_text:
                    continue
                next_path = f"{path}.{key_text}" if path else key_text
                self._walk(child, next_path, leaves, depth=depth + 1)
            return
        if isinstance(value, list):
            compact = self._compact_list(value)
            if compact is not None and path:
                leaves[path] = compact
            for index, child in enumerate(value[:_MAX_LIST_ITEMS]):
                if isinstance(child, dict):
                    item_path = f"{path}[{index}]" if path else f"[{index}]"
                    self._walk(child, item_path, leaves, depth=depth + 1)
            return
        if path and isinstance(value, (str, int, float, bool)) and value is not None:
            leaves[path] = self._normalize_scalar(value)

    @staticmethod
    def _normalize_scalar(value: str | int | float | bool) -> str | int | float | bool:
        if isinstance(value, str):
            return value.strip()[:_MAX_TEXT]
        return value

    @staticmethod
    def _compact_list(value: list[Any]) -> list[Any] | None:
        if not value:
            return []
        if len(value) > _MAX_LIST_ITEMS:
            return None
        if all(isinstance(item, (str, int, float, bool)) or item is None for item in value):
            return [
                item.strip()[:_MAX_TEXT] if isinstance(item, str) else item
                for item in value
            ]
        return None
