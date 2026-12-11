"""Content-addressed resources used by the bounded context engine."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sn_agent.runtime.trace import utc_now_iso


@dataclass(frozen=True, slots=True)
class ResourceRef:
    resource_id: str
    uri: str
    media_type: str
    byte_size: int
    content_hash: str
    retention_class: str
    created_by_event_id: str | None
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResourceStore:
    """Immutable filesystem blob store keyed by SHA-256.

    Boundary-referenced resources are deliberately not subject to the legacy
    tool-result cache cleanup policy. The run archive owns their lifetime.
    """

    def __init__(self, run_dir: str | Path) -> None:
        self.root = Path(run_dir) / "context_resources"
        self.index_path = self.root / "index.jsonl"

    @staticmethod
    def _digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def put_bytes(
        self,
        data: bytes,
        *,
        media_type: str = "application/octet-stream",
        retention_class: str = "run_archive",
        created_by_event_id: str | None = None,
    ) -> ResourceRef:
        digest = self._digest(data)
        resource_id = f"sha256:{digest}"
        suffix = ".json" if media_type == "application/json" else ".blob"
        path = self.root / "objects" / f"{digest}{suffix}"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(data)
            temporary.replace(path)
            ref = ResourceRef(
                resource_id=resource_id,
                uri=str(path),
                media_type=media_type,
                byte_size=len(data),
                content_hash=digest,
                retention_class=retention_class,
                created_by_event_id=created_by_event_id,
                created_at=utc_now_iso(),
            )
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            with self.index_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(ref.to_dict(), ensure_ascii=False) + "\n")
            return ref
        return ResourceRef(
            resource_id=resource_id,
            uri=str(path),
            media_type=media_type,
            byte_size=len(data),
            content_hash=digest,
            retention_class=retention_class,
            created_by_event_id=created_by_event_id,
            created_at=utc_now_iso(),
        )

    def put_text(
        self,
        text: str,
        *,
        media_type: str = "text/plain",
        retention_class: str = "run_archive",
        created_by_event_id: str | None = None,
    ) -> ResourceRef:
        return self.put_bytes(
            text.encode("utf-8"),
            media_type=media_type,
            retention_class=retention_class,
            created_by_event_id=created_by_event_id,
        )

    def put_json(
        self,
        value: Any,
        *,
        retention_class: str = "run_archive",
        created_by_event_id: str | None = None,
    ) -> ResourceRef:
        data = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        return self.put_bytes(
            data,
            media_type="application/json",
            retention_class=retention_class,
            created_by_event_id=created_by_event_id,
        )

    def _path_for(self, resource_id: str) -> Path | None:
        digest = resource_id.removeprefix("sha256:")
        for suffix in (".json", ".blob"):
            path = self.root / "objects" / f"{digest}{suffix}"
            if path.exists():
                return path
        return None

    def get_bytes(self, resource_id: str) -> bytes:
        path = self._path_for(resource_id)
        if path is None:
            raise FileNotFoundError(f"context resource not found: {resource_id}")
        data = path.read_bytes()
        expected = resource_id.removeprefix("sha256:")
        if self._digest(data) != expected:
            raise ValueError(f"context resource integrity check failed: {resource_id}")
        return data

    def get_text(self, resource_id: str) -> str:
        return self.get_bytes(resource_id).decode("utf-8")

    def get_json(self, resource_id: str) -> Any:
        return json.loads(self.get_text(resource_id))

    def exists(self, resource_id: str) -> bool:
        return self._path_for(resource_id) is not None
