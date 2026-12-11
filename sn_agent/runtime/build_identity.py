"""Compact reproducibility metadata; no configuration values are persisted."""

import hashlib
import json
from pathlib import Path

from sn_agent.runtime.rust_host import host_binary
from sn_agent.utils.redaction import redact_tree


def native_host_digest() -> str:
    with host_binary().open("rb") as binary:
        return hashlib.file_digest(binary, "sha256").hexdigest()


def build_identity(config, tool_definitions, *, host_digest: str | None = None):
    source = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(p for p in source.rglob("*")
                       if p.is_file() and p.suffix in {".py", ".md", ".j2", ".jinja", ".json", ".yaml", ".yml"}):
        digest.update(str(path.relative_to(source)).encode())
        digest.update(path.read_bytes())

    host_digest = host_digest or native_host_digest()
    digest.update(host_digest.encode("ascii"))

    def fingerprint(value):
        return hashlib.sha256(json.dumps(redact_tree(value), sort_keys=True,
                                         ensure_ascii=False, default=str).encode()).hexdigest()

    return {"code_fingerprint": digest.hexdigest(),
            "rust_host_sha256": host_digest,
            "config_fingerprint": fingerprint(config.model_dump(mode="json")),
            "tool_schema_fingerprint": fingerprint(tool_definitions),
            "evidence_protocol_version": 2}
