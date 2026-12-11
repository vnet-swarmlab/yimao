"""Compiled context result contract."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from sn_agent.runtime.context_item import ContextItem
from sn_agent.utils.helpers import estimate_prompt_tokens

COMPILED_CONTEXT_SCHEMA_VERSION = "2.1"


def messages_hash(messages: list[dict[str, Any]]) -> str:
    encoded = json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ContextBuildError(RuntimeError):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True, slots=True)
class CompiledContext:
    messages: list[dict[str, Any]]
    items: list[ContextItem]
    compiler_id: str
    # Exact Tool Schema view that must accompany ``messages`` to the provider.
    # ``None`` means the compiler did not govern tools; an empty list is an
    # intentional no-tools decision and must not fall back to the registry.
    tools: list[dict[str, Any]] | None = None
    boundary_id: str | None = None
    pre_tokens: int | None = None
    post_tokens: int | None = None
    hard_input_limit: int | None = None
    strategy_versions: tuple[str, ...] = ()
    invariant_report: dict[str, Any] | None = None
    requires_cache_reset: bool = False
    schema_version: str = COMPILED_CONTEXT_SCHEMA_VERSION

    @property
    def content_hash(self) -> str:
        return messages_hash(self.messages)

    @property
    def estimated_tokens(self) -> int:
        return estimate_prompt_tokens(self.messages)
