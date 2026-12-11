"""上下文回读工具。

焦点视图编译器会把超大工具结果外置为 ``resource_id``，并把工作集之外的旧回合
只留成档案索引行（``step:N``）。本工具按行分页回读这两类原文：只读，不越出当前
run 的资源目录与 ``history.jsonl``。
"""

from __future__ import annotations

import hashlib
from typing import Any

from sn_agent.runtime.context_resource import ResourceStore
from sn_agent.runtime.ledger.refs import HistoryIndex, ref_step
from sn_agent.tools.base import Tool, tool_parameters

# 单次回读的行数上限：与工具结果预算同量级，避免刚取回就又被外置一次。
_DEFAULT_LIMIT = 400
_MAX_LIMIT = 2000


@tool_parameters({
    "type": "object",
    "properties": {
        "resource_id": {
            "type": "string",
            "description": (
                "Either a resource id from an externalized context message "
                "(e.g. 'sha256:ab12...', with or without a 'res:' prefix), or a step "
                "reference such as 'step:12' to read that step's action and full "
                "environment response. Copy it verbatim."
            ),
            "minLength": 1,
        },
        "offset": {
            "type": "integer",
            "description": "1-based line number to start from (default 1).",
            "minimum": 1,
        },
        "limit": {
            "type": "integer",
            "description": f"Maximum lines to return (default {_DEFAULT_LIMIT}, max {_MAX_LIMIT}).",
            "minimum": 1,
            "maximum": _MAX_LIMIT,
        },
    },
    "required": ["resource_id"],
    "additionalProperties": False,
})
class ContextResourceReadTool(Tool):
    """按行回读被外置的上下文正文。"""

    def __init__(self, resources: ResourceStore, *, history: HistoryIndex | None = None) -> None:
        self._resources = resources
        self._history = history
        self._read_ranges: dict[tuple[str, str], list[tuple[int, int]]] = {}

    @property
    def name(self) -> str:
        return "context_resource_read"

    @property
    def description(self) -> str:
        return (
            "Read the full text behind a resource_id shown in an externalized context "
            "message. Returns numbered lines so you can cite exact positions, and "
            "supports offset/limit paging for large resources."
        )

    @property
    def read_only(self) -> bool:
        return True

    async def execute(
        self,
        resource_id: str,
        offset: int = 1,
        limit: int | None = None,
        **_: Any,
    ) -> str:
        identifier = str(resource_id or "").strip()
        if not identifier:
            return "Error: resource_id is required."
        identifier = identifier.removeprefix("res:")
        try:
            step = ref_step(identifier)
            if step is not None:
                row = self._history.get(step) if self._history is not None else None
                if row is None:
                    raise KeyError(identifier)
                text = (f"step {step}\naction: {row.get('action', '')}\n\n"
                        f"environment_response:\n{row.get('environment_response', '')}")
            else:
                text = self._resources.get_text(identifier)
        except (FileNotFoundError, KeyError):
            return (
                f"Error: context resource not found: {identifier}. "
                "Use the exact resource_id printed in the externalized message."
            )
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            return f"Error: cannot read context resource {identifier}: {exc}"

        lines = text.splitlines()
        total = len(lines)
        start = max(1, int(offset)) - 1
        if start >= total:
            return (
                f"[context resource {identifier}] {total} line(s) total; "
                f"offset {start + 1} is past the end."
            )
        count = _DEFAULT_LIMIT if limit is None else max(1, min(int(limit), _MAX_LIMIT))
        window = lines[start : start + count]
        # 带行号返回：模型回引证据时可以指到具体位置，而不是复述一段无锚点的文本。
        body = "\n".join(f"{start + index + 1}\t{line}" for index, line in enumerate(window))
        end = start + len(window)
        key = (identifier, hashlib.sha256(text.encode()).hexdigest())
        ranges = self._read_ranges.get(key, [])
        repeated = any(left <= start and right >= end for left, right in ranges)
        merged = []
        for left, right in sorted(ranges + [(start, end)]):
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], right))
            else:
                merged.append((left, right))
        self._read_ranges[key] = merged
        header = f"[context resource {identifier}] lines {start + 1}-{end} of {total}"
        header += "\n[Archived source view; reading it is not a new observation.]"
        if repeated:
            header += "\n[Repeated read: same source version and covered range; no new source information. If prior text is absent from current context, use the full body below.]"
        footer = (
            f"\n[... {total - end} more line(s); continue with offset={end + 1}]"
            if end < total
            else ""
        )
        return f"{header}\n{body}{footer}"
