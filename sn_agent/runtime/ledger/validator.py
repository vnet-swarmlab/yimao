"""Write permission and evidence checks for ledger operations (PRD §5.6.4, V-1…V-9)."""

from __future__ import annotations

import re
from typing import Any

from sn_agent.runtime.ledger.refs import RefResolver, parse_ref

# Which writer may issue which operation (D-5).
WRITERS: dict[str, frozenset[str]] = {
    "append_anchor": frozenset({"user"}),
    "add_interpretation": frozenset({"goal"}),
    "retire_interpretation": frozenset({"goal"}),
    "set_focus_notes": frozenset({"goal"}),
    "add_fact": frozenset({"program", "curator"}),
    "update_fact": frozenset({"curator"}),
    "invalidate_fact": frozenset({"program", "curator"}),
    "add_question": frozenset({"curator"}),
    "resolve_question": frozenset({"curator"}),
    "drop_question": frozenset({"curator"}),
    "upsert_failure": frozenset({"program"}),
    "describe_failure": frozenset({"curator"}),
    "set_reading": frozenset({"program"}),
    "register_memory_query": frozenset({"program"}),
    "set_curation": frozenset({"program"}),
}

_PLACEHOLDER = re.compile(r"^\$(\d+)$")
_TEXT_FIELDS = {
    "add_interpretation": ("text",),
    "add_fact": ("text",),
    "update_fact": ("text",),
    "invalidate_fact": ("reason",),
    "add_question": ("text",),
    "resolve_question": ("resolution",),
    "drop_question": ("reason",),
    "upsert_failure": ("summary",),
    "describe_failure": ("description",),
}


class Rejected(ValueError):
    def __init__(self, rule: str, reason: str) -> None:
        super().__init__(reason)
        self.rule, self.reason = rule, reason


def _find(state: dict[str, Any], section: str, item_id: Any) -> dict[str, Any] | None:
    return next((item for item in state[section] if item["id"] == item_id), None)


def _substitute(value: Any, batch_ids: list[str]) -> Any:
    """Replace ``$n`` with the id created by the n-th new entry of this batch (R-27)."""
    if isinstance(value, list):
        return [_substitute(item, batch_ids) for item in value]
    if isinstance(value, str):
        match = _PLACEHOLDER.match(value)
        if match:
            index = int(match.group(1)) - 1
            if not 0 <= index < len(batch_ids):
                raise Rejected("V-3", f"placeholder {value} does not name an entry created earlier in this batch")
            return batch_ids[index]
    return value


def _normalize_ref(ref: Any) -> list[str]:
    """Accept ``U3``/``user:U3`` for ``user:3`` and a range ``step:5-8`` as its two ends (learn4: 22 rejected)."""
    text = str(ref or "").strip()
    if match := re.fullmatch(r"(?:user:)?U(\d+)", text):
        return [f"user:{match.group(1)}"]
    if match := re.fullmatch(r"step:(\d+)\s*[-~–]\s*(\d+)", text):
        return [f"step:{match.group(1)}", f"step:{match.group(2)}"]
    return [text]


def validate(
    state: dict[str, Any],
    *,
    writer: str,
    op: str,
    args: dict[str, Any],
    step: int,
    resolver: RefResolver,
    batch_ids: list[str],
    goal_ids: set[str] | None,
    fact_max_chars: int,
) -> tuple[dict[str, Any], list[str]]:
    """Return normalized args and notes, or raise :class:`Rejected`."""
    if op not in WRITERS:
        raise Rejected("V-1", f"unknown operation {op!r}")
    if writer not in WRITERS[op]:
        raise Rejected("V-1", f"writer {writer!r} may not {op}")
    args = {key: _substitute(value, batch_ids) for key, value in dict(args or {}).items()}
    notes: list[str] = []

    for field in _TEXT_FIELDS.get(op, ()):
        value = args.get(field)
        if value is not None and len(str(value)) > fact_max_chars:
            # Cut, not reject: learn3 lost 38 whole facts to this rule; the head carries the point.
            head = str(value)[:fact_max_chars]
            end = max(head.rfind(mark) for mark in "。；;")
            args[field] = head[:end + 1] if end >= fact_max_chars // 2 else head
            notes.append(f"V-7: {field} cut to {len(args[field])} of {len(str(value))} characters")
    if op in {"add_fact", "add_question", "add_interpretation"} and not str(
        args.get("text") or ""
    ).strip():
        raise Rejected("V-7", "text is empty")

    if "evidence_refs" in args:
        refs = [one for ref in args.get("evidence_refs") or [] for one in _normalize_ref(ref)]
        missing = [ref for ref in refs if not resolver.exists(ref, state, step)]
        if missing:
            raise Rejected("V-4", f"unresolvable evidence refs: {missing}")
        args["evidence_refs"] = list(dict.fromkeys(refs))

    if "scope" in args or op in {"add_fact", "add_question"}:
        scope = str(args.get("scope") or "global")
        if scope != "global" and goal_ids is not None and scope not in goal_ids:
            raise Rejected("V-6", f"unknown scope {scope!r}")
        args["scope"] = scope

    if op == "add_interpretation":
        anchors = [one for ref in args.get("anchor_refs") or [] for one in _normalize_ref(ref)]
        if not anchors or not all(
            parse_ref(ref) and parse_ref(ref)[0] == "user" and resolver.exists(ref, state, step)
            for ref in anchors
        ):
            raise Rejected("V-9", "interpretation must cite existing anchor entries")
        args["anchor_refs"] = anchors
        goal_id = args.get("goal_id")
        if goal_id and goal_ids is not None and goal_id not in goal_ids:
            raise Rejected("V-6", f"unknown goal_id {goal_id!r}")

    if op == "retire_interpretation":
        item = _find(state, "interpretations", args.get("id"))
        if item is None or item["status"] != "active":
            raise Rejected("V-3", f"no active interpretation {args.get('id')!r}")

    if op in {"update_fact", "invalidate_fact"}:
        item = _find(state, "facts", args.get("id"))
        if item is None or item["status"] == "invalid":
            raise Rejected("V-3", f"no live fact {args.get('id')!r}")
    if op in {"resolve_question", "drop_question"}:
        item = _find(state, "questions", args.get("id"))
        if item is None or item["status"] != "open":
            raise Rejected("V-3", f"no open question {args.get('id')!r}")
        if args.get("fact_id") and _find(state, "facts", args["fact_id"]) is None:
            raise Rejected("V-3", f"no fact {args['fact_id']!r}")
    if op == "describe_failure" and _find(state, "failures", args.get("id")) is None:
        raise Rejected("V-3", f"no failure {args.get('id')!r}")

    if op in {"add_fact", "update_fact"}:
        status = args.get("status")
        if op == "add_fact":
            status = status or "assumed"
            if status not in {"verified", "assumed"}:
                raise Rejected("V-5", f"invalid status {status!r}")
        if status == "verified":
            refs = list(args.get("evidence_refs") or [])
            if op == "update_fact":
                refs += _find(state, "facts", args["id"])["evidence_refs"]
            # R-2: memory alone never verifies a fact.
            if not any((parse_ref(ref) or ("", ""))[0] in {"step", "user"} for ref in refs):
                status = "assumed"
                notes.append("V-5: downgraded to assumed (no step:/user: evidence)")
        if status is not None:
            args["status"] = status
    if op == "set_focus_notes":
        exclusions = [str(item)[:120] for item in args.get("exclusions") or [] if str(item).strip()]
        args["exclusions"] = exclusions[:5]
    return args, notes
