"""Ledger state, operation application and persistence (PRD §5.2)."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from loguru import logger

from sn_agent.runtime.ledger.refs import HistoryIndex, RefResolver
from sn_agent.runtime.ledger.validator import Rejected, validate
from sn_agent.runtime.trace import utc_now_iso
from sn_agent.utils.atomic_file import atomic_write_text

SCHEMA_VERSION = "ledger-v1"
LEDGER_LOG = "ledger.jsonl"
LEDGER_SNAPSHOT = "ledger.json"
LEDGER_REJECTIONS = "ledger_rejections.jsonl"
_MAX_FACT_REFS = 5


@dataclass(frozen=True, slots=True)
class Op:
    op: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ApplyResult:
    applied: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ids(self) -> list[str]:
        return [row["args"]["id"] for row in self.applied if row["args"].get("id")]


def empty_state() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "version": 0,
        "counters": {"U": 0, "I": 0, "F": 0, "Q": 0, "X": 0},
        "anchor": [],
        "interpretations": [],
        "facts": [],
        "questions": [],
        "failures": [],
        "next_intent": None,
        "readings": {},
        "focus_notes": {},
        "memory_queries": {},
        "curation": {
            "last_success_step": 0,
            "last_attempt_step": 0,
            "curated_through_step": 0,
            "pending_events": [],
        },
    }


def _next_id(state: dict[str, Any], prefix: str) -> str:
    state["counters"][prefix] += 1
    return f"{prefix}{state['counters'][prefix]}"


def _find(state: dict[str, Any], section: str, item_id: Any) -> dict[str, Any] | None:
    return next((item for item in state[section] if item["id"] == item_id), None)


def _merge_refs(old: list[str], new: list[str]) -> list[str]:
    return list(dict.fromkeys([*old, *new]))[-_MAX_FACT_REFS:]


def apply_op(state: dict[str, Any], op: str, args: dict[str, Any], step: int) -> dict[str, Any]:
    """Apply one already-validated op; returns args normalized for the log (with ``id``).

    Replay calls this with logged args, so every id decision is recorded in args.
    """
    args = dict(args)
    if op == "append_anchor":
        args.setdefault("id", _next_id(state, "U"))
        state["anchor"].append({
            "id": args["id"], "text": str(args["text"]), "kind": args.get("kind", "correction"),
            "step": step, "timestamp": args.setdefault("timestamp", utc_now_iso()),
            "digest": args.get("digest"),
        })
    elif op == "add_interpretation":
        args.setdefault("id", _next_id(state, "I"))
        state["interpretations"].append({
            "id": args["id"], "text": args["text"], "anchor_refs": list(args["anchor_refs"]),
            "goal_id": args.get("goal_id"), "status": "active", "step": step,
        })
    elif op == "retire_interpretation":
        _find(state, "interpretations", args["id"])["status"] = "retired"
    elif op == "set_focus_notes":
        state["focus_notes"][str(args["goal_id"])] = {
            "exclusions": list(args.get("exclusions") or []),
            "advisory": args.get("advisory") or "",
            "step": step,
        }
    elif op == "add_fact":
        _apply_add_fact(state, args, step)
    elif op == "update_fact":
        fact = _find(state, "facts", args["id"])
        if args.get("text"):
            fact["text"] = args["text"]
        fact["evidence_refs"] = _merge_refs(fact["evidence_refs"], args.get("evidence_refs") or [])
        if args.get("status"):
            fact["status"] = args["status"]
        if args.get("kind"):
            fact["kind"] = fact_kind(args)
        fact["confirmed_step"] = step
    elif op == "invalidate_fact":
        fact = _find(state, "facts", args["id"])
        fact["status"] = "invalid"
        fact["invalid_reason"] = args.get("reason") or ""
        fact["evidence_refs"] = _merge_refs(fact["evidence_refs"], args.get("evidence_refs") or [])
    elif op == "add_question":
        args.setdefault("id", _next_id(state, "Q"))
        state["questions"].append({
            "id": args["id"], "text": args["text"], "scope": args.get("scope", "global"),
            "status": "open", "resolution": None, "evidence_refs": [], "step": step,
            "lead": bool(args.get("lead")),
        })
    elif op in {"resolve_question", "drop_question"}:
        question = _find(state, "questions", args["id"])
        question["status"] = "resolved" if op == "resolve_question" else "dropped"
        question["resolution"] = args.get("resolution") or args.get("reason") or ""
        question["evidence_refs"] = list(args.get("evidence_refs") or [])
        if args.get("fact_id"):
            question["fact_id"] = args["fact_id"]
    elif op == "upsert_failure":
        failure = next((item for item in state["failures"] if item["signature"] == args["signature"]), None)
        if failure is None:
            args.setdefault("id", _next_id(state, "X"))
            state["failures"].append({
                "id": args["id"], "signature": args["signature"], "summary": args.get("summary", ""),
                "description": "", "count": 1, "first_step": step, "last_step": step,
                "steps": list(args.get("steps") or [step]), "evidence_refs": list(args.get("evidence_refs") or []),
                "scope": args.get("scope", "global"), "kind": args.get("kind", "failure"),
            })
        else:
            args["id"] = failure["id"]
            failure["count"] += 1
            failure["last_step"] = step
            failure["steps"] = [*failure.get("steps", []), step][-20:]
            failure["evidence_refs"] = _merge_refs(failure["evidence_refs"], args.get("evidence_refs") or [])
    elif op == "describe_failure":
        _find(state, "failures", args["id"])["description"] = args["description"]
    elif op == "set_next_intent":  # no longer written (Goal advisory is the only next-step advice); kept for replay
        state["next_intent"] = {"text": args["text"], "step": step}
    elif op == "set_reading":
        key, value = str(args["key"]), args.get("value")
        previous = state["readings"].get(key)
        unchanged = previous is not None and previous["value"] == value
        state["readings"][key] = {
            "value": value,
            "target": args.get("target"),
            "satisfied": bool(args.get("satisfied")),
            "step": step,
            "previous_value": previous["previous_value"] if unchanged else (previous or {}).get("value"),
            "unchanged_steps": previous["unchanged_steps"] + 1 if unchanged else 0,
            "changed_step": previous.get("changed_step", step) if unchanged else step,
        }
    elif op == "register_memory_query":
        state["memory_queries"][str(args["query_id"])] = {"query": args.get("query", ""), "step": step,
                                                          "excerpt": args.get("excerpt", "")}
    elif op == "set_curation":
        state["curation"].update({key: value for key, value in args.items() if key in state["curation"]})
    else:  # pragma: no cover - validate() rejects unknown ops first
        raise ValueError(op)
    return args


def fact_kind(fact: dict[str, Any]) -> str:
    """world / character / progress, as the curator labelled it (curator rule 4a).

    Stage 2 K: an unlabelled fact (ledgers from before ``kind``) is not guessed from game words
    (角色、本号、背包); it stays this run's progress and never enters long-term memory. The curator
    labelled every add_fact in learn13 (2853 world, 187 character, 202 progress).
    """
    kind = fact.get("kind")
    return kind if kind in {"world", "character", "progress"} else "progress"


def _apply_add_fact(state: dict[str, Any], args: dict[str, Any], step: int) -> None:
    scope, key = args.get("scope", "global"), args.get("key")
    existing = _find(state, "facts", args.get("id")) if args.get("id") else None
    if existing is None and key is not None:
        live = [item for item in state["facts"]
                if item["scope"] == scope and item.get("key") == key and item["status"] == "verified"]
        same = next((item for item in live if item.get("value") == args.get("value")), None)
        if same is not None:
            existing = same
            args["id"] = same["id"]
        elif args.get("status") == "verified":
            # R-3: one verified value per scope+key; the old one is superseded.
            for item in live:
                item["status"] = "invalid"
                item["invalid_reason"] = "superseded"
    if existing is not None:
        existing["confirmed_step"] = step
        existing["evidence_refs"] = _merge_refs(existing["evidence_refs"], args.get("evidence_refs") or [])
        return
    args.setdefault("id", _next_id(state, "F"))
    state["facts"].append({
        "id": args["id"], "text": args["text"], "scope": scope, "status": args.get("status", "assumed"),
        "evidence_refs": list(args.get("evidence_refs") or []), "key": key, "value": args.get("value"),
        "source": args.get("source", "curator"), "kind": fact_kind(args), "confirmed_step": step, "created_step": step,
        "invalid_reason": None, **{k: args[k] for k in ("memory_key", "refutes_memory") if args.get(k)},
    })


class LedgerStore:
    """Single write entry for one run's ledger (R-7)."""

    def __init__(
        self,
        run_dir: str | Path | None,
        *,
        resolver: RefResolver | None = None,
        fact_max_chars: int = 300,
        max_ops: int = 40,
    ) -> None:
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.resolver = resolver or RefResolver(history=HistoryIndex(run_dir))
        self.fact_max_chars = fact_max_chars
        self.max_ops = max_ops
        self.goal_ids_fn = None  # optional callable returning the current set of goal ids
        snapshot = self._path(LEDGER_SNAPSHOT)
        if snapshot is not None and snapshot.exists():
            self.state = json.loads(snapshot.read_text(encoding="utf-8"))
        else:
            self.state = empty_state()
            if snapshot is not None and snapshot.parent.exists():
                # Marks the run as v3 from its first moment (R-52 resume check).
                atomic_write_text(snapshot, json.dumps(self.state, ensure_ascii=False, indent=1))

    def _path(self, name: str) -> Path | None:
        return self.run_dir / name if self.run_dir is not None else None

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self.state)

    def apply(self, ops: list[Op | dict[str, Any]], *, writer: str, step: int) -> ApplyResult:
        result = ApplyResult()
        goal_ids = set(self.goal_ids_fn()) if self.goal_ids_fn is not None else None
        batch_ids: list[str] = []
        base_version = self.state["version"]
        for index, raw in enumerate(ops):
            op = raw if isinstance(raw, Op) else Op(str(raw.get("op")), dict(raw.get("args") or {}))
            if writer in {"curator", "goal"} and index >= self.max_ops:
                self._reject(result, writer, op, step, "V-8", f"more than {self.max_ops} ops in one diff")
                continue
            try:
                args, notes = validate(
                    self.state, writer=writer, op=op.op, args=op.args, step=step,
                    resolver=self.resolver, batch_ids=batch_ids, goal_ids=goal_ids,
                    fact_max_chars=self.fact_max_chars,
                )
            except Rejected as exc:
                self._reject(result, writer, op, step, exc.rule, exc.reason)
                continue
            before = dict(self.state["counters"])
            args = apply_op(self.state, op.op, args, step)
            if args.get("id") and self.state["counters"] != before:
                batch_ids.append(args["id"])
            self.state["version"] += 1
            row = {"seq": self.state["version"], "op": op.op, "args": args, "writer": writer,
                   "step": step, "timestamp": utc_now_iso(), "base_version": base_version}
            result.applied.append(row)
            result.notes.extend(notes)
        if result.applied:
            self._persist(result.applied)
        return result

    def _reject(self, result: ApplyResult, writer: str, op: Op, step: int, rule: str, reason: str) -> None:
        row = {"writer": writer, "op": op.op, "args": op.args, "rule": rule, "reason": reason,
               "step": step, "timestamp": utc_now_iso()}
        result.rejected.append(row)
        self.record_rejection(row)

    def record_rejection(self, row: dict[str, Any]) -> None:
        path = self._path(LEDGER_REJECTIONS)
        if path is None:
            return
        try:
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        except OSError:
            logger.exception("Could not record ledger rejection")

    def _persist(self, rows: list[dict[str, Any]]) -> None:
        log, snapshot = self._path(LEDGER_LOG), self._path(LEDGER_SNAPSHOT)
        if log is None or snapshot is None:
            return
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        atomic_write_text(snapshot, json.dumps(self.state, ensure_ascii=False, indent=1, default=str))

    @staticmethod
    def replay(run_dir: str | Path) -> dict[str, Any]:
        """Rebuild state from ``ledger.jsonl`` alone (R-6)."""
        state = empty_state()
        path = Path(run_dir) / LEDGER_LOG
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                apply_op(state, row["op"], row["args"], row["step"])
                state["version"] = row["seq"]
        return state


GOAL_LEDGER_MAX_TOKENS = 40_000  # formal Goal review reached 106k with the whole ledger (run ea3c67)


def goal_ledger_view(run_dir: str | Path | None, *, mentioned: str = "", pinned: Sequence[str] = (),
                     max_tokens: int = GOAL_LEDGER_MAX_TOKENS) -> dict[str, Any] | None:
    """§5.7.2: what Goal reads — anchor plus the ledger, within a token budget.

    Over budget, the middle of the run's facts drops first (newest and oldest stay, as in
    the Action view); omitted facts stay searchable in ledger.json. ``mentioned`` is report
    text; ``F<n>`` ids in it are expanded (R-32). ``pinned`` ids (facts the observer chose for the
    current branch) are listed first so budget trimming never drops them, and returned in full.
    """
    path = Path(run_dir) / LEDGER_SNAPSHOT if run_dir is not None else None
    if path is None or not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    import re

    from sn_agent.runtime.ledger.render import ends_first, tokens

    facts = {fact["id"]: fact for fact in state["facts"]}
    cited = list(dict.fromkeys(re.findall(r"\bF\d+\b", mentioned or "")))
    invalid = [fact for fact in state["facts"] if fact["status"] == "invalid"][-10:]
    live = sorted((fact for fact in state["facts"] if fact["status"] != "invalid"),
                  key=lambda fact: fact["confirmed_step"], reverse=True)
    pinned_ids = [item for item in dict.fromkeys(pinned) if item in facts and facts[item]["status"] == "verified"]
    ordered = [facts[item] for item in pinned_ids] + ends_first([f for f in live if f["id"] not in pinned_ids])
    ranked = [{"id": f["id"], "text": f["text"], "scope": f["scope"], "status": f["status"],
               "evidence_refs": f["evidence_refs"][-3:]} for f in ordered]
    failures = [{"id": x["id"], "kind": x.get("kind", "failure"), "count": x["count"], "last_step": x["last_step"],
                 "scope": x["scope"], "text": (x.get("description") or x["summary"])[:300]}
                for x in sorted(state["failures"], key=lambda item: item["last_step"], reverse=True)[:40]]
    ledger = {
        "interpretations": [item for item in state["interpretations"] if item["status"] == "active"],
        "facts": ranked,
        "recently_invalidated_facts": [{"id": f["id"], "text": f["text"], "reason": f.get("invalid_reason", "")}
                                       for f in invalid],
        "open_questions": [item for item in state["questions"] if item["status"] == "open"],
        "failures": failures,
        "readings": state["readings"],
        "curation": {key: state["curation"][key] for key in
                     ("last_success_step", "curated_through_step", "pending_events")},
    }

    def size() -> int:
        return tokens(json.dumps(ledger, ensure_ascii=False, default=str))

    if size() > max_tokens:
        lo, hi = 0, len(ranked)
        while lo < hi:
            ledger["facts"] = ranked[: (lo + hi + 1) // 2]
            if size() <= max_tokens:
                lo = len(ledger["facts"])
            else:
                hi = len(ledger["facts"]) - 1
        ledger["facts"] = sorted(ranked[:lo], key=lambda f: int(f["id"][1:]))
        ledger["omitted_facts"] = {
            "count": len(ranked) - lo,
            "note": "按预算省略了运行中段的事实（保留最早与最新）；需要时用 evidence_queries 检索 ledger.json。",
        }
    else:
        ledger["facts"] = sorted(ranked, key=lambda f: int(f["id"][1:]))
    return {
        "anchor": [{"id": item["id"], "kind": item["kind"], "text": item["text"]} for item in state["anchor"]],
        "ledger": ledger,
        "referenced_facts": [facts[item] for item in cited if item in facts],
        "pinned_facts": [{"id": item, "text": facts[item]["text"], "evidence_refs": facts[item]["evidence_refs"][-3:]}
                         for item in pinned_ids],
        "unresolved_fact_refs": [item for item in cited if item not in facts],
    }
