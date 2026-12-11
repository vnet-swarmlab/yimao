"""Event-driven ledger curation by an independent model (PRD §5.6.2–§5.6.3)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from pydantic import BaseModel, Field

from sn_agent.runtime.goal.structured_output import request_structured_json
from sn_agent.runtime.ledger.events import URGENT_EVENTS, EventDetector, merge_events
from sn_agent.runtime.ledger.refs import HistoryIndex
from sn_agent.runtime.ledger.store import LedgerStore, Op
from sn_agent.runtime.llm_usage_monitor import usage_category
from sn_agent.runtime.trace import utc_now_iso
from sn_agent.utils.helpers import estimate_message_tokens

CURATOR_SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "curator_system.md").read_text(encoding="utf-8")
_RESPONSE_CHARS = 2_000
_TIGHT_RESPONSE_CHARS = 800
_RECENT_FAILURE_STEPS = 30
_MAX_BATCHES = 2  # curation is synchronous; a longer backlog waits for the next trigger
_MEMORY_FACTS = 8
_MEMORY_QUERY_CHARS = 4_000


class CuratorOp(BaseModel):
    op: Literal["add_fact", "update_fact", "invalidate_fact", "add_question", "resolve_question",
                "drop_question", "describe_failure"]
    id: str | None = None
    text: str | None = None
    scope: str | None = None
    status: Literal["verified", "assumed"] | None = None
    evidence_refs: list[str] | None = None
    reason: str | None = None
    resolution: str | None = None
    fact_id: str | None = None
    lead: bool | None = None
    kind: Literal["world", "character", "progress"] | None = None
    description: str | None = None
    same_as: str | None = None
    contradicts: str | None = None


class CuratorOutput(BaseModel):
    ops: list[CuratorOp] = Field(default_factory=list)
    note: str = ""


def _compact_fact(fact: dict[str, Any]) -> dict[str, Any]:
    return {"id": fact["id"], "text": fact["text"], "scope": fact["scope"], "status": fact["status"],
            "kind": fact.get("kind")}


def _clip(text: str, limit: int, ref: str) -> str:
    text = str(text or "")
    return text if len(text) <= limit else text[:limit] + f"…（已截断，全文见 {ref}）"


class Curator:
    """Builds the curator request and calls the model."""

    def __init__(self, provider: Any, *, model: str, timeout_seconds: float = 120.0,
                 max_input_tokens: int = 48_000, max_output_tokens: int = 8_000,
                 retry_mode: str | None = None, audit_path: Path | None = None) -> None:
        self.provider = provider
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.retry_mode = retry_mode
        self.audit_path = audit_path

    def build_payload(self, state: dict[str, Any], *, step: int, focus: dict[str, Any],
                      valid_goal_ids: list[str], events: list[dict[str, str]],
                      turns: list[dict[str, Any]]) -> tuple[dict[str, Any], int]:
        """Return the payload and the last step it covers.

        Over budget, the newest turns wait for the next batch (never skipped), and only then
        do the oldest facts outside the focus drop out of what the curator sees.
        """
        live = [fact for fact in state["facts"] if fact["status"] != "invalid"]
        payload: dict[str, Any] = {
            "current_step": step,
            "anchor": [{"id": item["id"], "text": item["text"]} for item in state["anchor"]],
            "interpretations": [item for item in state["interpretations"] if item["status"] == "active"],
            "focus": focus,
            "valid_goal_ids": valid_goal_ids,
            "ledger": {
                "facts": [_compact_fact(fact) for fact in live],
                "questions": [{"id": item["id"], "text": item["text"], "scope": item["scope"],
                               "lead": item.get("lead", False)}
                              for item in state["questions"] if item["status"] == "open"],
                # Already-described failures need no more work unless they recur.
                "failures": [{"id": item["id"], "kind": item.get("kind", "failure"), "count": item["count"],
                              "text": item.get("description") or item["summary"]}
                             for item in state["failures"]
                             if not item.get("description") or item["last_step"] > step - _RECENT_FAILURE_STEPS],
            },
            "events": events,
            "uncurated_turns": [
                {"step": row["step"], "action": row.get("action", ""),
                 "response": _clip(row.get("environment_response", ""), _RESPONSE_CHARS, f"step:{row['step']}")}
                for row in turns
            ],
        }

        def size() -> int:
            return estimate_message_tokens({"role": "user", "content": json.dumps(payload, ensure_ascii=False)})

        turns_view = payload["uncurated_turns"]
        if size() > self.max_input_tokens:
            for turn in turns_view:
                turn["response"] = _clip(turn["response"], _TIGHT_RESPONSE_CHARS, f"step:{turn['step']}")
        clipped = list(turns_view)
        while size() > self.max_input_tokens and len(turns_view) > 1:
            turns_view.pop()  # the newest waits for the next batch
        if size() > self.max_input_tokens:
            # The ledger alone fills the budget: one turn per batch would never catch up, so
            # restore the turns and let the oldest facts off the focus path drop out first.
            # ponytail: merging facts as the ledger grows is the upgrade path.
            turns_view[:] = clipped
            focus_scopes = {node["goal_id"] for node in focus.get("path", [])} | {"global"}
            kept = sorted(live, key=lambda f: (f["scope"] in focus_scopes, f["confirmed_step"]))
            facts = payload["ledger"]["facts"] = [_compact_fact(fact) for fact in kept]
            while size() > self.max_input_tokens and facts:
                del facts[:10]
            while size() > self.max_input_tokens and len(turns_view) > 1:
                turns_view.pop()
        covered = payload["uncurated_turns"][-1]["step"] if payload["uncurated_turns"] else step
        return payload, covered

    async def run(self, payload: dict[str, Any]) -> tuple[CuratorOutput, dict[str, int]]:
        messages = [
            {"role": "system", "content": CURATOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)},
        ]
        call_kwargs: dict[str, Any] = {"tools": [], "model": self.model, "temperature": 0,
                                       "max_tokens": self.max_output_tokens, "caller": "ledger_curator"}
        if self.retry_mode:
            call_kwargs["retry_mode"] = self.retry_mode
        with usage_category("curator"):
            result = await asyncio.wait_for(request_structured_json(
                self.provider, messages, schema=CuratorOutput, schema_name="ledger_curator",
                call_kwargs=call_kwargs, max_attempts=2, audit_path=self.audit_path,
                audit_context={"phase": "ledger_curation", "step": payload["current_step"]},
            ), timeout=self.timeout_seconds)
        usage: dict[str, int] = {}
        for attempt in result.attempts:
            for key, value in attempt.usage.items():
                usage[key] = usage.get(key, 0) + int(value)
        return result.value, usage


def _log_crash(task: asyncio.Task[str]) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.opt(exception=task.exception()).error("Background ledger curation crashed")


def to_ops(output: CuratorOutput) -> list[Op]:
    return [Op(item.op, item.model_dump(exclude_none=True, exclude={"op"})) for item in output.ops]


class CurationScheduler:
    """Merges events, runs the curator when due, and applies its diff (R-24…R-26)."""

    EARLY_STEPS = 12  # half the default working set

    def __init__(
        self,
        store: LedgerStore,
        curator: Curator | None,
        detector: EventDetector,
        *,
        history: HistoryIndex,
        focus_fn: Callable[[], dict[str, Any]],
        goal_ids_fn: Callable[[], list[str]],
        min_interval_steps: int = 2,
        early_steps: int = EARLY_STEPS,
        memory_fn: Callable[[str], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.store = store
        self.curator = curator
        self.detector = detector
        self.history = history
        self.focus_fn = focus_fn
        self.goal_ids_fn = goal_ids_fn
        self.min_interval_steps = min_interval_steps
        self.early_steps = max(1, int(early_steps))
        self.memory_fn = memory_fn
        self.last_status: str = "idle"
        self._background: asyncio.Task[str] | None = None

    @property
    def curation(self) -> dict[str, Any]:
        return self.store.state["curation"]

    def _set_pending(self, events: list[dict[str, str]], step: int) -> None:
        merged = merge_events(self.curation["pending_events"], events)
        if merged != self.curation["pending_events"]:
            self.store.apply([Op("set_curation", {"pending_events": merged})], writer="program", step=step)

    def observe(self, step: int) -> None:
        """Called after the program update of each step."""
        self._set_pending(self.detector.detect(self.store.state, step), step)

    def request(self, event_type: str, detail: str, step: int) -> None:
        self._set_pending([{"type": event_type, "detail": detail}], step)

    def uncurated_steps(self, step: int) -> list[int]:
        start = self.curation["curated_through_step"]
        return [n for n in range(start + 1, step + 1) if self.history.has(n)]

    def run_in_background(self, step: int) -> None:
        """Curate without holding up the next request; one batch in flight, later events wait.

        Synchronous curation was ~22% of wall time (run 0cdc62: 63 calls, 1018 s); the newest
        turns stay readable in the working set meanwhile, so the ledger only lags a step or two.
        """
        if self._background is not None and not self._background.done():
            return
        # Curate well before a turn can leave the working set so E-7 rarely blocks synchronously.
        uncurated = len(self.uncurated_steps(step))
        if uncurated >= self.early_steps:
            self.request("E-6", f"{uncurated} uncurated steps", step)
        self._background = asyncio.create_task(self._run(step), name="ledger-curation")
        self._background.add_done_callback(_log_crash)

    async def maybe_run(self, step: int) -> str:
        """Curate now: callers that need the result (E-5 handoff, E-7 eviction) wait here."""
        if self._background is not None and not self._background.done():
            await asyncio.wait({self._background})
        return await self._run(step)

    async def _run(self, step: int) -> str:
        pending = list(self.curation["pending_events"])
        if not pending or self.curator is None:
            self.last_status = "idle"
            return self.last_status
        urgent = any(event["type"] in URGENT_EVENTS for event in pending)
        if not urgent and step - self.curation["last_attempt_step"] < self.min_interval_steps:
            self.last_status = "deferred"
            return self.last_status
        for _ in range(_MAX_BATCHES):
            turns = [row for n in self.uncurated_steps(step) if (row := self.history.get(n)) is not None]
            payload, covered = self.curator.build_payload(
                self.store.state, step=step, focus=self.focus_fn(), valid_goal_ids=self.goal_ids_fn(),
                events=pending, turns=turns,
            )
            memory = self._memory_facts(turns)
            if memory:
                payload["memory_facts"] = [{"id": ref, "text": fact["text"]} for ref, fact in memory.items()]
            try:
                output, usage = await self.curator.run(payload)
            except Exception as exc:  # noqa: BLE001 - D-6: never block the run on curation
                return self._failed(step, f"{type(exc).__name__}: {exc}", pending)
            ops = to_ops(output)
            for item in ops:  # a restated long-term fact adds evidence to it instead of a new wording
                ref = item.args.pop("same_as", None)
                if item.op == "add_fact" and ref in memory:
                    item.args["memory_key"] = memory[ref]["key"]
                # A receipt that shows a long-term fact wrong counts against it (Z2 pentari: 「火球无收益」
                # stayed after the chest blew open; a store of 758 facts had 8 refutations in 50 runs).
                bad = item.args.pop("contradicts", None)
                if item.op == "add_fact" and item.args.get("status") == "verified" and bad in memory:
                    item.args["refutes_memory"] = memory[bad]["key"]
            result = self.store.apply(ops, writer="curator", step=step)
            if ops and not result.applied:
                return self._failed(step, "all operations rejected", pending, usage)
            fully_covered = covered >= step
            # Events raised while the curator ran (it may run in the background) stay pending.
            arrived = [event for event in self.curation["pending_events"] if event not in pending]
            self.store.apply([Op("set_curation", {
                "last_success_step": step, "last_attempt_step": step, "curated_through_step": covered,
                "pending_events": arrived if fully_covered else merge_events(pending, arrived),
            })], writer="program", step=step)
            logger.info("Ledger curation at step {} through step {}: {} applied, {} rejected", step, covered,
                        len(result.applied), len(result.rejected))
            if fully_covered:
                break
        self.last_status = "ok"
        return self.last_status

    def _memory_facts(self, turns: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Long-term facts the new turns touch, so a re-confirmed one is not stored again in new
        words (learn4 钓鱼: draw 收竿 ×5, born 投胎 ×9 after the runs had been shown them)."""
        if self.memory_fn is None or not turns:
            return {}
        query = " ".join(f"{row.get('action', '')} {row.get('environment_response', '')}" for row in turns)
        try:
            found = self.memory_fn(query[-_MEMORY_QUERY_CHARS:])[:_MEMORY_FACTS]
        except Exception:  # noqa: BLE001 - memory lookup must not block curation
            logger.exception("Memory lookup for curation failed")
            return {}
        return {f"M{n}": fact for n, fact in enumerate(found, 1)}

    def _failed(self, step: int, reason: str, pending: list[dict[str, str]],
                usage: dict[str, int] | None = None) -> str:
        logger.warning("Ledger curation failed at step {}: {}", step, reason)
        self.store.record_rejection({"type": "curation_failed", "writer": "curator", "reason": reason,
                                     "events": pending, "usage": usage or {}, "step": step,
                                     "timestamp": utc_now_iso()})
        self.store.apply([Op("set_curation", {"last_attempt_step": step})], writer="program", step=step)
        self.last_status = "failed"
        return self.last_status
