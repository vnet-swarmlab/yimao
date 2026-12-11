"""Wire the ledger, updater, curator and focus compiler into an agent session."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from sn_agent.runtime.hook import AgentHook, AgentHookContext
from sn_agent.runtime.ledger.curator import Curator, CurationScheduler
from sn_agent.runtime.ledger.events import EventDetector
from sn_agent.runtime.ledger.refs import HistoryIndex, RefResolver
from sn_agent.runtime.ledger.render import GoalView
from sn_agent.runtime.ledger.store import LedgerStore, Op
from sn_agent.runtime.ledger.updater import (
    CoreExtractor,
    LedgerUpdater,
    load_extractors,
)
from sn_agent.runtime.message_origin import is_human_message
from sn_agent.runtime.trace import AgentStep


def _digest(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def register_anchor(store: LedgerStore, text: str, *, step: int, kind: str | None = None) -> str | None:
    """P-6: record a genuine user message verbatim, once."""
    text = str(text or "").strip()
    if not text:
        return None
    digest = _digest(text)
    if any(item.get("digest") == digest for item in store.state["anchor"]):
        return None
    kind = kind or ("task" if not store.state["anchor"] else "correction")
    result = store.apply([Op("append_anchor", {"text": text, "kind": kind, "digest": digest})],
                         writer="user", step=step)
    return result.ids[0] if result.ids else None


def goal_view_for(session: Any) -> GoalView:
    """Project the live goal tree (or the bare user task) for the renderer."""
    criteria = []
    snapshot = getattr(session, "_acceptance_criteria_snapshot", None)
    for item in (snapshot() if callable(snapshot) else []) or []:
        criteria.append({"key": item.get("key"), "label": item.get("label") or item.get("key"),
                         "target_text": f"{item.get('operator', '')}{item.get('target', '')}",
                         "observed_value": item.get("observed_value"), "satisfied": item.get("satisfied")})
    runtime = getattr(session, "_goal_runtime", None)
    if runtime is None:
        ledger = getattr(session, "_ledger", None)
        anchors = ledger.state["anchor"] if ledger is not None else []
        task = next((item["text"] for item in reversed(anchors) if item["kind"] == "task"), "")
        description = task if len(task) <= 120 else task[:119] + "…"
        return GoalView(focus_id="root", path=[{"goal_id": "root", "description": description,
                                                "status": "open"}], criteria=criteria)
    tree = runtime.tree
    focus = tree.focus() or tree.get(tree.root_id)
    chain = tree.active_chain(focus.goal_id)
    on_path = {node.goal_id for node in chain}
    node_view = lambda node: {"goal_id": node.goal_id, "description": node.description, "status": node.status}
    return GoalView(focus_id=focus.goal_id, path=[node_view(node) for node in chain],
                    others=[node_view(node) for node in tree.all_goals() if node.goal_id not in on_path],
                    criteria=criteria)


def goal_ids_for(session: Any) -> set[str]:
    runtime = getattr(session, "_goal_runtime", None)
    ids = {"root"}
    if runtime is not None:
        ids |= {node.goal_id for node in runtime.tree.all_goals()}
    return ids


def goal_state_for(session: Any) -> tuple[str | None, dict[str, str]]:
    runtime = getattr(session, "_goal_runtime", None)
    if runtime is None:
        return None, {}
    tree = runtime.tree
    return tree.focused_goal_id, {node.goal_id: node.status for node in tree.all_goals()}


@dataclass(slots=True)
class LedgerStack:
    store: LedgerStore
    updater: LedgerUpdater
    scheduler: CurationScheduler
    history: HistoryIndex



class LedgerHook(AgentHook):
    """Registers human messages as anchors and starts due curation before each request."""

    def __init__(self, session: Any, stack: LedgerStack) -> None:
        super().__init__()
        self.session = session
        self.stack = stack

    async def before_iteration(self, context: AgentHookContext) -> None:
        store, step = self.stack.store, self.session.recorder.max_step_number()
        for message in context.messages:
            if message.get("role") == "user" and is_human_message(message) and isinstance(message.get("content"), str):
                register_anchor(store, message["content"], step=step)
        try:
            self.stack.scheduler.run_in_background(step)
        except Exception:  # noqa: BLE001 - D-6: curation never blocks the run
            logger.exception("Ledger curation crashed at step {}", step)

    def sync_goals(self, step: int) -> None:
        """Advance Goal step/time accounting, persist goal_state.json, and distill ended goals."""
        runtime = getattr(self.session, "_goal_runtime", None)
        if runtime is None:
            return
        try:
            ended = runtime.tree.mark_steps(step)
        except Exception:  # noqa: BLE001 - step segments are bookkeeping
            logger.exception("Goal step segments failed at step {}", step)
            ended = []
        run_dir = getattr(self.session, "run_dir", None)
        if run_dir is not None:
            goal_path = Path(run_dir) / "goal_state.json"
            if goal_path.exists():
                try:
                    runtime.save(goal_path)
                except Exception:  # noqa: BLE001 - step segments are bookkeeping
                    logger.exception("Goal state persistence failed at step {}", step)
        world = getattr(self.session, "_world_memory", None)
        if world is not None and ended:
            try:
                # ponytail: facts curated after this step miss the distillation; fine while
                # the step summaries carry the how-to.
                world.on_goals_ended(ended, runtime.tree, self.stack.store.state,
                                     self.stack.history.summaries(step), self.stack.scheduler.curator,
                                     reports=self.stack.history.reports(step))
            except Exception:  # noqa: BLE001 - memory bookkeeping must not stop execution
                logger.exception("World memory goal-end update failed at step {}", step)

    def on_step(self, step: AgentStep) -> None:
        try:
            self.stack.updater.on_step(step)
            self.stack.scheduler.observe(step.step)
        except Exception:  # noqa: BLE001 - ledger bookkeeping must not stop execution
            logger.exception("Ledger update failed at step {}", step.step)
        world = getattr(self.session, "_world_memory", None)
        if world is not None:
            try:
                world.observe(step)
            except Exception:  # noqa: BLE001 - memory bookkeeping must not stop execution
                logger.exception("World memory observe failed at step {}", step.step)
        self.sync_goals(step.step)
        runtime = getattr(self.session, "_goal_runtime", None)
        if world is not None:
            try:
                done = sum(n.status == "completed" for n in runtime.tree.all_goals()) if runtime else 0
                world.maybe_integrate(self.stack.store.state, step.step, done)
            except Exception:  # noqa: BLE001 - memory bookkeeping must not stop execution
                logger.exception("World memory update failed at step {}", step.step)

    async def finish(self, timeout: float = 180.0) -> None:
        """Run end: the last sub-goals usually end in Goal's review after the final step, so no
        ``on_step`` sees them. Persist their final steps/time, distill them, integrate the ledger
        once more, and wait for the background distillations before the session closes their provider."""
        world = getattr(self.session, "_world_memory", None)
        try:
            if world is not None:
                background = self.stack.scheduler._background
                if background is not None and not background.done():
                    await asyncio.wait({background}, timeout=timeout)
            recorder = getattr(self.session, "recorder", None)
            step = recorder.max_step_number() if recorder is not None else 0
            self.sync_goals(step)
            if world is None:
                return
            world.integrate(self.stack.store.state, step)
            if world._jobs:
                await asyncio.wait(set(world._jobs), timeout=timeout)
            meta = getattr(self.session, "_session_meta", {}) or {}
            if meta.get("task"):  # after the distillations: the run's sub-goal order is in the store
                world.record_run(meta["task"], success=meta.get("task_outcome") == "succeeded", steps=step,
                                 started_at=meta.get("started_at", ""))
        except Exception:  # noqa: BLE001 - closing must not fail on memory bookkeeping
            logger.exception("World memory run-end flush failed")


def build_ledger_stack(session: Any, *, config: Any, provider: Any, run_dir: Path, resources: Any) -> LedgerStack:
    governance = config.context_governance
    history = HistoryIndex(run_dir)
    store = LedgerStore(run_dir, resolver=RefResolver(history=history, resources=resources),
                        fact_max_chars=governance.curator.fact_max_chars, max_ops=governance.curator.max_ops)
    store.goal_ids_fn = lambda: goal_ids_for(session)

    def focus_id() -> str:
        runtime = getattr(session, "_goal_runtime", None)
        return (runtime.tree.focused_goal_id or "root") if runtime is not None else "root"

    core = CoreExtractor(focus_fn=focus_id, repeat_window=governance.events.repeated_failure_window)
    extractors = load_extractors(list(governance.extractors), core=core)
    snapshot = getattr(session, "_acceptance_criteria_snapshot", None)
    updater = LedgerUpdater(store, extractors, criteria_fn=lambda: snapshot() if callable(snapshot) else [])
    events = governance.events
    detector = EventDetector(
        periodic_steps=events.periodic_steps, stagnation_steps=events.stagnation_steps,
        repeated_failure_threshold=events.repeated_failure_threshold,
        repeated_failure_window=events.repeated_failure_window,
        goal_state_fn=lambda: goal_state_for(session), salient_keys=updater.salient_keys,
    )
    curator_cfg = governance.curator
    curator_provider, curator_model = provider, curator_cfg.model or config.agents.defaults.model
    if curator_cfg.provider or (curator_cfg.model and curator_cfg.model != config.agents.defaults.model):
        from sn_agent.runtime.providers.factory import make_provider

        curator_config = config.model_copy(deep=True)
        curator_config.agents.defaults.model = curator_model
        if curator_cfg.provider:
            curator_config.agents.defaults.provider = curator_cfg.provider
        curator_provider = make_provider(curator_config)
    curator = Curator(
        curator_provider, model=curator_model, timeout_seconds=curator_cfg.timeout_seconds,
        max_input_tokens=curator_cfg.max_input_tokens, max_output_tokens=curator_cfg.max_output_tokens,
        retry_mode=getattr(config.agents.defaults, "provider_retry_mode", None),
        audit_path=run_dir / "ledger_curator_calls.jsonl",
    ) if curator_provider is not None and curator_cfg.enabled else None

    def focus_payload() -> dict[str, Any]:
        view = goal_view_for(session)
        notes = store.state["focus_notes"].get(view.focus_id) or {}
        return {"goal_id": view.focus_id, "path": view.path, "criteria": view.criteria,
                "exclusions": notes.get("exclusions") or []}

    def memory_facts(query: str) -> list[dict[str, Any]]:
        world = getattr(session, "_world_memory", None)  # attached after the ledger stack
        return world.store.search_facts(query, k=8) if world is not None else []

    from sn_agent.runtime.focus_context import resolve_working_set_max_turns

    initial_max_turns = resolve_working_set_max_turns(
        config.agents.defaults.context_window_tokens,
        governance.working_set.max_turns,
        min_recent_turns=governance.working_set.min_recent_turns,
        hard_cap=governance.working_set.max_turns_cap,
    )
    scheduler = CurationScheduler(
        store, curator, detector, history=history, focus_fn=focus_payload,
        goal_ids_fn=lambda: sorted(goal_ids_for(session)), min_interval_steps=events.min_interval_steps,
        early_steps=max(4, min(24, initial_max_turns // 2)),
        memory_fn=memory_facts,
    )
    return LedgerStack(store=store, updater=updater, scheduler=scheduler, history=history)
