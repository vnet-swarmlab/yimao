"""Focus-projected context compiler (context governance v3, PRD §5.4).

Every request has a fixed layout::

    S0 system | S1 session context + S2 anchor + S3 archive index | S4 working set | S5 state + S6 focus

The canonical message list, history and ledger are never modified here (R-22):
degradation only changes this request's view, and older raw turns stay readable
through ``context_resource_read`` with ``step:N``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from sn_agent.runtime.compiled_context import CompiledContext, ContextBuildError
from sn_agent.runtime.context_budget import estimate_context_tokens, hard_input_budget
from sn_agent.runtime.context_item import ContextItem
from sn_agent.runtime.context_resource import ResourceStore
from sn_agent.runtime.evidence_verifier import CONTROL_TOOLS
from sn_agent.runtime.ledger.refs import ref_step
from sn_agent.runtime.ledger.render import (
    ARCHIVE_TAG,
    VIEW_TAGS,
    GoalView,
    ViewLimits,
    render_anchor,
    render_focus_card,
    render_state_view,
    tokens,
)
from sn_agent.runtime.ledger.store import LedgerStore
from sn_agent.runtime.ledger.updater import is_poll_tool_call
from sn_agent.runtime.message_origin import is_human_message, runtime_notice_kind
from sn_agent.runtime.prompt_context import PROMPT_CONTEXT_PREFIXES, RUNTIME_DATA_SOURCES
from sn_agent.runtime.trace import utc_now_iso
from sn_agent.utils.atomic_file import atomic_write_text

CONTEXT_VIEW_FILE = "context_view.json"

_WINDOW_TOKENS_PER_TURN = 2_700


def resolve_working_set_max_turns(
    context_window_tokens: int,
    configured_max_turns: int | None = None,
    *,
    min_recent_turns: int = 3,
    hard_cap: int = 64,
) -> int:
    """Resolve the working-set target turn cap from config or the model's context window.

    An explicit ``configured_max_turns`` is respected verbatim (floored at ``min_recent_turns``).
    Otherwise scale linearly with the window (~12 at 32k, ~24 at 64k, ~48 at 128k, capped at
    ``hard_cap`` for 200k+ models); ``hard_input_budget`` still bounds total tokens if individual
    turns are unusually large.
    """
    if configured_max_turns is not None:
        return max(min_recent_turns, int(configured_max_turns))
    scaled = int(context_window_tokens) // _WINDOW_TOKENS_PER_TURN
    floor = max(8, min_recent_turns)
    ceiling = max(floor, int(hard_cap))
    return max(floor, min(ceiling, scaled))

TOOL_STEP_PREFIX = re.compile(r"^\[step:(\d+)\]\r?\n")
# Retired dynamic blocks that may still sit in restored histories; never shown again.
_RETIRED_PREFIXES = ("[GOAL CONTEXT]", "[EXECUTION ADVICE]", "[RUNTIME GUIDANCE]", "[WORKING MEMORY]",
                     "[TASK MEMORY RUNTIME DATA", "[本次会话已验证经验]")
_S1_PREFIXES = (*PROMPT_CONTEXT_PREFIXES, *RUNTIME_DATA_SOURCES)
_UNAVAILABLE_RESULT = "[tool result unavailable: the call was interrupted before a result was recorded]"


@dataclass(slots=True)
class Unit:
    kind: str  # turn | say | human | notice
    messages: list[dict[str, Any]]
    index: int
    step: int | None = None
    notice_kind: str | None = None

    @property
    def calls(self) -> list[dict[str, Any]]:
        return list(self.messages[0].get("tool_calls") or []) if self.kind == "turn" else []


@dataclass(slots=True)
class FocusSources:
    """Live views the compiler reads; all callables must be cheap and side-effect free."""

    goal_view: Callable[[], GoalView] = GoalView
    experience: Callable[[GoalView], str] = lambda goal: ""
    world: Callable[[GoalView], str] = lambda goal: ""
    internal_policy: Callable[[], str] = lambda: ""
    extras: dict[str, Any] = field(default_factory=dict)


def _content_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
    return "" if content is None else str(content)


def split_units(messages: list[dict[str, Any]]) -> tuple[list[dict], dict[str, dict], list[Unit]]:
    """Separate system messages, latest session-context snapshots and dialogue units.

    Tool protocol is repaired here: orphan tool results are dropped and missing
    results get a placeholder, so every emitted turn is complete.
    """
    systems: list[dict[str, Any]] = []
    session: dict[str, dict[str, Any]] = {}
    units: list[Unit] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        role, text = message.get("role"), _content_text(message)
        if role == "system":
            systems.append(message)
        elif role == "user" and not is_human_message(message) and text.startswith(_S1_PREFIXES):
            prefix = next(p for p in _S1_PREFIXES if text.startswith(p))
            session[prefix] = message
        elif text.startswith(_RETIRED_PREFIXES + VIEW_TAGS) and not is_human_message(message):
            pass
        elif role == "assistant" and message.get("tool_calls"):
            calls = [call for call in message["tool_calls"] if call.get("id")]
            results: dict[str, dict[str, Any]] = {}
            cursor = index + 1
            while cursor < len(messages) and messages[cursor].get("role") == "tool":
                result = messages[cursor]
                if result.get("tool_call_id") in {call["id"] for call in calls}:
                    results.setdefault(result["tool_call_id"], result)
                cursor += 1
            ordered = [results.get(call["id"]) or {
                "role": "tool", "tool_call_id": call["id"],
                "name": (call.get("function") or {}).get("name", ""), "content": _UNAVAILABLE_RESULT,
            } for call in calls]
            step = next((int(m.group(1)) for result in ordered
                         if (m := TOOL_STEP_PREFIX.match(_content_text(result)))), None)
            units.append(Unit("turn", [dict(message, tool_calls=calls), *ordered], len(units), step))
            index = cursor
            continue
        elif role == "tool":
            pass  # orphan result
        elif role == "assistant":
            units.append(Unit("say", [message], len(units)))
        elif is_human_message(message):
            units.append(Unit("human", [message], len(units)))
        else:
            units.append(Unit("notice", [message], len(units), notice_kind=runtime_notice_kind(message) or "notice"))
        index += 1
    return systems, session, units


def _is_running_poll(unit: Unit) -> bool:
    """Whether a turn only polled a still-running python/shell process."""
    if unit.kind != "turn" or len(unit.calls) != 1 or len(unit.messages) < 2:
        return False
    function = unit.calls[0].get("function") or {}
    name = str(function.get("name") or "")
    if name not in {"python", "write_stdin"}:
        return False
    raw_args = function.get("arguments")
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except ValueError:
        args = {}
    if not is_poll_tool_call(name, args):
        return False
    body = TOOL_STEP_PREFIX.sub("", _content_text(unit.messages[1])).strip()
    if not body.startswith("{"):
        return False
    try:
        data = json.loads(body)
    except ValueError:
        return False
    return isinstance(data, dict) and data.get("status") == "running"


def _turn_summary(unit: Unit) -> str:
    calls = []
    for call in unit.calls:
        function = call.get("function") or {}
        arguments = str(function.get("arguments") or "")
        calls.append(f"{function.get('name', '')}({arguments[:60]})")
    result = TOOL_STEP_PREFIX.sub("", _content_text(unit.messages[1]) if len(unit.messages) > 1 else "")
    first = next((line.strip() for line in result.splitlines() if line.strip()), "")
    status = "error" if first.lower().startswith(("error", "[tool result unavailable")) else "ok"
    return f"{'; '.join(calls)[:120]} → {status} · {first[:80]}"


class FocusContextCompiler:
    """Implements the ``build() -> CompiledContext`` contract used by the runner."""

    compiler_id = "focus-context-v3"
    requires_runner_governance = False

    def __init__(
        self,
        *,
        provider: Any,
        store: LedgerStore,
        config: Any,
        run_dir: str | Path,
        sources: FocusSources | None = None,
        scheduler: Any = None,
        world_ratio: float = 0.08,
    ) -> None:
        self.provider = provider
        self.store = store
        self.config = config
        self.run_dir = Path(run_dir)
        self.sources = sources or FocusSources()
        self.scheduler = scheduler
        self.world_ratio = world_ratio
        self.resources = ResourceStore(run_dir)
        self.settings = type("Settings", (), {"mode": "active"})()
        self.last_record: dict[str, Any] = {}
        self._last_prefix: str | None = None
        # Prompt-cache stability (exploration-plan.md E): the archive index folds and the working
        # set drops turns in batches, so most requests only append to the previous one.
        self._archive_cut = 0  # archive lines up to this step stay folded into the header line
        self._ws_floor: int | None = None  # working set: every turn from this unit index on
        self._ws_kept: set[int] = set()  # older cited turns picked at the last working-set reset

    # Canonical Action dialogue for resume; the view itself is never persisted.
    def sync_history(self, messages: list[dict[str, Any]], **_: Any) -> list[Any]:
        try:
            atomic_write_text(self.run_dir / "context_messages.json", json.dumps(
                [m for m in messages if m.get("role") != "system"], ensure_ascii=False, default=str))
        except OSError:
            logger.exception("Could not persist Action dialogue")
        return []

    def restore_messages(self) -> list[dict[str, Any]]:
        try:
            return json.loads((self.run_dir / "context_messages.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def finalize(self, messages: list[dict[str, Any]], **_: Any) -> list[dict[str, Any]]:
        """The layout is final after ``build``; the runner must not regroup it."""
        return messages

    # ------------------------------------------------------------------
    def _externalize(self, text: str) -> str:
        return self.resources.put_text(text).resource_id

    def _shrink_result(self, message: dict[str, Any], limit: int) -> dict[str, Any]:
        """R-16: oversized tool output becomes head + tail + resource reference."""
        text = _content_text(message)
        if tokens(text) <= limit:
            return message
        resource = self._externalize(text)
        keep = max(200, int(len(text) * limit / max(tokens(text), 1) / 2))
        body = (text[:keep] + f"\n…[中间部分已外置，完整结果见 res:{resource}，"
                f"用 context_resource_read 回读]…\n" + text[-keep:])
        return {**message, "content": body}

    def _select(self, turns: list[Unit], goal: GoalView, *, max_turns: int) -> list[Unit]:
        """§5.4.2: newest turns are mandatory, then turns cited by the focus branch."""
        cfg = self.config.working_set
        superseded = {unit.index for unit in turns[:-1] if _is_running_poll(unit)}
        substantive = [unit for unit in turns if unit.index not in superseded]
        ceiling = max_turns + max_turns // 2
        if len(substantive) <= max_turns and len(turns) <= ceiling:
            return list(turns)
        kept = {unit.index for unit in turns if unit.index in self._ws_kept
                or (self._ws_floor is not None and unit.index >= self._ws_floor)}
        kept_substantive = sum(1 for idx in kept if idx not in superseded)
        # Allow up to 1.5x max_turns (and up to 8 running polls) between batch resets
        # so consecutive requests keep a reusable KV-cache prefix.
        if turns[-1].index in kept and kept_substantive <= ceiling and len(kept) <= ceiling + 8:
            return [unit for unit in turns if unit.index in kept]
        # Reset: the newest substantive turns, then cited ones, up to the cap; superseded
        # running polls are swept out so polling never evicts code definitions.
        target = max_turns
        chosen = {unit.index for unit in substantive[-cfg.min_recent_turns:]}
        scopes = goal.path_ids | {"global"}
        state = self.store.state
        cited: set[int] = set()
        for section in ("facts", "questions", "failures"):
            for item in state[section]:
                if item.get("status") in {"invalid", "resolved", "dropped"} or item.get("scope") not in scopes:
                    continue
                cited.update(step for ref in item.get("evidence_refs") or [] if (step := ref_step(ref)))
        for unit in reversed(substantive):
            if len(chosen) >= target:
                break
            if unit.step in cited:
                chosen.add(unit.index)
        for unit in reversed(substantive):
            if len(chosen) >= target:
                break
            chosen.add(unit.index)
        self._ws_floor = turns[-1].index + 1
        self._ws_kept = chosen
        return [unit for unit in turns if unit.index in chosen]

    def _archive_lines(self, chosen: list[Unit], evicted: list[Unit], step: int) -> list[tuple[int | None, str]]:
        """Every recorded step outside the working set, from history (R-17).

        History-backed lines survive Action message rebuilds and resumes; turns
        without a step label fall back to their message summary.
        """
        shown = {unit.step for unit in chosen}
        history = self.store.resolver.history
        rows = {n: text for n, text in (history.summaries(step, skip_tools=CONTROL_TOOLS) if history else {}).items()
                if n not in shown}
        lines: list[tuple[int | None, str]] = [(n, f"step {n} · {text} · step:{n}") for n, text in sorted(rows.items())]
        lines += [(None, f"step ? · {_turn_summary(unit)}") for unit in evicted
                  if unit.step is None or (unit.step not in rows and unit.step not in shown)]
        return lines

    @staticmethod
    def _render_archive(lines: list[tuple[int | None, str]], collapsed: int, first: int | None,
                        last: int | None) -> str:
        if not lines and not collapsed:
            return ""
        out = [ARCHIVE_TAG]
        if collapsed:
            span = f"step {first}–{last}" if first is not None else "更早"
            out.append(f"{span}：已归档 {collapsed} 个回合，按 step:N 用 context_resource_read 回读")
        out += [line for _, line in lines]
        out.append("[/ARCHIVE INDEX]")
        return "\n".join(out)

    async def build(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        model: str,
        context_window_tokens: int,
        requested_output_tokens: int,
        configured_input_cap: int | None = None,
        task_epoch: int = 1,
        iteration: int = 0,
        recovery: bool = False,
        context_items: list[ContextItem] | None = None,
        suppressed_markers: set[str] | None = None,
    ) -> CompiledContext:
        budget_cfg = self.config.budget
        step = max(0, int(iteration))
        hard = hard_input_budget(context_window_tokens, requested_output_tokens, configured_input_cap,
                                 settings=budget_cfg, recovery_discount=0.05 if recovery else 0.0)
        tool_tokens, _ = estimate_context_tokens(self.provider, model, [], tools)
        message_budget = max(256, hard - tool_tokens)
        goal = self.sources.goal_view()

        systems, session, units = split_units(messages)
        turns = [unit for unit in units if unit.kind == "turn"]
        ws_cfg = self.config.working_set
        target_max_turns = resolve_working_set_max_turns(
            context_window_tokens,
            ws_cfg.max_turns,
            min_recent_turns=ws_cfg.min_recent_turns,
            hard_cap=ws_cfg.max_turns_cap,
        )
        if self.scheduler is not None and hasattr(self.scheduler, "early_steps"):
            self.scheduler.early_steps = max(4, min(24, target_max_turns // 2))
        selected = self._select(turns, goal, max_turns=target_max_turns)
        evicted = [unit for unit in turns if unit not in selected]
        curated_through = self.store.state["curation"]["curated_through_step"]
        if self.scheduler is not None and any(
            unit.step is not None and unit.step > curated_through and not _is_running_poll(unit)
            for unit in evicted
        ):
            self.scheduler.request("E-7", f"{len(evicted)} turns leave the working set", step)
            await self.scheduler.maybe_run(step)
        uncurated_eviction = any(
            unit.step is not None and unit.step > self.store.state["curation"]["curated_through_step"]
            and not _is_running_poll(unit)
            for unit in evicted
        )

        # Context items and trailing notices become focus-card data (R-19/R-20).
        advisory, notices, instruction, guidance_policy = "", [], goal.instruction, ""
        internal_policy = self.sources.internal_policy()
        for item in sorted(context_items or [], key=lambda item: -item.priority):
            if item.item_id == "action.current_goal":
                intent = (item.metadata or {}).get("capability_intent") or {}
                instruction = str(intent.get("instruction") or instruction)
                lease = item.content.removeprefix("[ACTION LEASE]\n")
                try:
                    lease_data = {k: v for k, v in json.loads(lease).items()
                                  if k not in {"instruction", "root_goal", "internal_effective_task"}}
                    guidance_policy = str(lease_data.pop("goal_guidance_policy", "") or "")
                    notices.append(_lease_notice(lease_data))
                except (ValueError, AttributeError):
                    notices.append(item.content)
            elif item.item_id == "action.resolved_consultation":
                advisory = item.content
            elif item.item_id == "action.internal_task_policy":
                internal_policy = item.content
            else:
                notices.append(item.content)
        last_turn = max((unit.index for unit in turns), default=-1)
        trailing = {}
        for unit in units:
            if unit.kind == "notice" and unit.index > last_turn:
                trailing[unit.notice_kind] = _content_text(unit.messages[0])
        if trailing.get("goal_dispatch") and not instruction:
            instruction = trailing.pop("goal_dispatch")
        trailing.pop("goal_dispatch", None)
        notices += list(trailing.values())
        goal.instruction = instruction

        # S1 + S2 (non-degradable prefix)
        s1_parts = [_content_text(session[prefix]) for prefix in _S1_PREFIXES if prefix in session]
        if internal_policy:
            s1_parts.append(internal_policy)
        if guidance_policy:  # the same text every step: stable prefix, not the focus card
            s1_parts.append(f"[GOAL GUIDANCE POLICY]\n{guidance_policy}\n[/GOAL GUIDANCE POLICY]")
        anchor = render_anchor(self.store.state, budget_cfg.anchor_max_tokens, self._externalize)
        focus = render_focus_card(self.store.state, goal, advisory=advisory, notices=notices,
                                  max_tokens=budget_cfg.focus_card_max_tokens)
        limits = ViewLimits(**self.config.view.model_dump())
        experience = self.sources.experience(goal)
        if experience and tokens(experience) > budget_cfg.experience_max_tokens:
            keep = int(len(experience) * budget_cfg.experience_max_tokens / tokens(experience))
            experience = experience[:keep] + "\n（另有经验未展示）"

        # Working set: chronological units from the first selected turn on, plus
        # any human turn; earlier non-turn units only survive if human (R-12).
        first_selected = min((unit.index for unit in selected), default=last_turn + 1)
        result_limit = max(256, int(message_budget * budget_cfg.single_result_ratio))

        def body_messages(chosen: list[Unit]) -> list[dict[str, Any]]:
            chosen_ids = {unit.index for unit in chosen}
            out: list[dict[str, Any]] = []
            for unit in units:
                if unit.kind == "turn" and unit.index in chosen_ids:
                    out.append(unit.messages[0])
                    out += [self._shrink_result(m, result_limit) for m in unit.messages[1:]]
                elif unit.kind == "human" or (unit.kind == "say" and unit.index >= first_selected):
                    out += unit.messages
            return out

        prefix_text = "\n\n".join([*s1_parts, anchor])
        fixed_tokens = tokens(prefix_text) + tokens(focus) + sum(
            tokens(_content_text(m)) for m in systems)
        archive_budget = int(message_budget * budget_cfg.archive_index_ratio)
        state_budget = int(message_budget * budget_cfg.state_view_ratio)
        world = self.sources.world(goal)
        world_budget = int(message_budget * self.world_ratio)
        if world and tokens(world) > world_budget:
            world = world[:int(len(world) * world_budget / tokens(world))] + "\n（另有记忆未展示，可用 mem_query 查询）"
        archive_lines = self._archive_lines(selected, evicted, step)
        collapsed, first_c, last_c = 0, None, None
        # The index grows one line per step; keep it within its own budget even when the whole
        # request still fits, so it never crowds the working set (run 0e62b7 hit the hard limit).
        while archive_lines and archive_lines[0][0] is not None and archive_lines[0][0] <= self._archive_cut:
            cut = archive_lines.pop(0)
            collapsed += 1
            first_c = cut[0] if first_c is None else first_c
            last_c = cut[0]
        over = sum(tokens(line) for _, line in archive_lines) - archive_budget
        if over > 0:  # fold down to half the budget at once: the index head then holds for many steps
            over += archive_budget // 2
        while archive_lines and over > 0 and archive_lines[0][0] is not None:
            cut = archive_lines.pop(0)
            over -= tokens(cut[1])
            collapsed += 1
            first_c = cut[0] if first_c is None else first_c
            last_c = cut[0]

        self._archive_cut = max(self._archive_cut, last_c or 0)

        def assemble(chosen: list[Unit]) -> tuple[list[dict[str, Any]], str, str]:
            archive = self._render_archive(archive_lines, collapsed, first_c, last_c)
            state_view = render_state_view(self.store.state, goal, step=step, limits=limits,
                                           max_tokens=state_budget, experience=experience, world=world)
            head = "\n\n".join(part for part in (prefix_text, archive) if part)
            view = [*systems, {"role": "user", "content": head}, *body_messages(chosen),
                    {"role": "user", "content": state_view + "\n\n" + focus}]
            return _merge_adjacent_users(view), archive, state_view

        chosen = list(selected)
        view, archive, state_view = assemble(chosen)
        actions: list[str] = []
        mandatory = set(id(unit) for unit in chosen[-self.config.working_set.min_recent_turns:])
        while True:
            total, _ = estimate_context_tokens(self.provider, model, view, tools)
            if total <= hard:
                break
            if archive_lines and tokens(archive) > archive_budget:  # ① collapse archive index
                cut = archive_lines.pop(0)
                collapsed += 1
                first_c = cut[0] if first_c is None else first_c
                last_c = cut[0]
                actions.append("archive_collapse")
            elif state_budget > 512 and tokens(state_view) >= state_budget // 2:  # ② trim state view
                state_budget = state_budget // 2
                actions.append("state_trim")
            else:  # ③ oldest non-mandatory turn leaves the working set
                victim = next((unit for unit in chosen if id(unit) not in mandatory), None)
                if victim is None:
                    raise ContextBuildError(
                        "static_context_overflow",
                        f"mandatory context needs {total} tokens; limit={hard} "
                        f"(fixed≈{fixed_tokens}, tools={tool_tokens})",
                    )
                chosen.remove(victim)
                archive_lines = [row for row in self._archive_lines(chosen, [], step)
                                 if first_c is None or row[0] is None or row[0] > last_c
                                 or row[0] == victim.step]
                actions.append("turn_to_archive")
            view, archive, state_view = assemble(chosen)

        prefix_stable = self._last_prefix == prefix_text
        self._last_prefix = prefix_text
        self.last_record = {
            "timestamp": utc_now_iso(), "step": step, "compiler": self.compiler_id,
            "ledger_version": self.store.state["version"], "focus_goal_id": goal.focus_id,
            "hard_input_limit": hard, "total_tokens": total, "tool_tokens": tool_tokens,
            "segments": {"prefix": tokens(prefix_text), "archive": tokens(archive),
                         "state": tokens(state_view), "focus": tokens(focus)},
            "working_set_steps": [unit.step for unit in chosen],
            "working_set_max_turns": target_max_turns,
            "archived_steps": [row[0] for row in archive_lines], "collapsed_turns": collapsed,
            "degrade_actions": actions, "prefix_stable": prefix_stable,
            "uncurated_eviction": uncurated_eviction,
        }
        if self.config.include_manifest_content:
            self.last_record["messages"] = view
        try:
            with (self.run_dir / "context_manifests.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(self.last_record, ensure_ascii=False, default=str) + "\n")
        except OSError:
            logger.exception("Could not write context manifest")
        try:  # what the dashboard's /context page shows: the latest request's S5 and S6
            atomic_write_text(self.run_dir / CONTEXT_VIEW_FILE, json.dumps(
                {**{k: v for k, v in self.last_record.items() if k != "messages"},
                 "state_view": state_view, "focus_card": focus}, ensure_ascii=False, default=str))
        except OSError:
            logger.exception("Could not write context view")
        return CompiledContext(messages=view, items=list(context_items or []), compiler_id=self.compiler_id,
                               hard_input_limit=hard, post_tokens=total,
                               strategy_versions=("focus-context-v3",))


def _lease_notice(lease: dict[str, Any]) -> str:
    """The Action lease as one readable notice instead of its raw JSON (run 693ab8: 3.7k chars).

    The rolling discussion it may carry repeats exchanges the agent already saw; only the
    latest Goal reply is kept. Ids and fields this view does not know stay visible as data.
    """
    lease = dict(lease)
    lease.pop("task_id", None)
    lease.pop("historical_exchange_note", None)
    line = f"Goal 授权：当前目标 {lease.pop('goal_id', '?')}"
    if (exchange := lease.pop("current_exchange_id", None)) is not None:
        kind = lease.pop("current_reply_kind", "")
        kind = {"suggestion": "建议", "question": "提问", "analysis": "分析"}.get(kind, kind or "回复")
        line += f"；按交流 #{exchange}（{kind}）执行，更早的交流只是背景，不是新的行动条件"
    lease.pop("current_reply_kind", None)
    if latest := _latest_goal_reply(str(lease.pop("consultation_context", "") or "")):
        line += f"\n最近一次 Goal 回复（历史，以新回执为准）：{latest}"
    if lease:
        line += "\n其他授权字段：" + json.dumps(lease, ensure_ascii=False)
    return line


def _latest_goal_reply(discussion: str, limit: int = 300) -> str:
    start, end = discussion.find("{"), discussion.rfind("}")
    try:
        exchanges = json.loads(discussion[start:end + 1]).get("recent_exchanges") or []
    except (ValueError, AttributeError):
        exchanges = []
    reply = next((row for row in reversed(exchanges) if row.get("goal_reply")), None)
    text = f"step:{reply.get('as_of_step')} {reply['goal_reply']}" if reply else discussion.strip()
    return text if len(text) <= limit else text[:limit] + "…"


def _merge_adjacent_users(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Providers reject consecutive user turns; join them without moving anything."""
    merged: list[dict[str, Any]] = []
    for message in messages:
        if (merged and message.get("role") == "user" and merged[-1].get("role") == "user"
                and isinstance(message.get("content"), str) and isinstance(merged[-1].get("content"), str)):
            merged[-1] = {**merged[-1], "content": merged[-1]["content"] + "\n\n" + message["content"]}
        else:
            merged.append(message)
    return merged
