"""Render the focus-projected state view and focus card (PRD §5.4.3–§5.4.4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ponytail: the ledger view still hides MUD map wording in every environment; pass the store's
# layer here if a non-MUD environment needs exits in its view.
from sn_agent.runtime.world_memory.envs.mud import map_text
from sn_agent.utils.helpers import estimate_message_tokens

ANCHOR_TAG = "[USER INSTRUCTION ANCHOR]"
ARCHIVE_TAG = "[ARCHIVE INDEX]"
STATE_TAG = "[TASK STATE]"
FOCUS_TAG = "[FOCUS]"
MEMORY_POLICY_TAG = "[TASK MEMORY POLICY]"
VIEW_TAGS = (ANCHOR_TAG, ARCHIVE_TAG, STATE_TAG, FOCUS_TAG, MEMORY_POLICY_TAG)
EXPERIENCE_PREFACE = "以下是历史经验，仅供参考；与当前证据冲突时以当前证据为准。"


def tokens(text: str) -> int:
    return estimate_message_tokens({"role": "user", "content": text})


@dataclass(slots=True)
class GoalView:
    """What the renderer needs from the goal tree; Goal-less runs use ``root``."""

    focus_id: str = "root"
    path: list[dict[str, str]] = field(default_factory=list)   # root → focus
    others: list[dict[str, str]] = field(default_factory=list)  # nodes off the focus path
    criteria: list[dict[str, Any]] = field(default_factory=list)  # {key, target, label}
    instruction: str = ""

    @property
    def path_ids(self) -> set[str]:
        return {node["goal_id"] for node in self.path} or {self.focus_id}


@dataclass(slots=True)
class ViewLimits:
    max_branch_facts: int = 100
    max_global_facts: int = 80
    max_completed_facts: int = 100
    max_failures: int = 40
    max_questions: int = 10


def _refs(item: dict[str, Any]) -> str:
    refs = ", ".join(item.get("evidence_refs") or [])
    return f" · 证据 {refs}" if refs else ""


def _fact_line(fact: dict[str, Any]) -> str:
    # No "可能过期" tag: nearly every fact earned it and it made static clues (an NPC's directions)
    # look discountable; the evidence step numbers already tell the age.
    return f"  {fact['id']} {fact['text']}{_refs(fact)}"


def ends_first(newest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Newest and oldest alternately: trimming then drops the middle of the run.

    The earliest global facts are the rules found while researching the task (run 0e62b7 lost
    the grandmaster rules to newer observations); the newest are what the agent is acting on.
    """
    out, lo, hi = [], 0, len(newest) - 1
    while lo <= hi:
        out.append(newest[lo])
        if lo != hi:
            out.append(newest[hi])
        lo, hi = lo + 1, hi - 1
    return out


def _completed_facts(facts: list[dict[str, Any]], goal_ids: list[str], cap: int) -> list[dict[str, Any]]:
    """Newest facts of each completed branch, taken in turns so no branch crowds out the others."""
    queues = [[f for f in facts if f["scope"] == goal_id] for goal_id in goal_ids]
    picked: list[dict[str, Any]] = []
    while len(picked) < cap and any(queues):
        for queue in queues:
            if queue and len(picked) < cap:
                picked.append(queue.pop(0))
    return picked


def _memory_note(item: dict[str, Any]) -> str:
    mem = next((ref for ref in item.get("evidence_refs") or [] if ref.startswith("mem:")), None)
    return f"（来自记忆 {mem}，未经本次验证）" if item.get("source") == "memory" and mem else ""


def _memory_excerpt(state: dict[str, Any], fact: dict[str, Any], path_ids: set[str]) -> str:
    """Receipts for the current branch are shown inline (bounded); others stay a pointer."""
    if fact.get("source") != "memory" or fact["scope"] not in path_ids:
        return ""
    mem = next((ref[4:] for ref in fact.get("evidence_refs") or [] if ref.startswith("mem:")), None)
    excerpt = (state["memory_queries"].get(mem) or {}).get("excerpt") if mem else ""
    return ("\n    回执摘录：" + excerpt.replace("\n", "\n    ")) if excerpt else ""


def render_anchor(state: dict[str, Any], max_tokens: int, externalize=None) -> str:
    """S2: every anchor entry verbatim; overflow is cut with a resource reference (R-14)."""
    lines, used = [ANCHOR_TAG], 0
    for item in state["anchor"]:
        label = "原始任务" if item["kind"] == "task" else f"第 {item['step']} 步补充"
        text = item["text"]
        cost = tokens(text)
        if used + cost > max_tokens and externalize is not None:
            keep = max(0, int(len(text) * max(0, max_tokens - used) / max(cost, 1)))
            ref = externalize(text)
            text = text[:keep] + f"…（全文见 res:{ref}，必须先读完整文再行动）"
            cost = tokens(text)
        used += cost
        lines.append(f"{item['id']}（{label}）：{text}")
    if len(lines) == 1:
        lines.append("（尚未登记用户指令）")
    lines.append("[/USER INSTRUCTION ANCHOR]")
    return "\n".join(lines)


def render_state_view(
    state: dict[str, Any],
    goal: GoalView,
    *,
    step: int,
    limits: ViewLimits,
    max_tokens: int,
    experience: str = "",
    world: str = "",
) -> str:
    """S5 in fixed section order; trims optional sections in R-18 order when over budget."""
    path_ids = goal.path_ids
    live = [fact for fact in state["facts"] if fact["status"] != "invalid"]
    newest = sorted(live, key=lambda fact: fact["confirmed_step"], reverse=True)
    branch = [f for f in newest if f["status"] == "verified" and f["scope"] in path_ids]
    # Room descriptions sit in the map, which mem_query routes over: in learn3 宗师 they were 84
    # of 381 global facts, each run worded anew.
    glob = ends_first([f for f in newest if f["status"] == "verified" and f["scope"] == "global"
                       and not map_text(f["text"])])
    # Later goals build on what finished branches established; hiding it made the agent re-read logs.
    completed_ids = [n["goal_id"] for n in goal.others if n["status"] == "completed"]
    done = [f for f in newest if f["status"] == "verified" and f["scope"] in set(completed_ids)]
    assumed = [f for f in newest if f["status"] == "assumed" and f["scope"] in path_ids | {"global"}]
    questions = [q for q in state["questions"]
                 if q["status"] == "open" and (q.get("lead") or q["scope"] in path_ids | {"global"})]
    failures = sorted((x for x in state["failures"] if x["scope"] in path_ids | {"global"}),
                      key=lambda x: x["last_step"], reverse=True)

    caps = {
        "others": len(goal.others),
        "experience": 1 if experience else 0,
        "world": 1 if world else 0,
        "completed": limits.max_completed_facts,
        "failures": limits.max_failures,
        "global": limits.max_global_facts,
        "branch": limits.max_branch_facts,
    }
    floors = {"others": 0, "experience": 0, "world": 0, "completed": 10, "failures": 3, "global": 5, "branch": 10}

    def build() -> str:
        out = [STATE_TAG]
        if goal.path:
            chain = " → ".join(f"{node['goal_id']}「{node['description']}」[{node['status']}]" for node in goal.path)
            out.append(f"目标路径：{chain}")
        interpretations = [i for i in state["interpretations"]
                           if i["status"] == "active" and (not i.get("goal_id") or i["goal_id"] in path_ids)]
        if interpretations:
            out.append("解读：")
            out += [f"  {i['id']}（对应 {', '.join(r.replace('user:', 'U') for r in i['anchor_refs'])}）：{i['text']}"
                    for i in interpretations]
        criteria = criteria_lines(state, goal)
        if criteria:
            out.append("完成判据与读数：")
            out += [f"  {line}" for line in criteria]
        sections = [
            ("已验证事实（当前分支）：", [_fact_line(f) for f in branch], "branch"),
            ("全局事实：", [_fact_line(f) for f in glob], "global"),
        ]
        for title, rows, key in sections:
            shown = rows[: caps[key]]
            if shown:
                out.append(title)
                out += shown
                if len(rows) > len(shown):
                    out.append(f"  另有 {len(rows) - len(shown)} 条未展示，可用 F 编号或 step: 引用回读")
        shown = _completed_facts(done, completed_ids, caps["completed"])
        if shown:
            out.append("已完成分支的事实（可直接沿用，不必回读日志）：")
            out += [f"  {f['id']} [{f['scope']}] {f['text']}{_refs(f)}" for f in shown]
            if len(done) > len(shown):
                out.append(f"  另有 {len(done) - len(shown)} 条未展示，可用 F 编号或 step: 引用回读")
        pending = [f"  {f['id']} {f['text']}{_memory_note(f)}{_refs(f)}" + _memory_excerpt(state, f, path_ids)
                   for f in assumed]
        pending += [f"  {q['id']} {'[线索] ' if q.get('lead') else ''}{q['text']}"
                    for q in sorted(questions, key=lambda q: not q.get("lead"))]
        if pending:
            out.append("待验证：")
            out += pending[: limits.max_questions]
        rows = [f"  {x['id']} {x.get('description') or x['summary']}"
                f" · {'重复' if x.get('kind') == 'repeat' else '已失败'} {x['count']} 次"
                f" · {', '.join(x['evidence_refs'][-3:])}" for x in failures]
        shown = rows[: caps["failures"]]
        if shown:
            out.append("已失败或重复（勿原样重复）：")
            out += shown
            if len(rows) > len(shown):
                out.append(f"  另有 {len(rows) - len(shown)} 条未展示")
        if experience and caps["experience"]:
            out += ["适用经验（参考）：", EXPERIENCE_PREFACE, experience]
        if world and caps["world"]:
            out += ["历史世界知识（跨运行记忆，参考）：", world]
        others = goal.others[: caps["others"]]
        if others:
            counts = {}
            for fact in live:
                counts[fact["scope"]] = counts.get(fact["scope"], 0) + 1
            out.append("其他分支：")
            out += [f"  {n['goal_id']}「{n['description']}」[{n['status']}]，有 {counts.get(n['goal_id'], 0)} 条事实"
                    for n in others]
        out.append("[/TASK STATE]")
        return "\n".join(out)

    # Caps are generous; the token budget decides. Sections shrink in R-18 order, each to the
    # most rows that still fit, so an over-budget view loses its oldest rows, not whole sections.
    # ponytail: recency is the only ranking (global facts keep both ends, see ends_first);
    # the curator merging duplicates is what keeps the ledger within budget.
    text = build()
    for key in ("others", "experience", "world", "completed", "failures", "global", "branch"):
        if tokens(text) <= max_tokens:
            break
        lo, hi = floors[key], caps[key]
        while lo < hi:
            caps[key] = (lo + hi + 1) // 2
            if tokens(build()) <= max_tokens:
                lo = caps[key]
            else:
                hi = caps[key] - 1
        caps[key] = lo
        text = build()
    return text


def criteria_lines(state: dict[str, Any], goal: GoalView, *, unmet_only: bool = False) -> list[str]:
    lines = []
    for criterion in goal.criteria:
        key = criterion.get("key")
        reading = state["readings"].get(key) or {}
        met = criterion.get("satisfied") or reading.get("satisfied")
        if unmet_only and met:
            continue
        value = reading.get("value", criterion.get("observed_value"))
        label = criterion.get("label") or key
        if value is None:  # never read: a "当前 None · 连续 693 步未变" line only misleads
            if met:
                lines.append(f"{label}：已达成")
            continue
        stale = f" · 连续 {reading['unchanged_steps']} 步未变" if reading.get("unchanged_steps") else ""
        target = criterion.get("target_text") or reading.get("target") or ""
        lines.append(f"{label}：当前 {value!r}（目标 {target}）{stale}")
    return lines


def render_focus_card(
    state: dict[str, Any],
    goal: GoalView,
    *,
    advisory: str = "",
    notices: list[str] | None = None,
    max_tokens: int = 800,
) -> str:
    """S6, always the last block of the request (R-19…R-21)."""
    focus_node = goal.path[-1] if goal.path else {"goal_id": goal.focus_id, "description": goal.instruction}
    notes = state["focus_notes"].get(goal.focus_id) or state["focus_notes"].get("__latest__") or {}
    exclusions = notes.get("exclusions") or []
    advisory = advisory or notes.get("advisory") or ""
    lines = [FOCUS_TAG, f"当前焦点：{focus_node['goal_id']}「{focus_node['description']}」"]
    if goal.instruction and goal.instruction.strip() != focus_node["description"].strip():
        lines.append(f"本段要做：{goal.instruction}")
    # The focus goal is its own standard; met task-level criteria stay in [TASK STATE] only.
    lines.append("完成判据：" + "；".join(["当前焦点达成，由回执证实", *criteria_lines(state, goal, unmet_only=True)]))
    lines.append("此刻不做：" + ("；".join(exclusions) if exclusions else "无特别限制"))
    # Clues the environment itself gave (an NPC's directions) sat unread in [TASK STATE] for 130 steps.
    # Any goal's open lead shows: a clue filed under a finished goal vanished on the focus switch (d409f5).
    leads = [q for q in reversed(state["questions"]) if q.get("lead") and q["status"] == "open"][:3]
    if leads:
        lines.append("待追线索：" + "；".join(f"{q['id']} {q['text']}" for q in leads))
    notices = [notice for notice in notices or [] if notice.strip()]
    notice_text = ("框架通知：\n" + "\n".join(notices)) if notices else ""
    if advisory:
        # Protocol notices are never cut; only the advisory yields to the budget (R-21).
        budget = max_tokens - tokens("\n".join(lines)) - 16
        if tokens(advisory) > budget:
            keep = max(0, int(len(advisory) * max(budget, 0) / max(tokens(advisory), 1)))
            advisory = advisory[:keep] + "…（已截断）"
        lines.append(f"Goal 建议：{advisory}")
    return "\n".join(part for part in ("\n".join(lines), notice_text, "[/FOCUS]") if part)
