"""Goal reports and evidence references without automatic trajectory replay."""
from collections import Counter
import json
from dataclasses import asdict, replace

from sn_agent.runtime.context_evidence_view import (
    ACTION_HANDOFF_EVIDENCE_POLICY,
    CONTROL_VIEW_POLICY,
    EVIDENCE_POLICY,
    claim_view,
    environment_session_view,
    statement_excerpt,
)
from sn_agent.runtime.goal.discussion_history import (
    discussion_history,
    discussion_input_view,
    discussion_text_view,
)
from sn_agent.runtime.goal.evidence_lookup import report_execution_context
from sn_agent.runtime.goal.observer_pins import ObserverPins
from sn_agent.runtime.ledger.store import goal_ledger_view
from sn_agent.utils.redaction import redact_tree


def build_goal_context(goal_agent, observation, *, compact=False, ask_context=None, user_reply=None):
    # Keep the durable observation untouched. Both normal review and recovery
    # use the report; the background observer adds its own fresh trajectory.
    extras = dict(observation.extras)
    extras.update(environment_session_view(extras))
    if extras.get("report_kind") == "handoff":
        extras["summary_origin"] = (
            "Action handoff 汇总；它不是另一条原始环境回执，但在附有框架已验证的本轮引用、"
            "轻量抽查一致且没有反证时应默认采信。原文可按 report_id 回读 observations.jsonl。"
        )
    else:
        extras["summary_origin"] = (
            "Action 讨论或进度陈述；不是 handoff 完成声明，也不是另一条原始环境回执。"
            "原文可按 report_id 回读 observations.jsonl。"
        )
    # v3: the task state ledger replaces Action's working memory (§5.7.2).
    for key in ("working_memory", "working_memory_provenance", "working_memory_as_of_step",
                "working_memory_source_run"):
        extras.pop(key, None)
    recent = extras.pop("recent_evidence", None)
    extras.update(report_execution_context(goal_agent, observation))
    if recent is not None:
        extras["trajectory_archive"] = {
            "omitted_steps": len(recent) if isinstance(recent, list) else None,
            "sources": ["history.jsonl"],
            "note": (
                "本次未自动附带近期完整轨迹。正式验收采用 Action handoff 轻量核验："
                "已验证的本轮引用加少量一致样本通常足够，不需要重放全部轨迹；"
                "仅在缺少引用、出现冲突或反证时按步号或关键词检索原始记录。"
            ),
        }
    summary = claim_view(observation.summary)
    if "<tool_call" in summary.lower():
        extras["summary_origin"] = "Action 普通文本，不是已执行工具记录；原文按 report_id 回读 observations.jsonl。" + EVIDENCE_POLICY
        summary = statement_excerpt(summary)
    observation = replace(observation, extras=extras, summary=summary)
    if compact or str(observation.report_id).startswith("progress-"):
        from sn_agent.runtime.goal.compact_context import build_goal_context as compact_context
        task = goal_agent.handoff.active_authorization
        data = json.loads(compact_context(goal_agent, observation, compact=True,
                                         ask_context=ask_context, user_reply=user_reply))
        data["task_requirements"] = goal_agent.runtime.requirements.to_dict()
        data["input_source_policy"] = CONTROL_VIEW_POLICY
        data["discussion_history"] = discussion_input_view(data["discussion_history"])
        data["communications"] = goal_agent.handoff.communications.snapshot(
            task.task_id if task else None, max_exchanges=6,
        )
        _attach_ledger(data, goal_agent, observation)
        return json.dumps(redact_tree(data), ensure_ascii=False)
    # Preserve the existing task/tree/report policy apart from trajectory replay.
    task = goal_agent.handoff.active_authorization
    internal_policy = goal_agent.runtime.internal_task_policy
    root_goal = goal_agent.runtime.tree.get(goal_agent.runtime.tree.root_id).description
    data = {"current_task": asdict(task) if task else None,
            "internal_task_policy": internal_policy,
            "internal_effective_task": (
                root_goal + "\n\n" + internal_policy if internal_policy else ""
            ),
            "task_requirements": goal_agent.runtime.requirements.to_dict(),
            "goal_tree": _bounded_goal_tree_dict(
                goal_agent.runtime.tree,
                task.goal_id if task else goal_agent.runtime.tree.focused_goal_id,
            ),
            "observation": observation.to_dict(),
            "verified_evidence": list(observation.verified_refs),
            "ask": asdict(ask_context) if ask_context else None}
    if user_reply is not None:
        data["user_reply"] = user_reply
    data["discussion_history"] = discussion_history(
        goal_agent.state_path.parent if goal_agent.state_path else None,
        task.goal_id if task else goal_agent.runtime.tree.focused_goal_id)
    data["discussion_history"] = discussion_input_view(data["discussion_history"])
    data["input_source_policy"] = CONTROL_VIEW_POLICY
    data["completion_review_policy"] = ACTION_HANDOFF_EVIDENCE_POLICY
    data["communications"] = goal_agent.handoff.communications.snapshot(task.task_id if task else None)
    if data["current_task"] and data["current_task"].get("consultation_context"):
        data["current_task"]["consultation_context"] = discussion_text_view(data["current_task"]["consultation_context"])
    _attach_ledger(data, goal_agent, observation)
    return json.dumps(redact_tree(data), ensure_ascii=False)


GOAL_TREE_COMPACT_NODE_THRESHOLD = 24
GOAL_TREE_COMPACT_CHAR_THRESHOLD = 120_000
GOAL_TREE_RECENT_TERMINAL_SHOWN = 6
GOAL_TREE_EVIDENCE_EXCERPT_LIMIT = 1_500


def _bounded_goal_tree_dict(tree, focus_id):
    """Return full tree.to_dict() for small trees; fold older completed nodes for large trees.

    Authoritative tree state in goal_state.json is never mutated; only the model
    input projection omits historical terminal nodes beyond the recent window.
    """
    full = tree.to_dict()
    nodes = tree.all_goals()
    if len(nodes) <= GOAL_TREE_COMPACT_NODE_THRESHOLD:
        serialized = json.dumps(full, ensure_ascii=False)
        if len(serialized) <= GOAL_TREE_COMPACT_CHAR_THRESHOLD:
            return full

    branch = tree.active_chain(focus_id) if focus_id else []
    branch_ids = {node.goal_id for node in branch}
    by_id = {node.goal_id: node for node in nodes}
    live_ids = branch_ids | {tree.root_id} | {
        node.goal_id for node in nodes if node.status in {"open", "blocked"}
    }
    for goal_id in tuple(live_ids):
        parent = by_id[goal_id].parent_id if goal_id in by_id else None
        while parent and parent not in live_ids and parent in by_id:
            live_ids.add(parent)
            parent = by_id[parent].parent_id

    historical = sorted(
        (node for node in reversed(nodes) if node.goal_id not in live_ids),
        key=lambda node: (node.parent_id in branch_ids, node.updated_at),
        reverse=True,
    )[:GOAL_TREE_RECENT_TERMINAL_SHOWN]
    selected_ids = live_ids | {node.goal_id for node in historical}
    archived = [node for node in nodes if node.goal_id not in selected_ids]

    projected_nodes = []
    for raw_node in full.get("nodes", []):
        gid = raw_node.get("goal_id")
        if gid not in selected_ids:
            continue
        node_copy = dict(raw_node)
        evidence = node_copy.get("evidence")
        if isinstance(evidence, list) and evidence:
            trimmed = []
            for item in evidence[-4:]:
                text = str(item)
                if len(text) > GOAL_TREE_EVIDENCE_EXCERPT_LIMIT:
                    text = text[:GOAL_TREE_EVIDENCE_EXCERPT_LIMIT] + " [截断；完整内容见 goal_state.json]"
                trimmed.append(text)
            node_copy["evidence"] = trimmed
        projected_nodes.append(node_copy)

    bounded = dict(full)
    bounded["nodes"] = projected_nodes
    bounded["goal_tree_summary"] = {
        "total": len(nodes),
        "included": len(projected_nodes),
        "omitted_terminal_goals": len(archived),
        "omitted_status_counts": dict(Counter(node.status for node in archived)),
        "all_open_and_blocked_goals_included": True,
        "full_tree_source": "goal_state.json",
    }
    return bounded


PROCEDURE_NOTE = ("历史流程经验：以前的运行里同类子目标的做法，按当前目标、它的上级、其他目标的顺序排列；"
                  "每条附前置条件与本次账本里相关的角色读数、尝试与成功次数、成功时用的步数。"
                  "记忆只是参考，以本次回执为准。")


def _procedure_goals(tree, focus_id):
    """Current goal first, then its ancestors nearest first, other open goals, the root last.

    Each goal gets k procedures and the list is cut at 6: in tree order the root and early
    branches took every slot (learn14 厨娘: still 建号 first at the last review; 承硕's long run:
    建号 in all 84 reviews while training 基本拳脚).
    """
    chain = [n for n in reversed(tree.active_chain(focus_id)) if not n.is_terminal()] if focus_id else []
    ids = {n.goal_id for n in chain}
    rest = [n for n in tree.all_goals() if not n.is_terminal() and n.goal_id not in ids]
    ordered = chain + rest
    root = [n for n in ordered if n.goal_id == tree.root_id]
    return [n.description for n in ordered if n.goal_id != tree.root_id] + [n.description for n in root]


def _attach_procedures(data, goal_agent, run_dir):
    world = getattr(goal_agent.runtime, "world_memory", None)
    if world is None or run_dir is None:
        return
    try:
        ledger = json.loads((run_dir / "ledger.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        ledger = {}
    task = goal_agent.handoff.active_authorization
    tree = goal_agent.runtime.tree
    goals = _procedure_goals(tree, task.goal_id if task is not None else tree.focused_goal_id)
    try:
        procedures = world.procedures_for(goals, ledger, k=2)[:6]
    except Exception:  # noqa: BLE001 - review goes on without memory
        return
    if procedures:
        data["procedure_memory"] = {"note": PROCEDURE_NOTE, "items": procedures}
        world.log_goal_procedures(goals, procedures)


GOAL_COSTS_NOTE = ("各子目标花了多少步和分钟（自身当焦点的部分；含子目标的合计）和它留下的最后一条进度事实，"
                   "优先保留最近子目标以及早期有投入或进度事实的目标，按建立顺序排列。只是事实，取舍由你决定。")
GOAL_COSTS_SHOWN = 12
GOAL_COSTS_RECENT = 8


def goal_costs(tree, ledger_state):
    """What each sub-goal cost and what it left. The ledger view drops the middle of a long run's
    facts, so an early goal's yield fell out of sight (宗师 long run: 打铁 经验 1145→1421 in a few
    dozen steps, then 300 steps looking for the 四大宗师 with 经验 +0)."""
    progress: dict[str, tuple[int, str]] = {}
    for idx, fact in enumerate(ledger_state.get("facts", [])):
        if fact.get("kind") == "progress" and fact.get("status") == "verified":
            scope = fact.get("scope")
            if scope:
                progress[scope] = (idx, fact["text"])
    goals = [n for n in tree.all_goals() if n.goal_id != tree.root_id]
    goals.sort(key=lambda n: int("".join(filter(str.isdigit, n.goal_id)) or 0))
    entries = []
    for order, node in enumerate(goals):
        family = [node, *tree._descendants(node.goal_id)]
        own, total = tree.spent_steps(node), sum(tree.spent_steps(n) for n in family)
        minutes, total_minutes = (round(seconds / 60) for seconds in
                                  (tree.spent_seconds(node), sum(tree.spent_seconds(n) for n in family)))
        direct = progress.get(node.goal_id)
        if direct is not None:
            last_progress = direct[1]
        else:
            desc_progress = [progress[d.goal_id] for d in family[1:] if d.goal_id in progress]
            last_progress = max(desc_progress, key=lambda item: item[0])[1] if desc_progress else ""
        entries.append((order, node, own, total, minutes, total_minutes, last_progress))
    if len(entries) > GOAL_COSTS_SHOWN:
        recent = entries[-GOAL_COSTS_RECENT:]
        earlier = entries[:-GOAL_COSTS_RECENT]
        slots = GOAL_COSTS_SHOWN - len(recent)
        ranked = sorted(
            earlier,
            key=lambda item: (bool(item[6]), item[3] > 0, item[3], item[0]),
            reverse=True,
        )
        chosen = sorted([*ranked[:slots], *recent], key=lambda item: item[0])
    else:
        chosen = entries
    return [
        f"{node.goal_id}（{node.status}）{node.description[:60]}：自身 {own} 步 {minutes} 分钟，"
        f"含子目标 {total} 步 {total_minutes} 分钟；"
        f"最后进度：{(last_progress or '无')[:200]}"
        for _, node, own, total, minutes, total_minutes, last_progress in chosen
    ]


def _attach_goal_costs(data, goal_agent, run_dir):
    try:
        state = json.loads((run_dir / "ledger.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        state = {}
    if rows := goal_costs(goal_agent.runtime.tree, state):
        data["goal_costs"] = {"note": GOAL_COSTS_NOTE, "items": rows}


def _attach_ledger(data, goal_agent, observation):
    """Anchor (the user's words) and the full ledger; ``F<n>`` in the report are expanded."""
    run_dir = goal_agent.state_path.parent if goal_agent.state_path else None
    _attach_procedures(data, goal_agent, run_dir)
    _attach_goal_costs(data, goal_agent, run_dir)
    task = goal_agent.handoff.active_authorization
    # Facts the background observer pinned for the current branch are kept in view and shown apart.
    pinned = (ObserverPins(run_dir).visible_ids(goal_agent.runtime.tree, task.goal_id)
              if run_dir is not None and task is not None else [])
    view = goal_ledger_view(run_dir, mentioned=observation.summary, pinned=pinned)
    if view is None:
        return
    data["anchor"] = view["anchor"]
    data["ledger"] = view["ledger"]
    if view["pinned_facts"]:
        data["observer_pinned_facts"] = {
            "facts": view["pinned_facts"],
            "note": "后台观察者只凭账本挑选、认为对当前目标分支有用的已验证事实（原文来自账本，不是观察者的转述）；"
                    "它是挑选结果，没有置顶的事实不等于没发生。",
        }
    target = data["observation"] if isinstance(data.get("observation"), dict) else data
    target["referenced_facts"] = view["referenced_facts"]
    if view["unresolved_fact_refs"]:
        target["unresolved_fact_refs"] = view["unresolved_fact_refs"]
