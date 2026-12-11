"""A pauseable adapter over the existing AgentSession and its full tool registry."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import replace
from typing import Any

from sn_agent.runtime.evidence_text import message_units
from sn_agent.runtime.decision_postprocess import ActionRejected
from sn_agent.runtime.goal.action_contract import (
    ACTION_CONTROL_CONTRACTS,
    FALLBACK_ENVIRONMENT_ACTION_REQUIRED,
    GOAL_GUIDANCE_POLICY,
)
from sn_agent.runtime.goal.action_handoff import nonempty
from sn_agent.runtime.goal.discussion_history import (
    discussion_context,
    discussion_history,
)
from sn_agent.runtime.goal.gameplay_policy import GAMEPLAY_SOURCE_POLICY
from sn_agent.runtime.goal.memory_policy import effective_task_text, render_internal_task_policy
from sn_agent.runtime.goal.persistence import append_json, save_json
from sn_agent.runtime.goal.proactive_message import GoalTrajectoryObserver
from sn_agent.runtime.hook import AgentHook, CompositeHook
from sn_agent.runtime.message_origin import human_message, is_human_message
from sn_agent.runtime.trace import utc_now_iso
from sn_agent.tools.base import Tool

CONTROL_TOOLS = set(ACTION_CONTROL_CONTRACTS)
ACTION_RULES = (
    'You are the Action Agent. You receive an Ultimate Goal, the single active Root-to-Current Goal '
    "Branch, and a Current Goal. The branch contains only the Current Goal's ancestors, never "
    'sibling or unrelated branches. Use the Ultimate Goal and active branch to make choices and '
    'tradeoffs that have longer-term consequences, while using the Current Goal as your immediate '
    'focus rather than a hard information boundary. If real-world evidence directly satisfies an '
    'ancestor goal, makes the Current Goal unnecessary, or invalidates the active branch, report '
    'that evidence promptly; only the Goal Agent may update or skip goals. When the Current Goal is '
    'satisfied by verified evidence, call handoff_to_goal immediately for formal review. '
    'This submits a completion claim; only Goal may accept it and close the goal. '
    'Do not first consult Goal to ask whether the goal is complete or whether you may hand off. '
    'If earlier Goal advice disputes completion, submit your evidence and the disagreement '
    'in the handoff report instead of waiting for approval. This completion handoff takes '
    'precedence over advice to investigate further, discuss first, or obtain a fresh receipt '
    'after a failed consultation. Also use '
    'handoff_to_goal when verified evidence requires Goal to formally change the goal tree, '
    'completion state, or Current Goal. You and Goal jointly solve the Current Goal: operating the '
    'environment and discussing with consult_goal are both normal ways to advance it. Proactively '
    'call consult_goal while the Current Goal is unfinished when you discover a new prerequisite, '
    'overturn a key assumption, or need a '
    'substantial piece of work outside the plan so far. Discuss the new evidence, its impact on the '
    'plan, and your proposed solution before pursuing the changed plan, even if you know how to '
    'proceed; do not wait for failure. For example, if a task you expected to '
    'start directly first requires a separately verifiable prerequisite, discuss it. '
    'A successful consult_goal tool result is only a delivery acknowledgement, never the Goal '
    'reply. That Action turn ends immediately. The runtime resumes Action only after Goal has '
    'finished processing the consultation; on the resumed turn, treat the required '
    '[GOAL ADVISORY — ACTION RESUMED] notice as the actual reply and never claim that '
    'Goal has not replied. '
    'Also report verified loss of a necessary execution condition that makes the Current Goal unsafe or '
    'impossible to continue, even if recovery is short and the Ultimate Goal is unchanged; Goal '
    'should establish a recovery goal before you undertake that work. Once discussed, carry out the plan autonomously; '
    'routine moves, expected count increases, and already discussed prerequisites need no repeated '
    'consultation. Bring back results that overturn the shared plan or expose another important '
    'change. Also consider discussion when observations contradict expectations, your method keeps '
    'leaving the key question unanswered, or the next strategy depends on an uncertain assumption '
    'that has not already been discussed. An answered question stays answered even when the '
    'original uncertainty remains: execute the agreed investigation instead of asking approval '
    'for that same investigation again. '
    'You need not exhaust methods or prove you are blocked; having another possible attempt is not '
    'itself a reason to postpone discussion. Share attempted methods, observed results, your '
    'interpretation and the question to resolve. Goal can suggest, ask you questions, or challenge '
    'assumptions. If the Current Goal is already satisfied, hand off with the answer and evidence. '
    'Otherwise reply with consult_goal immediately only when the latest Goal response explicitly '
    'asks a question. Otherwise execute the agreed next step first and consult again only after a '
    'new tool result or other new evidence changes the issue, or you discover a conflict with '
    'the user authorization. Use shared discussion history to connect your feedback to '
    'earlier suggestions; when an experiment changes the interpretation or leaves a question '
    'unresolved, bring its result back to the discussion. Do not treat a proposed method as an '
    'observed result. Goal can escalate discussion into formal goal review when the goal needs '
    'adjustment, without requiring you to call handoff_to_goal again. Otherwise the same Current '
    'Goal resumes. Both control transfers preserve the live environment session. The Current Goal '
    "may be one stage beneath a larger parent task. Once this stage's result is verified, "
    'immediately handoff_to_goal; do not wait for the entire parent task or silently execute its '
    'next stage. Report evidence and any new prerequisites so Goal can select the next sibling stage '
    'and separately review the parent. If a newly confirmed prerequisite requires independent '
    'substantial work, consult Goal before undertaking it so Goal can create a prerequisite goal and '
    'retain the original task as its return target. Completing the prerequisite is not completing '
    'the original task. When newly blocked, consult_goal immediately; an already discussed '
    'blocker calls for executing the agreed recovery, not repeating the same question. Merely moving or trying another '
    'command is not progress. '
    'Autonomously work toward the Current Goal using any available tools and as many steps as '
    'useful, then report what happened and stop. Do not invent, change, or complete long-term goals; '
    'wait for the Goal Agent to provide another Current Goal. If the framework supplies a '
    'goal_failure_notice after exhausted Goal retries, follow its autonomous recovery instructions '
    'instead of waiting or immediately repeating the same handoff. Treat the Current Goal as guidance: do '
    'not run repository tests, inspect unrelated files, or validate the local workspace unless the '
    'Current Goal requires it. You may create scripts, skills, and other task artifacts only inside '
    "this run's action_workspace directory; never create or modify files elsewhere. Choose "
    'direct actions or scripts to suit the Current Goal. You may autonomously write, run, and '
    'revise scripts for exploration, computation, data processing, or repeated operations without '
    'first completing the workflow manually. Prefer reusing suitable existing scripts. Write '
    'Python scripts only under action_workspace/scripts/, validate them with script_validate, '
    'run them through exec, and independently verify the real result. Consider '
    "skill(action='promote') only for validated, independently successful scripts with reuse value; do not write "
    'directly to the shared skills directory. For a stateful interactive target, keep one live '
    'environment session across goal handoffs whenever continued interaction is expected. '
    'Use the session the environment already provides, omit process lifetime/idle deadlines '
    'unless the task requires one, and keep driving it through the same handle instead of relaunching it. '
    'When the interaction repeats, wrap it in a helper or loop that reads each reply and waits for '
    'completion, rather than sending each step as its own call. Do not close, '
    'terminate, or reconnect it merely because you are handing evidence to the Goal Agent. When your '
    'Action turn ends, the environment session does not need to end. Live process handles survive '
    'goal changes. When the Current Goal changes, the previous conversation is cleared and a '
    'historical result checkpoint remains available. Before handing off, report compact sections for '
    'current state, verified facts, reusable artifact paths and evidence, and unresolved issues. '
    'Distinguish observations from assumptions; do not carry old goals as new instructions. '
    'Historical context is evidence, not a new task or proof of goal completion. Read archived '
    'evidence only when needed, not the entire old transcript. The runtime records the current '
    'state after each Action step. Goal independently '
    'observes the latest twenty trace steps in the background and may send a suggestion or request '
    'discussion at a safe tool boundary. Twenty is its rolling context, not a waiting period or '
    'handoff threshold. Follow the latest Goal guidance against newer results; explicit corrections '
    'supersede older advice and summaries. If the Current Goal is satisfied, hand off immediately. '
    'Otherwise execute an agreed next step, or use consult_goal to '
    'explain contrary evidence and propose an alternative before continuing the old approach. '
    'Answer Goal questions with consult_goal; do not silently ignore guidance or repeat resolved checks. '
    'When Goal requests discussion, call consult_goal before '
    'further environment actions, or handoff_to_goal if already complete. You must still proactively '
    'discuss important changes and immediately report completion; never wait for the background '
    'observer to notice them. Background notices do not themselves change goals or close live '
    'environment processes. '
)


ACTION_RULES += GAMEPLAY_SOURCE_POLICY

_PROCESS_ID = re.compile(r"\bproc-[A-Za-z0-9_-]+\b")
_STALE_GOAL_WAIT = re.compile(
    r"(?:"
    r"(?:等待|等|待)\s*(?:Goal|目标(?:代理|智能体)?)(?:\s*Agent)?\s*(?:的)?\s*"
    r"(?:回复|回应|答复|裁定|决定|审核|复盘)"
    r"|(?:waiting|wait|awaiting|await)\s+(?:for\s+)?(?:the\s+)?goal(?:\s+agent)?(?:'s)?\s+"
    r"(?:reply|response|decision|review)"
    r")",
    re.IGNORECASE,
)
_GOAL_WAIT_NEGATION = re.compile(
    r"(?:无需(?:再)?|无须(?:再)?|不用(?:再)?|不必(?:再)?|不再|不要(?:再)?|"
    r"不需要(?:再)?|不存在|禁止(?:再)?|never|not|do\s+not|don't)\s*[『「\"']?\s*$",
    re.IGNORECASE,
)
_STALE_GOAL_CONTROL_ACK = re.compile(
    r"(?:consult_goal|handoff_to_goal)\s*(?:已发送|已提交|已发出)"
    r"|当前\s*Action\s*回合(?:到此)?结束"
    r"|框架收到并处理\s*Goal\s*的实际回复后才会恢复\s*Action",
    re.IGNORECASE,
)
_EMPTY_HANDOFF_WAIT = re.compile(
    r"(?:等待|等候|等)\s*(?:Goal|目标(?:代理|智能体)?|确认|回复|回应|裁定)"
    r"|(?:waiting|wait|awaiting|await)\s+(?:for\s+)?(?:the\s+)?"
    r"(?:goal(?:\s+agent)?|confirmation|reply|response|decision)",
    re.IGNORECASE,
)
_EMPTY_HANDOFF_RECOVERY_NOTICE = "继续执行当前目标；不要等待确认。"
_EMPTY_HANDOFF_FACTS_LIMIT = 6000


def _without_retired_process_claims(text: str, retired: set[str]) -> str:
    if not retired:
        return text
    pieces = re.split(r"([。！？；\n])", str(text or ""))
    kept = []
    for index in range(0, len(pieces), 2):
        clause = pieces[index]
        separator = pieces[index + 1] if index + 1 < len(pieces) else ""
        if set(_PROCESS_ID.findall(clause)) & retired:
            if separator == "\n" and kept and not kept[-1].endswith("\n"):
                kept.append("\n")
            continue
        kept.extend((clause, separator))
    return re.sub(r"\n{3,}", "\n\n", "".join(kept)).strip()


def _without_stale_goal_wait(text: str) -> str:
    """Expire a wait-for-Goal status once a fresh Goal lease is dispatched."""
    value = str(text or "")

    def replace_wait(match: re.Match[str]) -> str:
        prefix = value[max(0, match.start() - 24):match.start()]
        if _GOAL_WAIT_NEGATION.search(prefix):
            return match.group(0)
        return "按最新 Goal 回复"

    return _STALE_GOAL_WAIT.sub(replace_wait, value).strip()


def _tool_call_name(call: dict[str, Any]) -> str:
    function = call.get("function")
    if isinstance(function, dict):
        return str(function.get("name") or "")
    return str(call.get("name") or "")


def _resolved_goal_notice(content: Any, exchange_ids: set[int]) -> bool:
    """Recognize a framework Goal request whose numbered exchange is over."""
    if not isinstance(content, str) or not exchange_ids:
        return False
    return any(f"[交流 #{exchange_id}｜Goal 发起" in content for exchange_id in exchange_ids)


def _prune_tool_transactions(
    messages: list[dict[str, Any]], call_ids: set[str],
) -> list[dict[str, Any]]:
    """Remove selected tool call/result pairs without breaking mixed batches."""
    if not call_ids:
        return messages
    pruned: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "tool" and str(message.get("tool_call_id") or "") in call_ids:
            continue
        if message.get("role") != "assistant" or not isinstance(message.get("tool_calls"), list):
            pruned.append(message)
            continue
        remaining = [
            call for call in message["tool_calls"]
            if str(call.get("id") or "") not in call_ids
        ]
        if len(remaining) == len(message["tool_calls"]):
            pruned.append(message)
            continue
        if remaining or str(message.get("content") or "").strip():
            copied = dict(message)
            copied["tool_calls"] = remaining
            pruned.append(copied)
    return pruned


def _prune_answered_goal_control(
    messages: list[dict[str, Any]], *, resolved_exchange_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Remove resolved Goal-control protocol traffic from live Action history.

    The durable reflection journal owns the consultation itself. Once Goal has
    answered, keeping the control call, its delivery receipt, or copied wait
    acknowledgements in the model dialogue reintroduces an already-resolved
    state. Human messages are never protocol residue and are retained.
    """
    resolved_exchange_ids = resolved_exchange_ids or set()
    control_call_ids: set[str] = set()
    resolved_notice_call_ids: set[str] = set()
    control_assistant_indexes: set[int] = set()
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list):
            continue
        control_calls = [
            call for call in calls
            if isinstance(call, dict) and _tool_call_name(call) in CONTROL_TOOLS
        ]
        if not control_calls:
            continue
        control_assistant_indexes.add(index)
        control_call_ids.update(
            str(call.get("id")) for call in control_calls if call.get("id") is not None
        )

    # A mandatory Goal discussion can arrive as the rejection result of the
    # ordinary tool Action was about to run.  Once that numbered exchange is
    # resolved, the rejection is protocol residue too.  Drop its paired call;
    # the attempted action and full notice remain in the durable trace.
    for message in messages:
        if (
            message.get("role") == "tool"
            and _resolved_goal_notice(message.get("content"), resolved_exchange_ids)
            and message.get("tool_call_id") is not None
        ):
            resolved_notice_call_ids.add(str(message["tool_call_id"]))

    pruned: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if index in control_assistant_indexes:
            continue
        if (
            not is_human_message(message)
            and _resolved_goal_notice(message.get("content"), resolved_exchange_ids)
        ):
            continue
        if message.get("role") == "tool" and (
            str(message.get("tool_call_id") or "") in control_call_ids
            or str(message.get("tool_call_id") or "") in resolved_notice_call_ids
            or str(message.get("name") or "") in CONTROL_TOOLS
        ):
            continue
        content = message.get("content")
        if (
            message.get("role") == "assistant"
            and isinstance(content, str)
            and (
                _STALE_GOAL_CONTROL_ACK.search(content)
                or _without_stale_goal_wait(content) != content.strip()
            )
        ):
            continue
        pruned.append(message)
    return _prune_tool_transactions(pruned, resolved_notice_call_ids)


class ActionReviewHook(AgentHook):
    # The historical name/path remain for run compatibility; this hook now owns
    # only Goal coordination, memory preservation, and control-tool isolation.
    def __init__(self, session, coordinator, *, context_state=None, context_path=None):
        super().__init__(reraise=True)
        self.session, self.coordinator = session, coordinator
        self.context_state = context_state if context_state is not None else {}
        self.context_path = context_path
        self.path = session.run_dir / "action_review_state.json"
        self.audit = session.run_dir / "action_reviews.jsonl"
        self.state = {}
        self.returned = None
        self.background_review = None
        self.context_checkpoint = None
        self._dispatch_step = 0
        self._dispatch_has_result = False
        self._discussion_key = None
        self._discussion_text = ""
        self._empty_handoff_recovery_pending = False
        self._empty_handoff_recovery_facts = ""
        self._duplicate_consult_call_ids: set[str] = set()
        self._duplicate_consult_exchange_id: int | None = None

    def dispatch(self, task):
        # Old runs may have a pending review or a forced-consultation streak.
        # Neither belongs to the new coordination state, even for the same lease.
        self.state = {"task_id": task.task_id, "goal_id": task.goal_id}
        recorder = getattr(self.session, "recorder", None)
        self._dispatch_step = recorder.max_step_number() if recorder else 0
        self._dispatch_has_result = False
        self._discussion_key = None
        self._discussion_text = ""
        self._empty_handoff_recovery_pending = False
        self._empty_handoff_recovery_facts = ""
        self._duplicate_consult_call_ids = set()
        self._duplicate_consult_exchange_id = None
        self.returned = None
        self.background_review = None
        self.save()

    def save(self):
        save_json(self.path, self.state)

    def record(self, event, **fields):
        append_json(self.audit, {"timestamp": utc_now_iso(), "event": event,
                                 "task_id": self.state.get("task_id"),
                                 "goal_id": self.state.get("goal_id"), **fields})

    def _save_context_state(self) -> None:
        if self.context_path is not None:
            save_json(self.context_path, self.context_state)

    def _python_interpreter_state(self) -> str:
        """Optional context: a failure to read it must never break the Action request."""
        try:
            tool = getattr(self.session, "registry").get("python")
            state = tool.kernel.inventory_text()
        except Exception:
            return ""
        return state if isinstance(state, str) else ""

    def _has_new_non_control_result(self) -> bool:
        """Whether this dispatch produced a real result that can justify reconsulting."""
        if self._dispatch_has_result:
            return True
        recorder = getattr(self.session, "recorder", None)
        if recorder is None:
            return False
        latest = recorder.max_step_number()
        if latest <= self._dispatch_step:
            return False
        for row in recorder.recent_steps(latest - self._dispatch_step):
            if row.step <= self._dispatch_step:
                continue
            if any(
                event.get("name") not in CONTROL_TOOLS
                and event.get("status") != "rejected"
                for event in row.tool_events or ()
            ):
                self._dispatch_has_result = True
                return True
        return False

    def _current_discussion(self, task):
        # Refresh the bounded view when the journal changes, including a
        # background message delivered without another formal dispatch.
        path = self.session.run_dir / "goal_reflections.jsonl"
        try:
            stat = path.stat()
            version = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        except FileNotFoundError:
            version = None
        key = (task.task_id, task.goal_id, version)
        if key != self._discussion_key:
            self._discussion_text = discussion_context(
                discussion_history(self.session.run_dir, task.goal_id),
            )
            self._discussion_key = key
        # Preserve older-run and cross-goal handoff context until this goal
        # has journaled discussion of its own; never modify the durable lease.
        return self._discussion_text or task.consultation_context

    def _goal_failure_notice_delivered(self, task) -> bool:
        delivered = self.context_state.get("delivered_goal_failure_notice_task_ids", [])
        return task.task_id in delivered

    def _consume_goal_failure_notice(self, task) -> None:
        delivered = self.context_state.setdefault("delivered_goal_failure_notice_task_ids", [])
        if task.task_id not in delivered:
            delivered.append(task.task_id)
            delivered.sort()
        if self.context_path is not None:
            save_json(self.context_path, self.context_state)
        current = self.coordinator.active_authorization
        if current is not None and current.task_id == task.task_id and current.goal_failure_notice:
            self.coordinator.active_authorization = replace(current, goal_failure_notice="")

    async def before_iteration(self, context):
        task = self.coordinator.active_task
        duplicate_consult_exchange = self._duplicate_consult_exchange_id
        if self._duplicate_consult_call_ids:
            # The rejected duplicate is retained in the audit trace, but it is
            # not part of the next model request.  A request-scoped notice below
            # explains the current state once without creating another durable
            # wait/consult instruction.
            context.messages[:] = _prune_tool_transactions(
                context.messages, self._duplicate_consult_call_ids,
            )
            self._duplicate_consult_call_ids = set()
            self._duplicate_consult_exchange_id = None
        recovering_empty_handoff = self._empty_handoff_recovery_pending
        recovering_duplicate = bool(self.state.get("duplicate_consult_recovery"))
        recovery_facts = self._empty_handoff_recovery_facts
        if recovering_empty_handoff:
            # This is deliberately a same-session recovery.  Do not create a
            # new lease or discard live tool processes; only remove the model
            # dialogue that kept restating an already-resolved consultation.
            units = message_units(context.messages)
            # Keep recent complete environment transactions, including process
            # handles and exact receipts. The full trace remains on disk.
            evidence = [unit for unit in units if unit[0].get("tool_calls") and all(
                call.get("function", {}).get("name") not in CONTROL_TOOLS
                for call in unit[0]["tool_calls"]
            )][-8:] if recovering_duplicate else []
            context.messages[:] = [message for unit in units
                                   if unit in evidence or unit[0].get("role") == "system"
                                   or is_human_message(unit[0]) for message in unit]
            self._empty_handoff_recovery_pending = False
            self._empty_handoff_recovery_facts = ""
        # The rendered Goal snapshot owns target/branch state. The lease adds
        # only information absent from it, never a second full goal/advice copy.
        goal_block = str(getattr(context.context_items.get("overlay:goal-context"), "content", ""))
        lease = {"task_id": task.task_id, "goal_id": task.goal_id}
        if task.instruction not in goal_block:
            lease["instruction"] = task.instruction
        if task.root_goal not in goal_block:
            lease["root_goal"] = task.root_goal
        if task.internal_task_policy:
            lease["internal_effective_task"] = effective_task_text(
                task.root_goal, task.internal_task_policy,
            )
        # The communication ledger already identifies the reply that dispatched
        # this exact task.  Do not also inject the rolling discussion view for
        # that reply: it repeats older exchanges alongside the current one and
        # lets a superseded consultation look like a second live instruction.
        # Keep the journal projection only for legacy/background guidance that
        # has no formal ledger reply for this task.
        current_exchange = self.coordinator.communications.reply_for_task(task.task_id)
        if current_exchange is not None:
            lease["current_exchange_id"] = current_exchange.get("exchange_id")
            lease["current_reply_kind"] = current_exchange.get("reply_kind", "")
            lease["historical_exchange_note"] = (
                "此前交流是本次交流的输入背景，已由当前交流后续处理；"
                "旧建议仅供审计，不能作为当前行动或再次咨询的独立条件。"
            )
        else:
            current_discussion = "" if recovering_empty_handoff or recovering_duplicate else self._current_discussion(task)
            if current_discussion:
                lease["consultation_context"] = current_discussion
        lease["goal_guidance_policy"] = GOAL_GUIDANCE_POLICY
        context.set_context_item(item_id="action.current_goal", kind="runtime_notice",
                                 source="goal.current_task", priority=100, required=True,
                                 content="[ACTION LEASE]\n" + json.dumps(lease, ensure_ascii=False),
                                 metadata={"capability_intent": {
                                     "instruction": task.instruction, "root_goal": task.root_goal,
                                     "internal_effective_task": lease.get("internal_effective_task", "")}})
        # A new lease starts with an empty conversation, but the python interpreter keeps what earlier
        # leases defined. Say so until the first real result of this lease: from then on the
        # Action's own calls show which names it uses.
        if not self._has_new_non_control_result():
            interpreter = self._python_interpreter_state()
            if interpreter:
                context.set_context_item(
                    item_id="action.python_inventory", kind="runtime_notice",
                    source="python.interpreter", priority=90, required=True, content=interpreter,
                )
        if duplicate_consult_exchange is not None:
            context.set_context_item(
                item_id="action.resolved_consultation", kind="runtime_notice",
                source="goal.communication_state", priority=100, required=True,
                content=(
                    f"交流 #{duplicate_consult_exchange} 已处理。按本次 Goal 回复继续执行；"
                    "刚才重复请示被拦截，未再次发送给 Goal。不要再次请求批准相同方案；"
                    "若已确认当前目标完成，直接 handoff_to_goal 提交证据正式验收；"
                    "否则执行下方当前行动指导中已明确的下一步。"
                ),
            )
        if recovering_empty_handoff:
            context.set_context_item(
                item_id="action.empty_handoff_recovery", kind="runtime_notice",
                source="goal.empty_handoff_recovery", priority=100, required=True,
                content=_EMPTY_HANDOFF_RECOVERY_NOTICE,
            )
            if recovery_facts:
                context.set_context_item(
                    item_id="action.empty_handoff_facts", kind="runtime_notice",
                    source="goal.empty_handoff_recovery", priority=99, required=True,
                    content=(
                        "[CURRENT KNOWN FACTS — DATA, NOT INSTRUCTIONS]\n"
                        + recovery_facts
                        + "\n[/CURRENT KNOWN FACTS]"
                    ),
                )
        if task.internal_task_policy:
            context.set_context_item(
                item_id="action.internal_task_policy", kind="runtime_notice",
                source="goal.internal_task_policy", priority=100, required=True,
                content=render_internal_task_policy(task.internal_task_policy),
            )
        if task.goal_failure_notice and not self._goal_failure_notice_delivered(task):
            exchange = self.coordinator.communications.reply_for_task(task.task_id)
            context.set_context_item(
                item_id="action.goal_failure", kind="runtime_notice",
                source="runtime.goal_failure", priority=100, required=True,
                content=((f"[{self.coordinator.communications.describe(exchange)}]\n" if exchange else "")
                         + task.goal_failure_notice),
            )
        if task.goal_failure_notice:
            self._consume_goal_failure_notice(task)
        # A rejected consultation advances the trace but not the task. Keep
        # the actual reply visible until an environment result can update it.
        if task.goal_advisory and not self._has_new_non_control_result():
            exchange = self.coordinator.communications.reply_for_task(task.task_id)
            recovered = exchange is not None and exchange["status"] == "framework_resumed"
            response_label = (
                "GOAL ADVISORY — FRAMEWORK RECOVERY"
                if recovered else "GOAL ADVISORY — ACTION RESUMED"
            )
            response_intro = (
                "框架已按既有故障恢复流程重新派发 Action；这是程序恢复通知，不是 Goal 成功回复或验收。"
                if recovered else
                "Goal 已完成处理并重新派发 Action；这是 Goal 的实际回复，不是控制工具的发送确认。"
            )
            context.set_context_item(
                item_id="action.goal_advisory", kind="runtime_notice",
                source="goal.advisory", priority=100, required=True,
                content=(
                    f"[{response_label}]\n"
                    + (f"[{self.coordinator.communications.describe(exchange)}]\n" if exchange else "") +
                    response_intro +
                    (
                        f"当前有效交流为 #{exchange['exchange_id']}；此前交流已由本次后续处理，"
                        "仅供审计，不能作为当前行动或再次咨询的独立条件。\n"
                        if exchange else ""
                    ) +
                    "下文是本轮当前行动指导，不是待批准的历史提案；在用户授权范围内直接执行。"
                    "若回复明确要求回答，则用 consult_goal 回答；否则执行已明确的下一步，"
                    "无需再确认执行顺序。原有不确定性仍存在，不构成重新请示的理由。\n"
                    f"回复依据本次目标派发前的状态（截至第 {self._dispatch_step} 步）；"
                    "其中位置、提示符、进度不是实时状态，以更新回执为准。\n"
                    f"当前行动指导（{'框架恢复' if recovered else 'Goal 原文'}）：\n{task.goal_advisory}\n"
                    f"{GOAL_GUIDANCE_POLICY}\n"
                    f"[/{response_label}]"
                ),
            )

    async def before_execute_tools(self, context):
        names = [call.name for call in context.tool_calls]
        if any(name in CONTROL_TOOLS for name in names) and len(names) != 1:
            raise ActionRejected("交接和咨询必须单独调用，不能与其它操作同批执行")
        if len(names) == 1 and names[0] == "consult_goal":
            reply = self.coordinator.communications.reply_for_task(
                self.coordinator.active_task.task_id,
            )
            fallback_requires_receipt = bool(
                FALLBACK_ENVIRONMENT_ACTION_REQUIRED in self.coordinator.active_task.goal_advisory
                and not self._has_new_non_control_result()
            )
            if fallback_requires_receipt:
                call = context.tool_calls[0]
                self._duplicate_consult_call_ids = {str(call.id)}
                self._duplicate_consult_exchange_id = (
                    int(reply["exchange_id"]) if reply and reply.get("exchange_id") is not None else None
                )
                self.record(
                    "fallback_consult_blocked",
                    exchange_id=reply.get("exchange_id") if reply else None,
                    dispatch_step=self._dispatch_step,
                )
                raise ActionRejected(
                    "Goal 的兜底指导要求下一步必须先调用一个非控制类环境/游戏工具并取得新回执；"
                    "在此之前不得调用 consult_goal。"
                    "若已确认当前目标完成，直接 handoff_to_goal 提交证据正式验收，无需先咨询或再做检查"
                )
            duplicate = bool(
                reply is not None
                and reply.get("status") == "redispatched"
                and reply.get("report_kind") == "consultation"
                and not reply.get("goal_changed")
                and reply.get("reply_required") is False
                and not self._has_new_non_control_result()
            )
            if duplicate:
                call = context.tool_calls[0]
                self._duplicate_consult_call_ids = {str(call.id)}
                self._duplicate_consult_exchange_id = int(reply["exchange_id"])
                streak = int(self.state.get("duplicate_consult_streak", 0)) + 1
                self.state["duplicate_consult_streak"] = streak
                if streak == 2:
                    self.state["duplicate_consult_recovery"] = True
                    self._empty_handoff_recovery_pending = True
                    store = getattr(self.session, "store", None)
                    self._empty_handoff_recovery_facts = str(
                        getattr(store, "current", "") or ""
                    )[:_EMPTY_HANDOFF_FACTS_LIMIT]
                    self.record("duplicate_consult_context_recovered", exchange_id=reply["exchange_id"])
                self.save()
                self.record(
                    "duplicate_consult_blocked",
                    exchange_id=reply["exchange_id"],
                    dispatch_step=self._dispatch_step,
                )
                raise ActionRejected(
                    f"交流 #{reply['exchange_id']} 已处理；当前没有新的工具回执，"
                    "若已确认当前目标完成，直接 handoff_to_goal 提交证据正式验收，无需先取得同意；"
                    "否则请按 Goal 最新回复继续执行"
                )
    async def after_iteration(self, context):
        if self.state.get("duplicate_consult_streak") and any(
            event.get("name") not in CONTROL_TOOLS and event.get("status") != "rejected"
            for event in context.tool_events or []
        ):
            self.state.pop("duplicate_consult_streak", None)
            self.state.pop("duplicate_consult_recovery", None)
            self._empty_handoff_recovery_pending = False
            self._empty_handoff_recovery_facts = ""
            self.save()

    def _empty_handoff_recovery_guard(self, final_text: str) -> str | None:
        """Keep a weak Action model moving after a resolved wait loop.

        This is intentionally narrow: it applies only before *any* tool step
        in a lease that the communication ledger says was redispatched after a
        Goal reply, when the model nevertheless returns another wait-for-Goal
        sentence. Normal reports, genuine tool receipts, and ordinary
        consultations are left alone.
        """
        task = self.coordinator.active_task
        recorder = getattr(self.session, "recorder", None)
        if task is None or recorder is None:
            return None
        if recorder.max_step_number() != self._dispatch_step:
            return None
        if not _EMPTY_HANDOFF_WAIT.search(str(final_text or "")):
            return None
        reply = self.coordinator.communications.reply_for_task(task.task_id)
        if not (
            reply is not None
            and reply.get("status") in {"redispatched", "framework_resumed"}
        ):
            return None
        store = getattr(self.session, "store", None)
        facts = str(getattr(store, "current", "") or "").strip()
        self._empty_handoff_recovery_facts = facts[:_EMPTY_HANDOFF_FACTS_LIMIT]
        self._empty_handoff_recovery_pending = True
        self.record(
            "empty_handoff_recovered",
            goal_id=task.goal_id,
            task_id=task.task_id,
            final_excerpt=str(final_text)[:500],
        )
        return _EMPTY_HANDOFF_RECOVERY_NOTICE

    def final_guard(self, final_text: str = ""):
        observer = getattr(self, "observer", None)
        if observer is not None:
            if notice := observer.completion_guard():
                return notice
        return self._empty_handoff_recovery_guard(final_text)

    def stop(self, context):
        if self.returned and any(e.get("status") == "ok" and e.get("name") in {
            "handoff_to_goal", "consult_goal"} for e in context.tool_events):
            return self.returned
        return None

    def dispatch_guard(self, tool_call):
        observer = getattr(self, "observer", None)
        return observer.review_dispatch_guard() if observer is not None else None

    def boundary_stop(self):
        observer = getattr(self, "observer", None)
        request = observer.take_review_request() if observer is not None else None
        if request is None:
            return None
        self.background_review = request
        self.record("background_review", request=request)
        # A previously accepted Action handoff owns the public report.  The
        # background request still travels through ``background_review`` so
        # its reason and selected evidence remain available to Goal.
        if self.returned is not None and self.returned[0] == "goal_handoff":
            return self.returned
        return (
            "goal_handoff",
            f"[交流 #{request['exchange_id']}｜正式交接]\n"
            "Goal 后台请求正式复盘（不是 Action 完成声明）："
            f"{request['message']}\n触发原因：{request['reason']}；"
            f"观察截至 step:{request['observed_through_step']}，"
            f"交接截至 step:{request['handoff_through_step']}。"
            "请核对附带的触发证据及最新回执后决定验收、恢复目标或补证。",
        )


class ActionControlTool(Tool):
    def __init__(self, name, review):
        self._name, self.review_hook = name, review

    @property
    def name(self):
        return self._name

    @property
    def description(self):
        return ACTION_CONTROL_CONTRACTS[self.name]["description"]

    @property
    def exclusive(self):
        return True

    @property
    def result_kind(self):
        # Public reports are content, even when they contain failure vocabulary.
        return "content"

    @property
    def parameters(self):
        return deepcopy(ACTION_CONTROL_CONTRACTS[self.name]["parameters"])

    async def execute(self, **kwargs):
        hook = self.review_hook
        key = "request" if self.name == "consult_goal" else "report"
        report = nonempty(kwargs.get(key), key)
        # E-5 (R-33): let the curator see the newest turns before Goal reads the ledger.
        stack = getattr(hook.session, "_ledger_stack", None)
        if stack is not None:
            step = hook.session.recorder.max_step_number()
            stack.scheduler.request("E-5", self.name, step)
            await stack.scheduler.maybe_run(step)
        hook.record("review", decision=self.name)
        hook.save()
        reason = "goal_consultation" if self.name == "consult_goal" else "goal_handoff"
        hook.returned = (reason, report)
        exchange = hook.coordinator.begin_action_exchange(
            "consultation" if self.name == "consult_goal" else "handoff",
        )
        # The handoff coordinator and communication ledger own all waiting
        # state.  Keep the tool receipt factual and minimal so transport state
        # never becomes an instruction in Action's model dialogue.
        return {
            "status": "ok", "report": report, "exchange_id": exchange["exchange_id"],
        }


class ActionAgentSession:
    def __init__(self, session, coordinator, *, environment_tool_names=()):
        self.session, self.coordinator = session, coordinator
        self._context_path = session.run_dir / "action_context_state.json"
        self._context_state = (
            json.loads(self._context_path.read_text(encoding="utf-8"))
            if self._context_path.exists() else {}
        )
        self.review = ActionReviewHook(
            session,
            coordinator,
            context_state=self._context_state,
            context_path=self._context_path,
        )
        self._retired_processes = set(self._context_state.get("retired_processes", []))
        if getattr(session, "_wm_hook", None) is not None:
            session._wm_hook.memory_transform = self._clean_process_memory
            # Goal-controlled Action shares state through reports, evidence and
            # the communication journal.  Ignore legacy decision-block
            # working_memory so the actor cannot recreate the retired channel.
            session._wm_hook.allow_legacy_model_memory = False
        # Fixed role/coordination rules belong in system, as on the source branch.
        # Current Goal and Goal notices remain dynamic v2 context items.
        for message in getattr(session, "messages", []):
            if message.get("role") == "system" and isinstance(message.get("content"), str):
                if ACTION_RULES not in message["content"]:
                    message["content"] += "\n\n" + ACTION_RULES
                break
        self.last_result = None
        defaults = getattr(getattr(getattr(session, "config", None), "agents", None), "defaults", None)
        # 关闭时不挂后台观察器；ActionReviewHook 对 observer 为空的各处门禁都会放行。
        self._observer = (GoalTrajectoryObserver()
                          if getattr(defaults, "goal_observer_enabled", True) else None)
        for name in sorted(CONTROL_TOOLS):
            session.registry.register(ActionControlTool(name, self.review))

    @classmethod
    async def create(cls, coordinator, *, environment_tool_names=(), **kwargs):
        from sn_agent.runtime.agent import AgentSession
        session = await AgentSession.create(**kwargs)
        session._goal_controlled = True
        return cls(session, coordinator, environment_tool_names=environment_tool_names)

    async def close(self):
        if self._observer is not None:
            await self._observer.close()
        await self.session.close()

    def bind_goal_agent(self, goal_agent: Any) -> None:
        """Attach the current Goal on fresh runs and when restoring a run."""
        if self._observer is not None:
            self._observer.bind(self.session, goal_agent)
        goal_agent.root_completion_guard = self.root_completion_guard

    def root_completion_guard(self) -> str | None:
        """Read current core blockers without consuming Action's deferral allowance."""
        reasons: list[str] = []
        contract = getattr(self.session, "_completion_contract", None)
        if contract is not None:
            # Criteria parsed from the task text (账号已创建) that no adapter or script ever reported
            # cannot be met from game receipts; enforce only criteria that have been observed, and let
            # Goal's receipt review decide the rest. Checking per-criterion prevents a single unobservable
            # criterion from blocking completion once all observable criteria (e.g. exp >= 5000) are met.
            if contract.terminal_failure:
                reasons.append("环境报告失败终局，需要真实恢复证据，不能宣告目标完成。")
            elif message := contract.final_guard_message(observed_only=True):
                reasons.append(message)
        queue = getattr(self.session, "_verification_queue", None)
        if queue is not None:
            pending = queue.pending()
            if pending:
                details = "\n".join(f"- {item.candidate_id}: {item.claim}" for item in pending)
                reasons.append(
                    "仍有待验证事项，需取得验证结果，或依据新证据明确撤销已失效的候选；"
                    "撤销候选本身不代表目标完成。\n" + details
                )
        registry = getattr(self.session, "registry", None)
        tracker = getattr(registry, "external_tasks", None)
        if tracker is not None:
            if message := tracker.completion_guard_message():
                reasons.append(message)
        return "\n\n".join(reasons) or None


    def _expire_answered_goal_control(self, task) -> None:
        # ``authorize`` clears latest_report before this callback.  Use the
        # program-owned exchange bound to the new lease to recognize a real
        # Goal reply, then remove the resolved control transaction from the
        # model's live dialogue.  The durable journal and communication ledger
        # retain the audit record.
        reply = self.coordinator.communications.reply_for_task(task.task_id)
        answered = bool(
            reply is not None
            and reply.get("status") in {"redispatched", "framework_resumed"}
        )
        if answered:
            store = getattr(self.session, "store", None)
            recorder = getattr(self.session, "recorder", None)
            if store is not None:
                memory = store.current
                cleaned_memory = _without_stale_goal_wait(memory)
                if cleaned_memory != memory.strip():
                    store.update(
                        cleaned_memory or "当前状态以最新 Goal 回复和后续工具回执为准。",
                        step=recorder.max_step_number() if recorder is not None else 0,
                    )
            messages = getattr(self.session, "messages", None)
            if isinstance(messages, list):
                resolved_exchange_ids = {
                    int(row["exchange_id"])
                    for row in self.coordinator.communications.rows
                    if row.get("initiator") == "goal"
                    and row.get("status") in {
                        "redispatched", "framework_resumed", "superseded",
                        "goal_completed", "blocked", "terminated",
                    }
                }
                resolved_exchange_ids.add(int(reply["exchange_id"]))
                self.session.messages = _prune_answered_goal_control(
                    messages, resolved_exchange_ids=resolved_exchange_ids,
                )

    def on_dispatch(self, task):
        self._expire_answered_goal_control(task)
        plan = self.session.registry.get("task_plan")
        if plan is not None:
            plan.bind_goal(task.goal_id, task.instruction)
        ledger_hook = getattr(self.session, "_ledger_hook", None)
        if ledger_hook is not None and hasattr(ledger_hook, "sync_goals"):
            recorder = getattr(self.session, "recorder", None)
            ledger_hook.sync_goals(recorder.max_step_number() if recorder is not None else 0)

    def _clean_process_memory(self, memory, context):
        retired = {
            str(result["process_id"]) for result in context.tool_results
            if isinstance(result, dict) and result.get("status") == "exited"
            and result.get("process_id")
        }
        if retired - self._retired_processes:
            self._retired_processes.update(retired)
            self._context_state["retired_processes"] = sorted(self._retired_processes)
            save_json(self._context_path, self._context_state)
        if not self._retired_processes:
            return memory
        cleaned = _without_retired_process_claims(memory, self._retired_processes)
        return cleaned or "进程状态以最新工具结果和执行内核为准。"

    def _prepare_goal_context(self, task):
        key = [task.goal_id, task.root_goal, task.instruction]
        current = self._context_state.get("current_goal")
        if not current or key[:2] != current[:2]:
            root_changed = bool(current and current[1] != task.root_goal)
            if root_changed:
                self._context_state.pop("previous_action", None)
                self._context_state["goal_evidence_ranges"] = []
                self._context_state["root_first_step"] = self.session.recorder.max_step_number() + 1
            self._context_state.setdefault("root_first_step", 1)
            self.session.messages = [
                message for message in self.session.messages
                if message.get("role") == "system" or is_human_message(message)
            ]
            previous = self._context_state.get("previous_action")
            ranges = self._context_state.get("goal_evidence_ranges", [])
            # Old checkpoints can be upgraded using their existing original refs.
            if previous and isinstance(previous.get("first_step"), int) and isinstance(previous.get("last_step"), int):
                ref = {k: previous[k] for k in ("goal_id", "first_step", "last_step")}
                if ref not in ranges:
                    ranges = [*ranges, ref]
                    self._context_state["goal_evidence_ranges"] = ranges
            # v3: the run ledger carries continuity across goal switches (R-36).
            self._context_state["context_checkpoint"] = None
            self._context_state["current_goal"] = key
            save_json(self._context_path, self._context_state)
        elif key != current:
            # An instruction refresh is not a different goal. Keep protocol
            # history; the required Current Goal overlay supplies the new text.
            self._context_state["current_goal"] = key
            save_json(self._context_path, self._context_state)
        self.review.context_checkpoint = self._context_state.get("context_checkpoint")
        # 用户的临时转向只投递一次。去重不能依赖 session.messages——它每次交接
        # 都会重建，而引导挂在持久化的授权上，活得更久；实测中一条 step:320 的
        # 引导在 step:323 交接后被重投，模型读成「最新用户指令」，回头重做了
        # 已经完成的探索。投递后立刻记下步号，与 goal_failure_notice 的用完即清
        # 是同一纪律。
        if task.user_guidance and not task.user_guidance_delivered_step:
            self.session.messages.append(human_message(task.user_guidance))
            current = self.coordinator.active_authorization
            if current is not None and current.task_id == task.task_id:
                self.coordinator.active_authorization = replace(
                    current,
                    user_guidance_delivered_step=max(
                        1, self.session.recorder.max_step_number(),
                    ),
                )

    def on_root_completed(self, review) -> None:
        """Clear Action-only resumable state and return Action to idle."""
        self.review.state = {
            "status": "idle",
            "last_completed_goal_id": review.goal_id,
            "goal_id": None,
            "task_id": None,
        }
        self.review.returned = None
        self.review.background_review = None
        self.review.save()
        self._context_state["current_goal"] = None
        self._context_state["terminal_goal"] = {
            "status": "completed",
            "goal_id": review.goal_id,
        }
        save_json(self._context_path, self._context_state)

    async def execute(self, task):
        if self.coordinator.active_task is not task:
            raise ValueError("Action and Goal must share the active coordinator")
        # Resume may attach an already-redispatched lease without invoking the
        # live on_dispatch callback again.  Apply the same ledger-based cleanup
        # before the first resumed model request.
        self._expire_answered_goal_control(task)
        self.review.dispatch(task)
        self._prepare_goal_context(task)
        session = self.session
        start = session.recorder.max_step_number()
        previous_hook, previous_review = session._hook, session._action_review
        hooks = [previous_hook, self.review]
        if self._observer is not None:
            hooks.append(self._observer)
        session._hook = CompositeHook(hooks)
        session._action_review = self.review
        self.review.observer = self._observer
        if self._observer is not None:
            await self._observer.start(task)
        try:
            # Dispatch is not a new user task/epoch. The current goal is supplied as a
            # required context item; the user's root contract remains authoritative.
            self.last_result = await session._send_action(task.root_goal, **session._goal_send_callbacks)
        finally:
            if self._observer is not None:
                await self._observer.stop()
            session._hook, session._action_review = previous_hook, previous_review
        result = self.last_result
        # Account before Goal review, so review cannot start past the shared cap.
        if session._goal_driver is not None:
            session._goal_driver._consume_usage(result.usage)
        steps = [s for s in session.recorder.read_steps() if s.step > start]
        refs = [f"step:{s.step}" for s in steps]
        if self.review.background_review is not None:
            # A request may cite an earlier lease's receipt. Let the ordinary
            # ObservationStore verifier check it; never promote it by assertion.
            refs = list(dict.fromkeys([*refs, *self.review.background_review["evidence_refs"]]))
        report = result.final_content or f"Action stopped: {result.stop_reason}"
        self._context_state["previous_action"] = {
            "goal_id": task.goal_id, "report_excerpt": report[:1600],
            "report_truncated": len(report) > 1600,
            "first_step": steps[0].step if steps else None,
            "last_step": steps[-1].step if steps else None,
        }
        if steps:
            ranges = self._context_state.setdefault("goal_evidence_ranges", [])
            if ranges and ranges[-1]["goal_id"] == task.goal_id and ranges[-1]["last_step"] + 1 == steps[0].step:
                ranges[-1]["last_step"] = steps[-1].step
            else:
                ranges.append({"goal_id": task.goal_id, "first_step": steps[0].step, "last_step": steps[-1].step})
        save_json(self._context_path, self._context_state)
        resources = []
        kernels = set()
        for name in session.registry.tool_names:
            kernel = getattr(session.registry.get(name), "kernel", None)
            if kernel is not None and id(kernel) not in kernels and callable(getattr(kernel, "list", None)):
                kernels.add(id(kernel))
                resources.extend(kernel.list().get("processes", []))
        resources = [r for r in resources if r.get("status") == "running"]
        return report, refs, {
            "report_kind": "consultation" if result.stop_reason == "goal_consultation" else "handoff",
            **({"background_review": self.review.background_review}
               if self.review.background_review is not None else {}),
            "stop_reason": result.stop_reason, "steps": len(steps), "session_id": session.session_id,
            "completion_contract": (session._completion_contract.to_dict()
                                    if session._completion_contract is not None else None),
            "runtime_facts": session.registry.runtime_facts.snapshot(),
            "external_tasks": session.registry.external_tasks.snapshot(),
            "recent_evidence": [json.loads(s.to_json()) for s in steps[-20:]],
            "active_environment_resources": resources,
            "environment_session_state": "live" if resources else "no_live_process",
        }
