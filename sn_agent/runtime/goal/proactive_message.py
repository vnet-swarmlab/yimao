"""Observe Action's rolling trace in the background, independently of memory writes."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Annotated, Any, Literal
from uuid import uuid4

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from sn_agent.runtime.decision_postprocess import ActionRejected
from sn_agent.runtime.evidence_text import fingerprint, guidance_version, stable_text
from sn_agent.runtime.goal.action_contract import GOAL_GUIDANCE_POLICY
from sn_agent.runtime.goal.evidence_lookup import recent_action_evidence
from sn_agent.runtime.goal.gameplay_policy import GAMEPLAY_SOURCE_POLICY
from sn_agent.runtime.goal.model_transport import MeteredGoalProvider
from sn_agent.runtime.goal.observer_context import build_observer_context
from sn_agent.runtime.goal.observer_pins import PINS_POLICY, ObserverPins
from sn_agent.runtime.goal.structured_output import request_structured_json
from sn_agent.runtime.hook import AgentHook, AgentHookContext
from sn_agent.runtime.ledger.store import LEDGER_SNAPSHOT
from sn_agent.runtime.providers import factory
from sn_agent.runtime.trace import utc_now_iso
from sn_agent.utils.redaction import redact_tree


class _ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", json_schema_extra={"additionalProperties": False})

    reason: Literal["completion", "condition_lost", "prerequisite_unmet", "stalled"]
    evidence_refs: list[Annotated[str, Field(pattern=r"^step:[1-9][0-9]*$")]] = Field(
        min_length=1, max_length=8,
        description="触发正式复盘的真实历史步号，最多8条；引用不等于证据已通过验收。",
    )


class _ProgressReply(BaseModel):
    # Ask for the exact contract, but do not discard valid notices because a
    # model added metadata such as `title`. Only declared fields reach Action;
    # structured_output still audits the complete raw response. Formal Goal
    # decisions keep their own validation policy.
    model_config = ConfigDict(
        extra="ignore", json_schema_extra={"additionalProperties": False},
    )

    mode: Literal["silent", "message", "consult"]
    message: str = Field(
        default="", max_length=2000,
        description=(
            "silent 时为空；message/consult 时正文约150字，能更短则更短。"
            "只包含一条带步号的关键证据和一个下一步建议或待回答的关键问题，不列多项方案。"
        ),
    )
    reply_kind: Literal["suggestion", "question", "analysis"] = "suggestion"
    issue_fingerprint: str = Field(
        default="", max_length=120,
        description=(
            "message/consult 涉及的问题指纹；同一根因或同一阻塞使用稳定短标签，"
            "例如 register_password_prompt。silent 可为空。"
        ),
    )
    # Loose on purpose: pins are an aid, so a bad id is skipped by the store instead of failing the reply.
    pin: list[str] = Field(
        default_factory=list, max_length=20,
        description="要置顶的账本事实编号（如 F49），只填 ledger_pins 里出现过的真实编号；没有就留空。",
    )
    unpin: list[str] = Field(
        default_factory=list, max_length=20,
        description="要取消置顶的编号；没有就留空。",
    )
    review_request: _ReviewRequest | None = Field(
        default=None,
        description=(
            "需要正式复盘时必须填写：completion=当前目标已有完成证据；"
            "condition_lost=必要条件失效且当前目标未覆盖恢复。"
            "prerequisite_unmet=新发现的必要前置条件已确认但尚未满足，且当前目标树未覆盖。"
            "stalled=当前目标已持续很多步、判据没有实质进展，可能过粗或路线不通。"
            "框架优先执行此控制信号，不受mode影响；普通建议或讨论填null。"
        ),
    )


@dataclass
class _Notice:
    reply: _ProgressReply
    record: dict[str, Any]
    delivered: bool = False
    received_step: int | None = None


class GoalTrajectoryObserver(AgentHook):
    """One in-flight check, one pending reply, and a coalesced latest trace horizon.

    Twenty is the observation window, never a cadence or a forced handoff threshold.
    Hooks run after trace persistence. The background task never mutates goals or
    live tools; a consult request gates future calls at the runner's safe boundary.
    """

    WINDOW = 20
    MESSAGE_COOLDOWN_STEPS = 3
    # 每 8 步观察一次，关键事件立即观察：新租约（焦点切换）的第一步、判据刚达成、
    # 同一失败重复、上次观察出错。原来只有 silent 后才隔 3 步，留言后立刻再看，
    # 实测每 3-5 步就给 Action 一条消息（7158d4：274 步 118 次观察、86 条消息），
    # 一半是战术建议、近一半是“仍待验证”。WINDOW=20 大于间隔，不会漏步。
    OBSERVE_INTERVAL_STEPS = 8
    # A goal this long without a formal review asks for one (reason=stalled): only formal
    # review can split a goal, and run ea3c67 ran coarse goals for 300 and 570 steps; at 150,
    # run 286397 still walked the wrong way for 150 steps before review.
    STALL_STEPS = 80

    def __init__(self) -> None:
        super().__init__(reraise=True)
        self.session: Any = None
        self.goal: Any = None
        self._authorization: Any = None
        self._bound_goal: Any = None
        self._provider: Any = None
        self._model_config: Any = None
        self._task: asyncio.Task[None] | None = None
        self._latest = 0
        self._checked = 0
        self._pending: _Notice | None = None
        self._last_message_fingerprint = ""
        self._last_message_step = 0
        self._observed_at: int | None = None  # None: not yet observed in this lease
        self._event = False
        self._seen_events: set[str] = set()
        # ponytail: in memory only; after a resume the count restarts for the current goal.
        self._stall_goal_id: str | None = None
        self._stall_since = 0
        # Consecutive stalls along one lineage: splitting a stalled goal creates a new id, so the
        # count follows descendants and resets when focus leaves for another branch.
        self._stall_streak = 0
        self._stall_streak_goal: str | None = None
        self._pins: ObserverPins | None = None

    def bind(self, session: Any, goal: Any) -> None:
        self.session, self.goal = session, goal

    def _current(self) -> bool:
        if self._authorization is None or self.goal is not self._bound_goal:
            return False
        current = self.goal.handoff.active_authorization
        # Delivery bookkeeping replaces the immutable task envelope without
        # ending its lease. Redispatch creates a new task_id; compare identity
        # rather than mutable notice/delivery fields to reject stale observers.
        return (
            current is not None
            and current.task_id == self._authorization.task_id
            and current.goal_id == self._authorization.goal_id
        )

    async def start(self, authorization: Any) -> None:
        await self.stop()
        if self.session is None or self.goal is None:
            return
        self._authorization = authorization
        self._bound_goal = self.goal
        # Pins survive lease changes and resumes; those of goals that just finished go now.
        self._pins = ObserverPins(self.session.run_dir)
        self._pins.prune(self.goal.runtime.tree)
        # A new Action lease starts observing on its first completed step. Its
        # window can include preceding history, explicitly labelled as history.
        self._latest = self.session.recorder.max_step_number()
        self._checked = self._latest
        if authorization.goal_id != self._stall_goal_id:  # leases come and go; the goal's age counts
            if not self._descends_from_streak_goal(authorization.goal_id):
                self._stall_streak = 0
            self._stall_goal_id, self._stall_since = authorization.goal_id, self._latest
        self._last_message_fingerprint = ""
        self._last_message_step = 0
        self._observed_at, self._event = None, False
        saved = self.goal.handoff.communications.pending_notice(authorization.task_id)
        if saved:
            payload = saved["notice"]
            self._pending = _Notice(
                _ProgressReply.model_validate(payload["reply"]),
                {**payload["record"], "exchange_id": saved["exchange_id"]},
                delivered=True, received_step=payload.get("received_step"),
            )

    def _journal(self, record: dict[str, Any], **fields: Any) -> None:
        try:
            with (self.session.run_dir / "goal_reflections.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(redact_tree({**record, **fields}), ensure_ascii=False) + "\n")
        except OSError:
            logger.debug("Goal trajectory journal unavailable")

    def _due(self) -> bool:
        """是否应发起一次后台观察：本租约首次、有关键事件，或距上次观察满间隔。"""
        if self._latest - self._checked <= 0:
            return False
        if self._observed_at is None or self._event:
            return True
        return self._latest - self._observed_at >= self.OBSERVE_INTERVAL_STEPS

    def _ledger_event(self) -> bool:
        """A criterion newly met or a failure newly repeated (ledger); each fires once per run."""
        try:
            state = json.loads((self.session.run_dir / LEDGER_SNAPSHOT).read_text(encoding="utf-8"))
        except (OSError, ValueError, AttributeError, TypeError):
            return False
        events = {f"met:{key}" for key, r in state.get("readings", {}).items() if r.get("satisfied")}
        events |= {f"repeat:{f['id']}" for f in state.get("failures", []) if f.get("count", 0) >= 2}
        new, self._seen_events = events - self._seen_events, self._seen_events | events
        return bool(new)

    def _notify(self, step: int) -> None:
        self._latest = max(self._latest, step)
        if self._ledger_event() and self._observed_at is not None:
            self._event = True
        if (
            self._current() and self._pending is None and self._due()
            and (self._task is None or self._task.done())
        ):
            self._task = asyncio.create_task(self._watch(), name="goal-trajectory-observer")

    async def _watch(self) -> None:
        while self._current() and self._pending is None and self._due():
            step = self._latest
            self._checked = step
            self._observed_at, self._event = step, False
            record: dict[str, Any] = {
                "timestamp": utc_now_iso(), "report_id": f"progress-{uuid4().hex}",
                "goal_id": self._authorization.goal_id,
                "authorization_id": self._authorization.task_id,
                "report_kind": "proactive", "trigger": "action_trajectory", "step": step,
                "window_start": max(1, step - self.WINDOW + 1), "window_end": step,
                "action_message": f"Action 最近至多 {self.WINDOW} 步轨迹，截止 step:{step}。",
            }
            try:
                # Dedicated provider avoids concurrent request state on Action's provider.
                if self._provider is None:
                    self._model_config = factory.goal_model_config(self.session.config)
                    self._provider = factory.make_provider(self._model_config)
                    driver = getattr(self.session, "_goal_driver", None)
                    if driver is not None:
                        self._provider = MeteredGoalProvider(self._provider, driver)
                evidence = recent_action_evidence(
                    self.session.recorder, record["window_start"], step,
                    max_steps=self.WINDOW, max_total_chars=18_000,
                    query=self._authorization.instruction,
                )
                context = build_observer_context(
                    self.goal,
                    recent_issue_fingerprints=(
                        (self._last_message_fingerprint,)
                        if self._last_message_fingerprint else ()
                    ),
                    mentioned=json.dumps(evidence, ensure_ascii=False, default=str),
                )
                # Reports omit automatic trajectory replay; this observer owns
                # the separate rolling twenty-step projection.
                context["current_goal_age"] = {
                    "since_step": self._stall_since, "elapsed_steps": step - self._stall_since,
                    "note": f"满 {self.STALL_STEPS} 步仍未正式复盘时，框架会自动以 stalled 请求复盘。",
                }
                candidates, omitted = ([], 0)
                pinned: list[dict[str, Any]] = []
                if self._pins is not None:
                    tree = self.goal.runtime.tree
                    pinned = self._pins.pinned_facts(tree, record["goal_id"])
                    candidates, omitted = self._pins.candidates(tree, record["goal_id"])
                context["ledger_pins"] = {
                    "pinned": pinned, "candidates": candidates, "omitted_candidates": omitted,
                    "note": "账本里带证据的已验证事实。pinned 是你为当前目标分支置顶的，原文来自账本；"
                            "candidates 是尚未筛选的新事实。账本是摘要，置顶里没有不等于没做过。",
                }
                context["action_trajectory"] = {
                    "window_start": record["window_start"], "window_end": step,
                    "steps": evidence,
                    "note": "按真实步号排列的历史摘录，可能含上一目标的收尾；以当前目标为准。"
                            "动作及回执有长度截断，缺失内容不能作为不存在或完成的证明。",
                }

                def validate(reply: _ProgressReply) -> _ProgressReply:
                    if reply.review_request is not None:
                        request = reply.review_request
                        if any(int(ref[5:]) > step for ref in request.evidence_refs):
                            raise ValueError("review_request cannot cite future steps")
                        message = reply.message.strip()
                        if not message:
                            # 提示词让 silent 留空留言，模型常给「silent + 完成请求」；
                            # 证据步号已通过校验，按原因补一句留言放行，而不是丢弃整条正确判断。
                            refs = "、".join(request.evidence_refs)
                            message = (
                                f"当前目标已有完成证据（{refs}），请正式复盘核对是否已完成。"
                                if request.reason == "completion" else
                                f"新前置条件已确认但尚未满足（{refs}），请正式复盘并建立前置目标。"
                                if request.reason == "prerequisite_unmet" else
                                f"当前目标长期没有实质进展（{refs}），请正式复盘：拆成更具体的目标或换路线。"
                                if request.reason == "stalled" else
                                f"必要执行条件已确认失效（{refs}），请正式复盘并确定恢复目标。"
                            )
                        # A formal control request must never become silence or
                        # a non-binding advisory because of a conflicting mode.
                        return reply.model_copy(update={"mode": "consult", "message": message})
                    if reply.mode != "silent" and not reply.message.strip():
                        raise ValueError("message/consult requires a non-empty message")
                    if reply.mode == "silent" and reply.message.strip():
                        raise ValueError("silent mode must not include a message")
                    return reply

                async with asyncio.timeout(120):
                    result = await request_structured_json(
                        self._provider,
                        [{"role": "system", "content": (
                            "你是 Goal Agent 的后台策略观察器，观察当前目标分支和最近至多20步真实回执，"
                            "并参考单独提供的最新一次记忆查询回执中与当前目标相关的历史经验。"
                            "默认 mode=silent。重点检查 Action 是否遗漏、误读或未利用近期回执中的关键事实，"
                            "以及是否偏离当前目标的验收标准。"
                            "发现一条会改变当前策略的重要遗漏时，用 mode=message：正文只写一条真实 step:N 证据"
                            "和一个下一步建议。可以提出未验证的下一步假设，但必须明确它仍待验证。"
                            "尚需共同判断计划、核实可能的前置条件或讨论方向时使用 mode=consult。"
                            "当前目标已有完成证据时填写 review_request reason=completion；"
                            "必要条件已确认失效且当前树没有恢复目标时填写 reason=condition_lost。"
                            "新发现完成当前目标所必需的前置条件，真实回执已确认该条件且当前尚未满足、"
                            "当前分支未覆盖时，必须填写 review_request reason=prerequisite_unmet，"
                            "evidence_refs 同时引用条件规则与当前未达标状态的真实步号（可为同一步）。"
                            "即使已有解决办法、Action 已开始补齐，也应先正式复盘更新目标树；"
                            "不得只发普通建议或仅用 mode=consult 等待 Action 再发起咨询。"
                            "仅有条件规则而无当前未满足的证据、条件仍是假设、已满足或已由当前分支覆盖时，"
                            "不要以 prerequisite_unmet 请求复盘；未知状态可建议核实。"
                            "程序会处理交流去重和控制状态；不要复述历史提醒。"
                            "message/consult 填稳定的 issue_fingerprint；silent 的 message 为空。"
                            "不操作环境、不直接改目标树。只输出符合 JSON 契约的结果。"
                            + PINS_POLICY + GAMEPLAY_SOURCE_POLICY
                        )}, {"role": "user", "content": json.dumps(redact_tree(context), ensure_ascii=False)}],
                        schema=_ProgressReply, schema_name="goal_progress_reply", validator=validate,
                        max_attempts=1,
                        call_kwargs={
                            "tools": [], "model": self._model_config.agents.defaults.model,
                            "temperature": 0, "retry_mode": "never", "caller": "goal_progress_reply",
                            "max_tokens": int(getattr(self.session.config.agents.defaults, "goal_reflection_max_tokens", 32_768)),
                        },
                        audit_path=self.session.run_dir / "goal_model_attempts.jsonl",
                        audit_context={"phase": "progress", "goal_id": record["goal_id"],
                                       "report_id": record["report_id"], "step": step},
                    )
                if not self._current():
                    self._journal(record, outcome="stale")
                    return
                self._apply_pins(result.value, record, [row["id"] for row in candidates])
                reply = self._with_stall_request(result.value, step)
                if reply is not result.value:
                    self._pending = _Notice(reply, record)
                elif result.value.mode == "silent":
                    self._journal(record, outcome="silent", action_advisory="")
                elif self._message_on_cooldown(result.value, step):
                    self._journal(
                        record, outcome="message_cooldown", action_advisory="",
                        suppressed_advisory=result.value.message.strip(),
                        issue_fingerprint=self._message_fingerprint(result.value),
                        previous_message_step=self._last_message_step,
                        cooldown_steps=self.MESSAGE_COOLDOWN_STEPS,
                    )
                else:
                    self._pending = _Notice(result.value, record)
            except asyncio.CancelledError:
                self._journal(record, outcome="cancelled")
                raise
            except Exception as exc:
                self._journal(record, outcome="progress_error", error_type=type(exc).__name__)
                self._event = True  # retry on the next new step, as before
                logger.debug("Goal trajectory check failed: {}", type(exc).__name__)
            # No polling or retry storm: only a newer persisted step permits
            # another request. Arrivals during this check collapse to _latest.

    def _apply_pins(self, reply: _ProgressReply, record: dict[str, Any], shown: list[str]) -> None:
        """Record the observer's choice; every candidate shown counts as screened for this goal."""
        if self._pins is None:
            return
        try:
            tree = self.goal.runtime.tree
            stats = self._pins.apply(
                tree, record["goal_id"], reply.pin, reply.unpin, screened=shown,
            )
            self._pins.prune(tree)
            if any(stats.values()):
                record["pins_applied"] = stats
        except Exception as exc:  # noqa: BLE001 - pins are an aid, not part of the control path
            logger.debug("Observer pins failed: {}", type(exc).__name__)

    def _descends_from_streak_goal(self, goal_id: str) -> bool:
        if not self._stall_streak or self._stall_streak_goal is None or self.goal is None:
            return False
        try:
            chain = self.goal.runtime.tree.active_chain(goal_id)
        except Exception:
            return False
        return any(node.goal_id == self._stall_streak_goal for node in chain[:-1])

    def _with_stall_request(self, reply: _ProgressReply, step: int) -> _ProgressReply:
        if reply.review_request is not None:
            self._stall_since = step  # any formal review restarts the clock
            return reply
        if step - self._stall_since < self.STALL_STEPS:
            return reply
        since, self._stall_since = self._stall_since, step
        self._stall_streak += 1
        self._stall_streak_goal = self._stall_goal_id
        count = self._stall_streak
        return reply.model_copy(update={
            "mode": "consult", "issue_fingerprint": "goal_stalled",
            "review_request": _ReviewRequest(reason="stalled", evidence_refs=[f"step:{max(1, since)}", f"step:{step}"]),
            "message": f"当前目标自 step:{since} 起已持续 {step - since} 步仍未完成（沿同一目标链第 {count} 次停滞），"
                       "请正式复盘：判断目标是否过粗、需拆成更具体的当前目标，或改走已查明的替代路线。"
                       "若是信息查询类目标，不要再往下拆出新的“查明”子目标，先想能否改用行动推进："
                       "两条路线至少有一条要改变世界状态后再观察，同一条查询路线停滞过一次后下次必须走行动路线，"
                       "上次留下的备选路线没试过就优先改走它；多次停滞且没有新线索时，上溯父目标，"
                       "优先改选并列的 open 叶子目标（outcome=continue，next_goal_id 填其 ID，不写 new_subgoals），"
                       "或在上层父目标下新建目标；reflection 须写出至少两条性质不同的路线，继续原目标必须指出新证据。",
        })

    def _ensure_exchange(self, notice):
        ledger = self.goal.handoff.communications
        previous = notice.record.get("exchange_id")
        row = ledger.notice(
            self._authorization, notice_id=notice.record["report_id"],
            requires_reply=notice.reply.mode == "consult" or notice.reply.review_request is not None,
            payload={"reply": notice.reply.model_dump(), "record": notice.record,
                     "received_step": notice.received_step},
        )
        notice.record["exchange_id"] = row["exchange_id"]
        received_changed = row["notice"].get("received_step") != notice.received_step
        row["notice"]["received_step"] = notice.received_step
        if previous is None or received_changed:
            self.goal.handoff.communication_changed()
        return row

    def _notice_text(self) -> str:
        notice = self._pending
        if notice is None:
            return ""
        exchange = self._ensure_exchange(notice)
        marker = (f"[交流 #{exchange['exchange_id']}｜Goal 发起｜历史记录重现时以同编号当前状态为准]\n")
        timing = (f"[Observation coverage ends at step:{notice.record['window_end']}; received for "
                  f"step:{notice.received_step if notice.received_step is not None else 'pending'}. Later receipts must be checked; "
                  "temporary discussion requirements apply only while this exchange awaits a response.]\n")
        if notice.reply.review_request is not None:
            return (
                "[GOAL 正式复盘请求]\n" + marker + timing + notice.reply.message.strip()
                + "\n框架将在安全边界收回控制权；停止派发后续环境操作，保持现有环境会话。"
                "目标是否完成由正式复盘核对最新回执后决定。\n[/GOAL 正式复盘请求]"
            )
        required = notice.reply.mode == "consult"
        instruction = (
            "Goal 主动要求讨论：暂停后续环境操作，立即单独调用 consult_goal，回应问题并补充最新证据；"
            "若目标已完成，立即 handoff_to_goal。保持环境进程存活。"
            if required else
            GOAL_GUIDANCE_POLICY
        )
        return (
            f"[GOAL 后台观察 — 截止 step:{notice.record['window_end']}]\n"
            f"{marker}"
            f"{notice.reply.message.strip()}\n"
            f"{timing}"
            f"{instruction}\n[/GOAL 后台观察]"
        )

    def _mark_delivered(self) -> None:
        notice = self._pending
        if notice is not None and not notice.delivered:
            notice.delivered = True
            if notice.received_step is None:
                notice.received_step = self.session.recorder.max_step_number() + 1
            self._ensure_exchange(notice)
            self._journal(
                notice.record, outcome="message", action_advisory=notice.reply.message.strip(),
                consultation_reply_kind=notice.reply.reply_kind,
                consultation_requested=notice.reply.mode == "consult",
                review_request=(notice.reply.review_request.model_dump()
                                if notice.reply.review_request is not None else None),
                delivered_at=utc_now_iso(), delivered_step=self.session.recorder.max_step_number() + 1,
            )
            if notice.reply.mode == "message" and notice.reply.review_request is None:
                self._last_message_fingerprint = self._message_fingerprint(notice.reply)
                self._last_message_step = int(notice.record.get("window_end") or 0)

    def _message_fingerprint(self, reply: _ProgressReply) -> str:
        explicit = " ".join(str(reply.issue_fingerprint or "").split()).lower()
        if explicit:
            return explicit
        text = str(reply.message or "").lower()
        text = re.sub(r"step[:：]?\s*\d+(?:\s*[-—~至到]\s*\d+)?", " step ", text)
        text = re.sub(r"\d+", "0", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:120]

    def _message_on_cooldown(self, reply: _ProgressReply, step: int) -> bool:
        if reply.mode != "message" or reply.review_request is not None:
            return False
        fingerprint = self._message_fingerprint(reply)
        if not fingerprint or fingerprint != self._last_message_fingerprint:
            return False
        return step - self._last_message_step < self.MESSAGE_COOLDOWN_STEPS

    def completion_guard(self) -> str | None:
        if self._current() and self._pending is not None and self._pending.reply.mode == "consult":
            self._mark_delivered()
            return self._notice_text()
        return None

    def take_review_request(self) -> dict[str, Any] | None:
        """Consume a current lease's request only at a runner safe boundary."""
        if not self._current() or self._pending is None or self._pending.reply.review_request is None:
            return None
        notice = self._pending
        latest = self.session.recorder.max_step_number()
        evidence = []
        for ref in notice.reply.review_request.evidence_refs:
            row = self.session.recorder.read_step(int(ref[5:]))
            if row is not None:
                evidence.append({
                    "step": row.step, "action": str(row.action)[:500],
                    "observation_excerpt": str(row.environment_response)[:4000],
                    "recorded_status": row.action_status,
                    "failure_category": row.failure_category,
                    "truncated": len(str(row.environment_response)) > 4000,
                })
        self._mark_delivered()
        result = {
            **notice.reply.review_request.model_dump(),
            "exchange_id": notice.record.get("exchange_id"),
            "report_id": notice.record["report_id"], "goal_id": self._authorization.goal_id,
            "authorization_id": self._authorization.task_id,
            "message": notice.reply.message.strip(),
            "observed_through_step": notice.record["window_end"],
            "handoff_through_step": latest, "trigger_observations": evidence,
            "latest_observations": recent_action_evidence(
                self.session.recorder, max(1, latest - 7), latest,
                max_steps=8, max_total_chars=8000,
                query=self._authorization.instruction,
            ),
            "note": "后台判断不是验收结论。对照触发回执与交接时更新的回执；"
                    "状态标签和正文冲突须核对原始记录，摘录缺失不表示事实不存在。",
        }
        self._pending = None
        return redact_tree(result)

    def review_dispatch_guard(self) -> str | None:
        if self._current() and self._pending is not None and self._pending.reply.review_request is not None:
            return self._notice_text()
        return None

    async def before_iteration(self, context: AgentHookContext) -> None:
        driver = getattr(self.session, "_goal_driver", None)
        if driver is not None:
            driver._check_budget()
        if not self._current():
            return
        if self._pending is not None:
            if self._pending.received_step is None:
                self._pending.received_step = context.step_number or context.iteration + 1
            context.set_context_item(
                item_id="goal_trajectory_notice", kind="runtime_notice",
                source="goal.trajectory", content=self._notice_text(),
                priority=95, required=True, max_tokens=2500,
                metadata={"sort_guidance": {
                    "task_id": self._authorization.task_id,
                    "issue": self._message_fingerprint(self._pending.reply),
                    "mode": self._pending.reply.mode,
                    "change_version": guidance_version(self._pending.reply.message),
                    "reply_kind": self._pending.reply.reply_kind,
                    "review": (self._pending.reply.review_request.model_dump()
                               if self._pending.reply.review_request else None),
                    "text_fingerprint": fingerprint(stable_text(self._pending.reply.message, transport=True)),
                    "observed_step": self._pending.record["window_end"],
                    "received_step": self._pending.received_step,
                }},
            )
            self._mark_delivered()
            if self._pending.reply.mode == "message" and self._pending.reply.review_request is None:
                self._pending = None
        self._notify(self._latest)

    async def before_execute_tools(self, context: AgentHookContext) -> None:
        reason = self.completion_guard()
        if reason and (
            self._pending.reply.review_request is not None
            or len(context.tool_calls) != 1
            or context.tool_calls[0].name not in {"consult_goal", "handoff_to_goal"}
        ):
            # A reply may arrive while Action is generating this tool batch.
            # Reject before execution, never cancel an already running tool.
            raise ActionRejected(reason)

    async def after_iteration(self, context: AgentHookContext) -> None:
        if not self._current():
            return
        returned_control = any(
            call.name in {"consult_goal", "handoff_to_goal"} for call in context.tool_calls
        ) and not any(event.get("status") in {"error", "rejected"} for event in context.tool_events)
        if context.stop_reason or returned_control:
            if self.review_dispatch_guard():
                # Keep a ready request until the runner collects the final
                # receipts, including tool-error and explicit-control exits.
                return
            await self.stop()
            return
        if context.tool_results and not any(
            event.get("status") == "rejected" for event in context.tool_events
        ):
            # WorkingMemoryHook has already persisted this exact step; avoid
            # rereading the complete trace at every tool boundary.
            if context.step_number is not None:
                self._notify(context.step_number)

    async def stop(self) -> None:
        self._authorization = None
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if self._pending is not None and not self._pending.delivered:
            self._journal(self._pending.record, outcome="stale")
            if self.goal is not None:
                row = self.goal.handoff.communications.get(self._pending.record.get("exchange_id"))
                if row and row["status"] == "awaiting_action":
                    row["status"] = "superseded"
                    self.goal.handoff.communication_changed()
        self._pending = None

    async def close(self) -> None:
        await self.stop()
        if self._provider is not None and self._provider is not getattr(self.session, "_provider", None):
            await self._provider.aclose()
        self._provider = None
