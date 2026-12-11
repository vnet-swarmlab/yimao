"""Shared execution loop for tool-using agents."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from sn_agent.runtime.action_outcome import (
    normalize_action_outcome,
    task_outcome_from_terminal,
)
from sn_agent.runtime.compiled_context import ContextBuildError
from sn_agent.runtime.completion_contract import CompletionContract
from sn_agent.runtime.context_item import (
    context_items_to_messages,
    without_context_markers,
)
from sn_agent.runtime.decision_postprocess import ActionRejected
from sn_agent.runtime.execution_commitment import ExecutionCommitmentGate
from sn_agent.runtime.hook import AgentHook, AgentHookContext
from sn_agent.runtime.kernel import AgentKernel
from sn_agent.runtime.message_origin import (
    is_human_message,
    mark_human_message,
    runtime_notice_kind,
    runtime_notice_message,
    strip_message_origin,
)
from sn_agent.runtime.observation import observation_envelope, observation_source
from sn_agent.runtime.output_recovery import output_tail, repeats_truncated_output
from sn_agent.runtime.progress_monitor import (
    MilestoneStagnationMonitor,
    PlanChurnMonitor,
    ProgressMonitor,
    StrategyEscalationGate,
    action_families,
)
from sn_agent.runtime.providers.base import LLMProvider, ToolCallRequest
from sn_agent.runtime.rust_dispatch import RustDispatch
from sn_agent.runtime.state import KernelPhase, RunState
from sn_agent.runtime.verification import VerificationQueue
from sn_agent.tools.registry import ToolRegistry
from sn_agent.utils.helpers import (
    build_assistant_message,
    estimate_message_tokens,
    find_legal_message_start,
    maybe_persist_tool_result,
    summarize_tool_result,
    truncate_text,
)
from sn_agent.utils.prompt_templates import render_template
from sn_agent.utils.runtime import (
    EMPTY_FINAL_RESPONSE_MESSAGE,
    all_tool_events_failed,
    build_budget_reassessment_message,
    build_exploration_recovery_message,
    build_finalization_retry_message,
    build_length_recovery_message,
    build_llm_error_recovery_message,
    build_milestone_stagnation_message,
    build_plan_churn_message,
    build_stuck_reflection_message,
    ensure_nonempty_tool_result,
    is_blank_text,
    repeated_external_lookup_error,
)

_DEFAULT_ERROR_MESSAGE = "Sorry, I encountered an error calling the AI model."
_PERSISTED_MODEL_ERROR_PLACEHOLDER = "[Assistant reply unavailable due to model error.]"
_TOOL_ERROR_HINT = "\n\n[Analyze the error above and try a different approach.]"
# 工具结果的步号前缀。模型引用证据时必须写 step:N，而 N 是运行时内部主键——
# 不打在它看得见的地方，它就只能猜或干脆不填（实测 20260904-143448 step 25：
# resolution 与 observed_state 都填齐，唯独漏掉 evidence_refs）。
_TOOL_STEP_LABEL_PREFIX = "[step:"
_MAX_EMPTY_RETRIES = 2
_MAX_LENGTH_RECOVERIES = 3
_MAX_OUTPUT_REGENERATIONS = 3  # Per incident, excluding the initial truncated response.
# Low-temperature decoding replays the same looping text, so each
# regeneration after a repeated truncation samples hotter to leave the loop.
_REGENERATION_TEMPERATURE = 0.7
# Looping reasoning burns the whole output allowance before any tool call. Each
# regeneration gets a short cap so a repeat fails fast; a decision needs far less.
_REGENERATION_MAX_TOKENS = 4096
# 模型请求返回 error 时，先原样快速重试若干次（应对被 provider 漏判的瞬时故障）；
# 仍失败则降级——注入一条恢复提示让模型换个做法继续，而不是终止整个任务。
# 最终由 max_iterations 兜底，避免持续错误时无限循环。
_MAX_LLM_ERROR_RETRIES = 3
# 连续降级仍不恢复就收手：上下文层面已无能为力，继续只是烧预算。
_MAX_LLM_ERROR_DEGRADES = 3
_LLM_ERROR_RETRY_BASE_DELAY = 2.0
_LLM_ERROR_RETRY_MAX_DELAY = 15.0
# After this many consecutive iterations where every tool call failed, inject a
# one-shot reflection nudge so the model stops repeating a failing approach.
_STUCK_ERROR_THRESHOLD = 3
_MAX_INJECTIONS_PER_TURN = 3
_MAX_INJECTION_CYCLES = 5
# 每个回合边界最多取几条转向消息。与注入分开计数：转向每轮都可能来，
# 用注入那套「累计 cycles 上限」会在长任务里过早封死纠偏通道。
_MAX_STEERING_PER_TURN = 3
# 持续推进收尾闸的防死锁放行窗口：闸后 <该间隔 内再次收尾视为"坚持收尾"，
# 直接放行。触发上限与检查点参数已配置化（AgentRunSpec 预算字段）。
_CONTINUATION_GATE_MIN_GAP = 3

_UNPARSED_TOOL_MARKERS = (
    re.compile(r"<function\s*=", re.IGNORECASE),
    re.compile(r"</?parameter(?:\s|>)", re.IGNORECASE),
    re.compile(r"</function>", re.IGNORECASE),
)
_TOOL_CALL_REPAIR_PROMPT = (
    "[Tool call format repair] Your previous response contains raw function/parameter "
    "markup instead of either a structured tool call or a user-facing final answer. "
    "If work remains, invoke the tool through the provided tool-call interface. If the "
    "objective is verified, return plain final text without tool markup."
)
# 连续多少次收尾被拦截后，在 guard 原文后追加升级指令。
# 阈值取 2：第 1 次拦截给模型一次按原提示自行改正的机会；第 2 次说明
# 同样的措辞不会通过，继续重发只是在烧上下文。
_DEFERRED_FINAL_ESCALATION_THRESHOLD = 2


def _escalate_deferred_final(guard_text: str, streak: int) -> str:
    """连击拦截时在 guard 原文后追加升级指令，原文本身不改写。"""
    if streak < _DEFERRED_FINAL_ESCALATION_THRESHOLD:
        return guard_text
    return (
        f"{guard_text}\n\n"
        f"[重复收尾拦截 ×{streak}] 你已连续 {streak} 次以文字收尾并被同一条件拦回，"
        "重复同样的措辞不会通过。本轮不要再输出收尾文字：改为调用工具去取得上面缺少的那项证据，"
        "或调用工具重新测量当前状态。若你判断该条件无法满足，也用工具记录阻塞原因，不要用文字声明完成。"
    )


_EMPTY_TOOL_NAME_REPAIR_PROMPT = (
    "[Tool call format repair] The previous response contained a function call with an empty "
    "tool name. Invoke one of the named tools from the provided schema and keep its arguments "
    "as a JSON object."
)


def _split_tool_step_label(content: str) -> tuple[str, str]:
    """拆出 ``[step:N]`` 前缀行，返回 (前缀, 正文)。没有前缀则前缀为空。"""

    if not content.startswith(_TOOL_STEP_LABEL_PREFIX):
        return "", content
    head, sep, rest = content.partition("\n")
    if not sep or not head.endswith("]"):
        return "", content
    return head, rest


def _label_tool_result_step(content: Any, trace_step: int) -> Any:
    """给工具结果打上它所属的轨迹步号，让模型能直接引用而不是猜。

    标注只在消息构造处做一次；截断保留头部，因此前缀始终存活。
    """

    if trace_step <= 0 or not isinstance(content, str):
        return content
    if content.startswith(_TOOL_STEP_LABEL_PREFIX):
        return content
    return f"[step:{trace_step}]\n{content}"


def _looks_like_unparsed_tool_call(text: str) -> bool:
    """Reject provider/model serialization leaks that would otherwise look like a final."""

    return sum(bool(pattern.search(text or "")) for pattern in _UNPARSED_TOOL_MARKERS) >= 2


_SNIP_SAFETY_BUFFER = 1024
_MAX_OUTPUT_WINDOW_FRACTION = 0.25
_MICROCOMPACT_KEEP_RECENT = 10
_MICROCOMPACT_MIN_CHARS = 500
_COMPACTABLE_TOOLS = frozenset(
    {
        "read_file",
        "exec",
        "python",
        "grep",
        "glob",
        "web_search",
        "web_fetch",
        "list_dir",
    }
)
_BACKFILL_CONTENT = "[Tool result unavailable — call was interrupted or lost]"


def _safe_monitor_observe(label: str, observe: Callable[..., Any], *args: Any) -> Any:
    """Keep advisory telemetry failures from terminating the execution loop."""
    try:
        return observe(*args)
    except Exception:
        logger.exception("{} monitor failed; continuing without this signal", label)
        return None


@dataclass(slots=True)
class AgentRunSpec:
    """Configuration for a single agent execution."""

    initial_messages: list[dict[str, Any]]
    tools: ToolRegistry
    model: str
    # ``None`` permits an unbounded tool loop for a narrowly-scoped internal
    # agent. Regular action-agent runs continue to provide an integer budget.
    max_iterations: int | None
    # ``None`` is used by task-memory runs: retain the tool result in context
    # instead of truncating it or creating a workspace-side spill file.
    max_tool_result_chars: int | None
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    # Optional provider-enforced tool selection. Ordinary Action turns leave
    # this unset; narrow framework maintenance turns may require one exact
    # registered tool without changing the shared provider interface.
    tool_choice: str | dict[str, Any] | None = None
    hook: AgentHook | None = None
    error_message: str | None = _DEFAULT_ERROR_MESSAGE
    max_iterations_message: str | None = None
    concurrent_tools: bool = False
    fail_on_tool_error: bool = False
    workspace: Path | None = None
    session_key: str | None = None
    context_window_tokens: int | None = None
    context_block_limit: int | None = None
    # The regular action path keeps its eager, narrow microcompaction policy.
    # Internal callers can instead defer summarizing tool receipts until the
    # complete request genuinely exceeds its input budget.
    tool_result_summary_on_budget_pressure: bool = False
    tool_result_summary_keep_recent: int = _MICROCOMPACT_KEEP_RECENT
    # ``None`` means every tool receipt is eligible.  The default deliberately
    # preserves the existing action-agent allowlist.
    tool_result_summary_tool_names: frozenset[str] | None = _COMPACTABLE_TOOLS
    provider_retry_mode: str = "standard"
    progress_callback: Any | None = None
    checkpoint_callback: Any | None = None
    injection_callback: Any | None = None
    # 转向通道：在**下一次模型调用之前**把消息插进上下文，用于运行中途纠偏。
    # injection_callback 也会在工具批次后取用，不能用作“整个任务结束后”的队列。
    steering_callback: Any | None = None
    # Read-only notification of the actual governed request; UI delivery receipts only.
    model_input_callback: Callable[[list[dict[str, Any]], int], None] | None = None
    # 工具结果的客观进度提取器；无显式信号时熔断器自动保持静默。
    progress_extractor: Callable[[Any], "float | None"] | None = None
    # Source boundary for plain-text metrics. Structured progress contracts are
    # accepted by the filter regardless of their tool source.
    progress_source_filter: Callable[[Any, Any], bool] | None = None
    require_objective_gain: bool = False
    # 持续成长型任务的收尾闸：入参 (used, total) 迭代数，返回注入文本则拦截
    # 本次 final 并继续；返回 None 放行。触发策略由调用方闭包决定，runner 只做
    # 防死锁约束（触发上限 + 坚持即放行）。
    continuation_gate: Callable[[int, int], str | None] | None = None
    # Explicit lifecycle guard supplied by tools. Unlike the heuristic
    # continuation gate, this has no trigger cap: a reported running task must
    # not be presented as finished.
    completion_guard: Callable[[], str | None] | None = None
    # Isolated evaluation runs may stop as soon as a deterministic plan probe
    # proves every declared objective complete. Production conversations leave
    # this unset so the model still writes the final user-facing response.
    evaluation_completion_probe: Callable[[], str | None] | None = None
    # Strong action-oriented tasks may require adapter-reported terminal evidence.
    completion_contract: CompletionContract | None = None
    # Project newly observed objective evidence into session-owned state such as
    # the visible task plan. The callback must not mutate conversation history.
    objective_update_callback: Callable[[CompletionContract], None] | None = None
    # Candidate solutions discovered by any adapter are verified before broad exploration.
    verification_queue: VerificationQueue | None = None
    # Explicit execute-to-completion tasks must convert exploration into a
    # bound verification after this many evidence-free tool iterations.
    execution_commitment_threshold: int = 6
    execution_failure_budget: int = 6
    # ---- 预算策略（源自 agents.budget 配置；缺省 = 原硬编码行为）----
    # 用掉这些比例的迭代预算仍未完成时，各强制复盘一次（通用兜底）。
    # 仅对预算 ≥ budget_checkpoint_min_iters 的长程 run 生效。
    budget_checkpoint_fractions: tuple[float, ...] = (0.5, 0.8)
    budget_checkpoint_min_iters: int = 30
    # 收尾闸累计触发上限（防死锁：达到后一律放行）
    max_continuation_gates: int = 3
    # token 硬上限（prompt + completion 累计），与 max_iterations 并列的终止条件。
    # None = 不限制。
    max_total_tokens: int | None = None
    # 预算耗尽（迭代数或 token）时把默认的一句话终止说明换成结构化交接：
    # 入参是默认说明，返回用于终局回答的完整文本。None = 保持默认一句话。
    handoff_callback: Callable[[str], str] | None = None
    # ---- Context research baseline (opt-in; legacy-equivalent by default) ----
    context_engine: Any | None = None  # FocusContextCompiler for Action sessions
    task_epoch_fn: Callable[[], int] | None = None
    # Explicit lifecycle owner. AgentSession supplies a persistent kernel;
    # direct Runner users get an in-memory kernel with identical semantics.
    kernel: AgentKernel | None = None
    # Number of immutable trace steps that predate this runner segment. Event
    # steps and evidence references stay globally unique across resumed turns.
    trace_step_offset: int = 0
    # Recorder-backed allocator for the next immutable trace step. Loop
    # iterations are not trace identity: provider recovery and empty responses
    # intentionally do not create AgentStep records.
    trace_step_fn: Callable[[], int] | None = None
    # Optional control-plane pause. Called after a completed tool batch; it
    # preserves the runner's observations/checkpoints and never closes tools.
    action_handoff: Callable[[AgentHookContext], tuple[str, str] | None] | None = None
    # Framework-owned control requests, polled only when no tool is in flight.
    action_boundary_handoff: Callable[[], tuple[str, str] | None] | None = None
    # Non-consuming guard for pending calls within a partially executed batch.
    # Receives the exact call about to execute so a narrow control-plane
    # exception (such as a mandatory memory flush) cannot accidentally allow
    # unrelated calls.
    action_dispatch_guard: Callable[[ToolCallRequest], str | None] | None = None
    # May defer a text-only Action handoff.  The candidate final text is
    # supplied so Goal coordination can distinguish a real report from a
    # repeated "wait for Goal" no-op without inspecting model history.
    action_review_guard: Callable[[str], str | None] | None = None


@dataclass(slots=True)
class AgentRunResult:
    """Outcome of a shared agent execution."""

    final_content: str | None
    messages: list[dict[str, Any]]
    tools_used: list[str] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    stop_reason: str = "completed"
    task_outcome: str = "unverified"
    error: str | None = None
    tool_events: list[dict[str, str]] = field(default_factory=list)
    had_injections: bool = False
    run_state: RunState | None = None


class AgentRunner:
    """Run a tool-capable LLM loop without product-layer concerns."""

    def __init__(self, provider: LLMProvider, io_recorder: Any = None):
        self.provider = provider
        # LLM I/O 原始级日志记录器（默认 None = 关闭，零开销）。
        self.io_recorder = io_recorder

    @staticmethod
    def _merge_message_content(left: Any, right: Any) -> str | list[dict[str, Any]]:
        if isinstance(left, str) and isinstance(right, str):
            return f"{left}\n\n{right}" if left else right

        def _to_blocks(value: Any) -> list[dict[str, Any]]:
            if isinstance(value, list):
                return [
                    item if isinstance(item, dict) else {"type": "text", "text": str(item)}
                    for item in value
                ]
            if value is None:
                return []
            return [{"type": "text", "text": str(value)}]

        return _to_blocks(left) + _to_blocks(right)

    @classmethod
    def _append_injected_messages(
        cls,
        messages: list[dict[str, Any]],
        injections: list[dict[str, Any]],
    ) -> None:
        """Append injected user messages while preserving role alternation."""
        for injection in injections:
            injection = mark_human_message(injection)
            if (
                messages
                and injection.get("role") == "user"
                and messages[-1].get("role") == "user"
                and is_human_message(messages[-1])
            ):
                merged = dict(messages[-1])
                merged["content"] = cls._merge_message_content(
                    merged.get("content"),
                    injection.get("content"),
                )
                merged = mark_human_message(merged)
                messages[-1] = merged
                continue
            messages.append(injection)

    @staticmethod
    def _queue_runtime_notice(
        pending: dict[str, dict[str, Any]],
        message: dict[str, Any] | str,
        *,
        kind: str | None = None,
    ) -> None:
        """Queue one request-scoped notice, replacing the same notice family."""
        if isinstance(message, dict):
            content = message.get("content")
            notice_kind = (
                runtime_notice_kind(
                    message,
                    allow_legacy_prefix=False,
                )
                or kind
            )
        else:
            content = message
            notice_kind = kind
        if not notice_kind:
            raise ValueError("runtime notice requires an explicit kind")
        pending[notice_kind] = runtime_notice_message(content, notice_kind)

    @staticmethod
    def _publish_runtime_notices(
        context: AgentHookContext,
        pending: dict[str, dict[str, Any]],
    ) -> None:
        """Move pending notices into typed ephemeral context for this request."""
        for notice_kind, message in pending.items():
            context.set_context_item(
                item_id=f"runtime_notice:{notice_kind}",
                kind="runtime_notice",
                source=f"runtime.notice.{notice_kind}",
                content=str(message.get("content") or ""),
                priority=70,
                required=False,
                max_tokens=2_048,
            )
        pending.clear()

    async def _try_drain_injections(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        assistant_message: dict[str, Any] | None,
        injection_cycles: int,
        *,
        phase: str = "after error",
        iteration: int | None = None,
    ) -> tuple[bool, int]:
        """Drain pending injections. Returns (should_continue, updated_cycles).

        If injections are found and we haven't exceeded _MAX_INJECTION_CYCLES,
        append them to *messages* (and emit a checkpoint if *assistant_message*
        and *iteration* are both provided) and return (True, cycles+1) so the
        caller continues the iteration loop.  Otherwise return (False, cycles).
        """
        if injection_cycles >= _MAX_INJECTION_CYCLES:
            return False, injection_cycles
        injections = await self._drain_injections(spec)
        if not injections:
            return False, injection_cycles
        injection_cycles += 1
        if assistant_message is not None:
            messages.append(assistant_message)
            if iteration is not None:
                await self._emit_checkpoint(
                    spec,
                    {
                        "phase": "final_response",
                        "iteration": iteration,
                        "model": spec.model,
                        "assistant_message": assistant_message,
                        "completed_tool_results": [],
                        "pending_tool_calls": [],
                    },
                )
        self._append_injected_messages(messages, injections)
        logger.info(
            "Injected {} follow-up message(s) {} ({}/{})",
            len(injections),
            phase,
            injection_cycles,
            _MAX_INJECTION_CYCLES,
        )
        return True, injection_cycles

    async def _drain_injections(self, spec: AgentRunSpec) -> list[dict[str, Any]]:
        """Drain pending user messages via the injection callback.

        Returns normalized user messages (capped by
        ``_MAX_INJECTIONS_PER_TURN``), or an empty list when there is
        nothing to inject. Messages beyond the cap are logged so they
        are not silently lost.
        """
        return await self._drain_message_callback(
            spec.injection_callback,
            _MAX_INJECTIONS_PER_TURN,
            "injection",
        )

    async def _drain_steering(self, spec: AgentRunSpec) -> list[dict[str, Any]]:
        """取回合边界的转向消息（下一次模型调用之前进入上下文）。

        与 ``_drain_injections`` 共用归一化逻辑，只是取用时机不同：转向在每轮
        开头取，注入在模型调用之后/错误路径/收尾时取。
        """
        return await self._drain_message_callback(
            spec.steering_callback,
            _MAX_STEERING_PER_TURN,
            "steering",
        )

    @staticmethod
    async def _drain_message_callback(
        callback: Any | None,
        limit: int,
        label: str,
    ) -> list[dict[str, Any]]:
        """调用消息回调并归一化成 user 消息列表。

        超过 ``limit`` 的部分会记日志后丢弃，不静默吞掉。回调抛异常只记录不
        上抛——取不到追加消息不该让整个 run 挂掉。
        """
        if callback is None:
            return []
        try:
            signature = inspect.signature(callback)
            accepts_limit = "limit" in signature.parameters or any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in signature.parameters.values()
            )
            items = await (callback(limit=limit) if accepts_limit else callback())
        except Exception:
            logger.exception("{}_callback failed", label)
            return []
        if not items:
            return []
        messages: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, dict) and item.get("role") == "user" and "content" in item:
                messages.append(dict(item))
                continue
            text = getattr(item, "content", str(item))
            if text.strip():
                messages.append({"role": "user", "content": text})
        if len(messages) > limit:
            dropped = len(messages) - limit
            logger.warning(
                "{} callback returned {} messages, capping to {} ({} dropped)",
                label.capitalize(),
                len(messages),
                limit,
                dropped,
            )
            messages = messages[:limit]
        return messages

    async def run(self, spec: AgentRunSpec) -> AgentRunResult:
        kernel = spec.kernel or AgentKernel(spec.session_key or "anonymous")
        spec.kernel = kernel
        try:
            async with RustDispatch(
                spec.max_iterations,
                spec.max_total_tokens,
                spec.budget_checkpoint_fractions,
                spec.budget_checkpoint_min_iters,
            ) as dispatch:
                return await self._run_loop(spec, dispatch)
        except BaseException as exc:
            stop_reason = "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
            kernel.fail(exc, stop_reason=stop_reason)
            raise

    async def _run_loop(self, spec: AgentRunSpec, dispatch: RustDispatch) -> AgentRunResult:
        hook = spec.hook or AgentHook()
        assert spec.kernel is not None
        kernel = spec.kernel
        kernel.start(
            model=spec.model,
            max_iterations=spec.max_iterations,
            step_offset=spec.trace_step_offset,
        )
        messages = list(spec.initial_messages)
        if spec.completion_contract is not None:
            contract_guidance = spec.completion_contract.execution_guidance()
            if contract_guidance:
                for index, message in enumerate(messages):
                    if message.get("role") != "system":
                        continue
                    content = str(message.get("content") or "")
                    if "[Objective contract: adapter protocol]" not in content:
                        messages[index] = {
                            **message,
                            "content": content + "\n\n" + contract_guidance,
                        }
                    break
        final_content: str | None = None
        tools_used: list[str] = []
        usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
        error: str | None = None
        stop_reason = "completed"
        tool_events: list[dict[str, str]] = []
        external_lookup_counts: dict[str, int] = {}
        empty_content_retries = 0
        length_recovery_count = 0
        previous_length_output = ""
        length_partial_messages: list[dict[str, Any]] = []
        output_regenerations = 0
        previously_recovered = False
        regeneration_temperature: float | None = None
        regeneration_max_tokens: int | None = None
        llm_error_retries = 0
        llm_error_degrades = 0
        had_injections = False
        injection_cycles = 0
        # Framework guidance is visible for the next request only.  Keeping it
        # outside canonical history prevents advisory text from becoming an
        # ever-growing pseudo user contract on long runs.
        pending_runtime_notices: dict[str, dict[str, Any]] = {}
        # Stuck detection: count consecutive all-failed iterations; inject one
        # reflection nudge per failure streak.
        consecutive_failed_iters = 0
        reflection_injected_this_streak = False
        last_heuristic_notice = -6
        strict_execution = (
            bool(
                spec.completion_contract is not None
                and spec.completion_contract.requires_terminal_evidence
            )
            or spec.require_objective_gain
        )
        progress_monitor = ProgressMonitor(
            require_objective_gain=strict_execution,
            readonly_tools=getattr(spec.tools, "read_only_tools", None),
        )
        milestone_monitor = MilestoneStagnationMonitor(
            window=12,
            extractor=spec.progress_extractor,
            source_filter=spec.progress_source_filter,
        )
        plan_churn_monitor = PlanChurnMonitor()
        strategy_gate = StrategyEscalationGate()
        execution_gate = ExecutionCommitmentGate(
            spec.execution_commitment_threshold,
            spec.execution_failure_budget,
            # 取实时契约：判据的 observed_value 每步都可能被回填，拒发消息里
            # 附的必须是当下的值，而不是建门禁时的快照。
            pending_criteria=(
                lambda: (
                    [item.to_dict() for item in spec.completion_contract.criteria]
                    if spec.completion_contract is not None
                    else []
                )
            ),
            # 每次现取：define_tool 可在 run 中途注册会话工具，建门禁时的快照会漏掉它。
            # 外部构造/精简的 registry 可能没有这个方法，缺失时等价于「没有会话工具」。
            session_tools=getattr(spec.tools, "interactive_session_tools", None),
            readonly_tools=getattr(spec.tools, "read_only_tools", None),
        )
        continuation_gate_count = 0
        last_continuation_gate_iteration: int | None = None
        last_terminal_outcome: str | None = None
        # 同一收尾被各类 guard 连续拦截的次数。实测一次 run 里模型连发 13 次
        # final answer、每次都被同一条 guard 原样拦回，每次都是一轮满上下文
        # 请求（约 8.5 万 token）。计数器在真正执行工具时归零。
        deferred_final_streak = 0

        while (turn := await dispatch.next_turn(self._used_tokens(usage))) is not None:
            iteration, token_budget_exhausted = turn
            # The dispatcher admits a complete iteration after the preceding
            # one has settled, so a budget never cuts a tool transaction short.
            if token_budget_exhausted:
                used_tokens = self._used_tokens(usage)
                stop_reason = "token_budget_exhausted"
                final_content = self._budget_handoff(
                    spec,
                    render_template(
                        "agent/token_budget_message.md",
                        strip=True,
                        used_tokens=used_tokens,
                        max_total_tokens=spec.max_total_tokens,
                    ),
                )
                self._append_final_message(messages, final_content)
                logger.warning(
                    "Token budget exhausted on turn {} for {} ({}/{} tokens)",
                    iteration,
                    spec.session_key or "default",
                    used_tokens,
                    spec.max_total_tokens,
                )
                break
            # 外部任务租约时钟：一个进程已死、生命周期再也不会回报 completed 的
            # 条目会永久禁止收尾，且状态跨重启持久化加载。按决策步计时，超期未刷新
            # 的条目自动退出阻断集合。
            external_tasks = getattr(spec.tools, "external_tasks", None)
            tick = getattr(external_tasks, "tick", None)
            if callable(tick):
                tick()
            kernel.transition(KernelPhase.PREPARE_CONTEXT, iteration)
            # 转向消息在回合边界、进入上下文治理**之前**取用，这样它和普通用户
            # 消息走完全相同的管线，当轮即可达模型。放在 hook 之前是因为 hook
            # 可能依赖完整的消息尾部做结构性增删。
            steering = await self._drain_steering(spec)
            if steering:
                self._append_injected_messages(messages, steering)
                logger.info(
                    "Steering: {} message(s) entered context at turn {}",
                    len(steering),
                    iteration,
                )
            # hook 先于治理管线运行：hook 对消息的结构性增删（如尾部动态上下文
            # 消息的删旧+追新，P3⑨）必须进入本轮 messages_for_model 才可达模型。
            context = AgentHookContext(iteration=iteration, messages=messages)
            if spec.trace_step_fn is not None:
                try:
                    context.step_number = max(1, int(spec.trace_step_fn()))
                except Exception:
                    logger.exception("Failed to allocate authoritative trace step")
            if context.step_number is None:
                context.step_number = spec.trace_step_offset + iteration + 1
            trace_step = context.step_number
            await hook.before_iteration(context)
            if handoff := await self._action_boundary_handoff(spec, context, messages, hook):
                stop_reason, final_content = handoff
                break
            self._publish_runtime_notices(context, pending_runtime_notices)
            pre_governance_messages = list(messages)
            tools_for_model = spec.tools.get_definitions()
            context_build_blocked = False
            governance_spec = self._reserve_fixed_context(spec, context.fixed_context_messages)
            if spec.context_engine is not None:
                # The focus compiler owns the whole Action view (governance v3).
                try:
                    compiled = await spec.context_engine.build(
                        messages,
                        tools=spec.tools.get_definitions(),
                        model=spec.model,
                        context_window_tokens=spec.context_window_tokens or 65_536,
                        requested_output_tokens=self._context_output_reserve(spec),
                        configured_input_cap=governance_spec.context_block_limit,
                        task_epoch=spec.task_epoch_fn() if spec.task_epoch_fn is not None else 1,
                        iteration=trace_step - 1,
                        context_items=list(context.context_items.values()),
                        suppressed_markers=context.suppressed_context_markers,
                    )
                    pre_governance_messages = compiled.messages
                    if compiled.tools is not None:
                        tools_for_model = compiled.tools
                except Exception as exc:
                    kind = exc.kind if isinstance(exc, ContextBuildError) else "engine_failure"
                    error = f"Context build blocked ({kind}): {type(exc).__name__}: {exc}"
                    final_content = error
                    stop_reason = "context_build_blocked"
                    context.error = error
                    context.stop_reason = stop_reason
                    context.final_content = final_content
                    self._append_final_message(messages, final_content)
                    await hook.after_iteration(context)
                    context_build_blocked = True
            elif context.context_items:
                pre_governance_messages = without_context_markers(
                    pre_governance_messages,
                    context.suppressed_context_markers,
                ) + context_items_to_messages(list(context.context_items.values()))
            elif context.suppressed_context_markers:
                pre_governance_messages = without_context_markers(
                    pre_governance_messages,
                    context.suppressed_context_markers,
                )
            if context_build_blocked:
                break
            try:
                # Keep the persisted conversation untouched. Runs without a
                # compiler (internal helper agents) keep the inline budget pass.
                if spec.context_engine is not None:
                    messages_for_model = pre_governance_messages
                else:
                    messages_for_model = self._drop_orphan_tool_results(pre_governance_messages)
                    messages_for_model = self._backfill_missing_tool_results(messages_for_model)
                    if spec.tool_result_summary_on_budget_pressure:
                        messages_for_model = self._apply_tool_result_budget(spec, messages_for_model)
                        if self._exceeds_context_input_budget(
                            governance_spec, messages_for_model, tools=tools_for_model,
                        ):
                            messages_for_model = self._microcompact(
                                messages_for_model,
                                keep_recent=spec.tool_result_summary_keep_recent,
                                tool_names=spec.tool_result_summary_tool_names,
                            )
                    else:
                        messages_for_model = self._microcompact(messages_for_model)
                        messages_for_model = self._apply_tool_result_budget(spec, messages_for_model)
                    messages_for_model = self._snip_history(
                        governance_spec,
                        messages_for_model,
                        tools=tools_for_model,
                    )
                    messages_for_model = self._drop_orphan_tool_results(messages_for_model)
                    messages_for_model = self._backfill_missing_tool_results(messages_for_model)
            except Exception as exc:
                logger.warning(
                    "Context governance failed on turn {} for {}: {}; applying minimal repair",
                    iteration,
                    spec.session_key or "default",
                    exc,
                )
                try:
                    messages_for_model = self._drop_orphan_tool_results(pre_governance_messages)
                    messages_for_model = self._backfill_missing_tool_results(messages_for_model)
                except Exception:
                    messages_for_model = pre_governance_messages
            try:
                messages_for_model = await self._finalize_context(
                    governance_spec, messages_for_model, tools=tools_for_model, trace_step=trace_step,
                )
                messages_for_model = self._with_fixed_context_messages(
                    messages_for_model, context.fixed_context_messages,
                )
            except (ContextBuildError, RuntimeError) as exc:
                error = f"Context final gate blocked: {exc}"
                final_content = error
                stop_reason = "context_build_blocked"
                context.error = error
                context.stop_reason = stop_reason
                context.final_content = final_content
                self._append_final_message(messages, final_content)
                await hook.after_iteration(context)
                break
            if handoff := await self._action_boundary_handoff(spec, context, messages, hook):
                stop_reason, final_content = handoff
                break
            _llm_started = time.monotonic()
            kernel.transition(
                KernelPhase.REQUEST_MODEL,
                iteration,
                {"message_count": len(messages_for_model)},
            )
            # One-shot: only the generation right after a repeated truncation.
            request_temperature, regeneration_temperature = regeneration_temperature, None
            request_max_tokens, regeneration_max_tokens = regeneration_max_tokens, None
            response = await self._request_model(
                spec, messages_for_model, hook, context, tools=tools_for_model,
                temperature=request_temperature, max_tokens_cap=request_max_tokens,
            )
            context_recovery_exhausted = False
            if self._is_context_too_long(response):
                first_usage = self._usage_dict(response.usage)
                if spec.context_engine is not None:
                    try:
                        recovered = await spec.context_engine.build(
                            messages,
                            tools=spec.tools.get_definitions(),
                            model=spec.model,
                            context_window_tokens=spec.context_window_tokens or 65_536,
                            requested_output_tokens=self._context_output_reserve(spec),
                            configured_input_cap=governance_spec.context_block_limit,
                            task_epoch=spec.task_epoch_fn() if spec.task_epoch_fn is not None else 1,
                            iteration=trace_step - 1,
                            recovery=True,
                            context_items=list(context.context_items.values()),
                            suppressed_markers=context.suppressed_context_markers,
                        )
                        recovery_tools = (
                            recovered.tools if recovered.tools is not None else spec.tools.get_definitions()
                        )
                        recovery_messages = await self._finalize_context(
                            governance_spec, recovered.messages, tools=recovery_tools,
                            trace_step=trace_step, recovery=True,
                        )
                        recovery_messages = self._with_fixed_context_messages(
                            recovery_messages, context.fixed_context_messages,
                        )
                        response = await self._request_model(
                            spec,
                            recovery_messages,
                            hook,
                            context,
                            tools=recovery_tools,
                            temperature=request_temperature,
                            max_tokens_cap=request_max_tokens,
                        )
                        response.usage = self._merge_usage(
                            first_usage,
                            self._usage_dict(response.usage),
                        )
                    except Exception as exc:
                        logger.warning(
                            "Context-too-long recovery failed for {}: {}",
                            spec.session_key or "default",
                            exc,
                        )
                if self._is_context_too_long(response):
                    context_recovery_exhausted = True
            context.llm_duration_ms = int((time.monotonic() - _llm_started) * 1000)
            invalid_tool_call_count = sum(
                not str(call.name or "").strip() for call in response.tool_calls
            )
            if invalid_tool_call_count:
                response.tool_calls = [
                    call for call in response.tool_calls if str(call.name or "").strip()
                ]
                logger.warning(
                    "Dropped {} empty-name tool call(s) on turn {} for {}",
                    invalid_tool_call_count,
                    iteration,
                    spec.session_key or "default",
                )
            # Normalize schema-driven argument quirks before policy gates inspect
            # them. Otherwise a provider's double-encoded nested object is
            # repairable by ToolRegistry but gets rejected earlier by the
            # execution-commitment gate and can never reach that repair layer.
            tool_getter = getattr(spec.tools, "get", None)
            if callable(tool_getter):
                for call in response.tool_calls:
                    try:
                        tool = tool_getter(call.name)
                        caster = getattr(tool, "cast_params", None)
                        normalized = (
                            caster(call.arguments)
                            if callable(caster) and isinstance(call.arguments, dict)
                            else None
                        )
                        if isinstance(normalized, dict):
                            call.arguments = normalized
                    except Exception:
                        logger.exception(
                            "Failed to normalize arguments for tool {}",
                            call.name,
                        )
            context.model = spec.model
            raw_usage = self._usage_dict(response.usage)
            context.response = response
            context.usage = dict(raw_usage)
            context.tool_calls = list(response.tool_calls)
            self._accumulate_usage(usage, raw_usage)
            kernel.transition(KernelPhase.VALIDATE_DECISION, iteration)
            kernel.emit(
                "model_completed",
                {
                    "finish_reason": response.finish_reason,
                    "tool_calls": [call.name for call in response.tool_calls],
                    "dropped_invalid_tool_calls": invalid_tool_call_count,
                    "usage": raw_usage,
                    "has_content": bool(response.content),
                    "error_code": response.error_code,
                    "error_status_code": response.error_status_code,
                },
                step=trace_step,
            )
            # A Goal request may arrive during generation. Preserve usage, but
            # do not append or execute the now-superseded proposed tool calls.
            if handoff := await self._action_boundary_handoff(spec, context, messages, hook):
                stop_reason, final_content = handoff
                break
            # 一旦拿到非 error 响应，连续错误计数清零（错误连击被打断）。
            if response.finish_reason != "error":
                llm_error_retries = 0
                llm_error_degrades = 0

            if invalid_tool_call_count and not response.has_tool_calls:
                messages.append(
                    build_assistant_message(
                        response.content or "(invalid empty-name tool call omitted)",
                        reasoning_content=response.reasoning_content,
                        thinking_blocks=response.thinking_blocks,
                        provider_state=response.provider_state,
                    )
                )
                self._queue_runtime_notice(
                    pending_runtime_notices,
                    _EMPTY_TOOL_NAME_REPAIR_PROMPT,
                    kind="empty_tool_name_repair",
                )
                await hook.after_iteration(context)
                continue

            if response.has_tool_calls:
                if hook.wants_streaming():
                    await hook.on_stream_end(context, resuming=True)

                # 入 history 前转换 assistant 文本（如剥离 decision block）；
                # 只动 content，不动 thinking_blocks/tool_calls（thinking 回传约束）
                history_text = hook.transform_assistant_text(context, response.content or "")
                assistant_message = build_assistant_message(
                    history_text,
                    tool_calls=[tc.to_openai_tool_call() for tc in response.tool_calls],
                    reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                    provider_state=response.provider_state,
                )
                messages.append(assistant_message)
                tools_used.extend(tc.name for tc in response.tool_calls)
                await self._emit_checkpoint(
                    spec,
                    {
                        "phase": "awaiting_tools",
                        "iteration": iteration,
                        "model": spec.model,
                        "assistant_message": assistant_message,
                        "completed_tool_results": [],
                        "pending_tool_calls": [
                            tc.to_openai_tool_call() for tc in response.tool_calls
                        ],
                    },
                )

                kernel.transition(
                    KernelPhase.EXECUTE_ACTIONS,
                    iteration,
                    {"tool_calls": [call.name for call in response.tool_calls]},
                )
                try:
                    await hook.before_execute_tools(context)
                except ActionRejected as rejection:
                    # 拒发本轮动作：不执行工具，为每个 tool call 合成拒绝
                    # result 反馈模型自愈重试（设计文档第12章 unsafe/parse 断言）
                    rejection_text = f"Action rejected: {rejection.reason}"
                    rejected_results = [rejection_text] * len(response.tool_calls)
                    context.tool_results = list(rejected_results)
                    # 补 rejected 事件：否则 after_iteration 的消费方（记忆闭环）
                    # 看到空事件会把被拒动作误当成功经验（审查修复）。与正常路径
                    # 一致：累积列表 extend、context 只放本轮事件（context.tool_events
                    # 若留上一轮的累积值，本轮状态判断会被历史事件污染）。
                    rejected_events = [
                        {
                            "name": tool_call.name,
                            "status": "rejected",
                            "detail": rejection_text[:120],
                        }
                        for tool_call in response.tool_calls
                    ]
                    tool_events.extend(rejected_events)
                    context.tool_events = list(rejected_events)
                    rejected_outcomes = [
                        normalize_action_outcome(call.name, result, event)
                        for call, result, event in zip(
                            response.tool_calls, rejected_results, rejected_events
                        )
                    ]
                    context.action_outcomes = list(rejected_outcomes)
                    for tool_call in response.tool_calls:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "name": tool_call.name,
                                "content": rejection_text,
                            }
                        )
                    logger.warning(
                        "Rejected {} tool call(s) at iteration {}: {}",
                        len(response.tool_calls),
                        iteration,
                        rejection.reason,
                    )
                    await hook.after_iteration(context)
                    kernel.transition(KernelPhase.REDUCE_EVENTS, iteration)
                    kernel.emit(
                        "actions_reduced",
                        {
                            "events": rejected_events,
                            "outcomes": [item.to_event_payload() for item in rejected_outcomes],
                        },
                        step=trace_step,
                    )
                    if handoff := await self._action_boundary_handoff(
                        spec, context, messages, hook, iteration_recorded=True,
                    ):
                        stop_reason, final_content = handoff
                        break
                    continue

                # 参数规范化必须发生在门禁**之前**：门禁此前读的是模型原样吐出的
                # 参数，而「双重编码的 JSON 对象」等畸形写法要到 _run_tool 里的
                # prepare_call 才会被修复——于是能被修好的调用先被门禁拒掉，
                # 弱模型反复撞 "tool_arguments must be a JSON object"。
                # 规范化只做类型转换与 JSON 解码，不注入默认值、不改变语义；
                # 入 history 的 assistant_message 已在上面按原样记录，保持真实。
                self._normalize_tool_arguments(spec, response.tool_calls)

                # Heuristics explain suspected stalls, but never revoke tool access.
                # Authorization and argument validation remain tool-boundary checks.
                commitment_advisories = [
                    reason
                    for reason in execution_gate.rejection_reasons(
                        list(response.tool_calls),
                        spec.verification_queue,
                    )
                    if reason
                ]
                commitment_advisories.extend(
                    execution_gate.advisory_reasons(
                        list(response.tool_calls),
                        spec.verification_queue,
                    )
                )
                strategy_advisory = strategy_gate.reject_reason(list(response.tool_calls))
                if strategy_advisory:
                    commitment_advisories.append(strategy_advisory)
                commitment_rejections = [None] * len(response.tool_calls)
                deferred_final_streak = 0
                results, new_events, fatal_error = await self._execute_tools(
                    spec,
                    response.tool_calls,
                    external_lookup_counts,
                    dispatch,
                )
                tool_events.extend(new_events)
                context.tool_results = list(results)
                context.tool_events = list(new_events)
                # 信任等级随工具身份一起进 envelope：谁在说，和说了什么同等重要。
                get_tool = getattr(spec.tools, "get", None)
                envelopes = [
                    observation_envelope(
                        result,
                        transport_status=str(event.get("status") or ""),
                        content_only=event.get("result_kind") == "content",
                        source=observation_source(
                            get_tool(call.name) if callable(get_tool) else None,
                            call.name,
                        ),
                    )
                    for call, result, event in zip(response.tool_calls, results, new_events)
                ]
                outcomes = [
                    normalize_action_outcome(call.name, result, event)
                    for call, result, event in zip(response.tool_calls, results, new_events)
                ]
                # 信任边界必须落在 outcome 本身，而不是每个消费方各判一次：
                # outcome 会流向 hook、working memory、奖励与终局判定等多条链路，
                # 任何一条漏判，exec 里打印一段协议 JSON 就能把 run 标成已验证完成。
                # 只压制**成功**终局；负面终局任何来源都可报。
                outcomes = [
                    self._without_untrusted_success(outcome, envelope, spec)
                    for outcome, envelope in zip(outcomes, envelopes)
                ]
                context.action_outcomes = list(outcomes)
                execution_gate.record_recovery_actions(
                    list(response.tool_calls),
                    commitment_rejections,
                    spec.verification_queue,
                )
                execution_gate.observe_process_results(
                    list(response.tool_calls),
                    list(results),
                )
                for envelope in envelopes:
                    if spec.completion_contract is not None:
                        # Use the immutable trace step, not the segment-local
                        # iteration, so resumed turns cannot reuse step:N.
                        # 因此合成的 step: 引用能被 verify_step_references 回查。
                        spec.completion_contract.observe(
                            envelope,
                            step=trace_step,
                        )
                    if spec.verification_queue is not None:
                        spec.verification_queue.observe(envelope)
                if (
                    spec.completion_contract is not None
                    and spec.objective_update_callback is not None
                ):
                    try:
                        spec.objective_update_callback(spec.completion_contract)
                    except Exception:
                        logger.exception("同步结构化目标状态失败")
                commitment_recovery_messages: list[str] = []
                if spec.verification_queue is not None:
                    for tool_call, result, envelope, outcome in zip(
                        response.tool_calls,
                        results,
                        envelopes,
                        outcomes,
                    ):
                        matched_candidate = spec.verification_queue.record_execution(
                            tool_call.name,
                            tool_call.arguments if isinstance(tool_call.arguments, dict) else {},
                            envelope,
                            step_ref=(f"step:{trace_step}"),
                            failed=outcome.failed,
                            failure_summary=outcome.summary,
                            raw_result=result,
                        )
                        execution_gate.record_commitment_result(
                            matched=matched_candidate is not None,
                            failed=outcome.failed,
                        )
                        if matched_candidate is not None and outcome.failed:
                            commitment_recovery_messages.append(
                                "[Execution recovery]\n"
                                f"Bound candidate {matched_candidate.candidate_id} was "
                                f"automatically rejected after its action failed at "
                                f"{matched_candidate.last_execution_ref}. Do not resolve or "
                                "repeat the stale binding. A bounded recovery window is open: "
                                "inspect the current state, correct the action, then register "
                                "a new candidate if the commitment gate is still armed."
                            )
                if strict_execution and spec.verification_queue is not None:
                    execution_gate.observe(envelopes)
                for outcome in outcomes:
                    if outcome.terminal_outcome is not None:
                        last_terminal_outcome = outcome.terminal_outcome
                progress_signal = _safe_monitor_observe(
                    "progress",
                    progress_monitor.observe,
                    list(response.tool_calls),
                    list(results),
                    list(new_events),
                    outcomes,
                )
                strategy_gate.resolve(progressed=progress_monitor.last_progressed)
                kernel.transition(KernelPhase.REDUCE_EVENTS, iteration)
                kernel.emit(
                    "actions_reduced",
                    {
                        "events": new_events,
                        "result_count": len(results),
                        "fatal": fatal_error is not None,
                        "outcomes": [item.to_event_payload() for item in outcomes],
                        "stagnation_count": progress_monitor.stagnation_count,
                    },
                    step=trace_step,
                )
                completed_tool_results: list[dict[str, Any]] = []
                for tool_call, result in zip(response.tool_calls, results):
                    raw_recorder = getattr(spec.context_engine, "record_raw_tool_result", None)
                    if callable(raw_recorder):
                        try:
                            raw_recorder(
                                tool_call.id,
                                result,
                                tool_name=tool_call.name,
                            )
                        except Exception:
                            logger.exception("Raw tool payload recording failed; continuing")
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "content": _label_tool_result_step(
                            self._normalize_tool_result(
                                spec,
                                tool_call.id,
                                tool_call.name,
                                result,
                            ),
                            trace_step,
                        ),
                    }
                    messages.append(tool_message)
                    completed_tool_results.append(tool_message)
                if commitment_recovery_messages:
                    self._queue_runtime_notice(
                        pending_runtime_notices,
                        "\n\n".join(commitment_recovery_messages),
                        kind="execution_recovery",
                    )
                if fatal_error is not None:
                    error = f"Error: {type(fatal_error).__name__}: {fatal_error}"
                    final_content = error
                    stop_reason = "tool_error"
                    self._append_final_message(messages, final_content)
                    context.final_content = final_content
                    context.error = error
                    context.stop_reason = stop_reason
                    await hook.after_iteration(context)
                    should_continue, injection_cycles = await self._try_drain_injections(
                        spec,
                        messages,
                        None,
                        injection_cycles,
                        phase="after tool error",
                    )
                    if should_continue:
                        had_injections = True
                        continue
                    break
                await self._emit_checkpoint(
                    spec,
                    {
                        "phase": "tools_completed",
                        "iteration": iteration,
                        "model": spec.model,
                        "assistant_message": assistant_message,
                        "completed_tool_results": completed_tool_results,
                        "pending_tool_calls": [],
                    },
                )
                if spec.action_handoff is not None:
                    handoff = spec.action_handoff(context)
                    if handoff is not None:
                        stop_reason, final_content = handoff
                        context.stop_reason, context.final_content = handoff
                        await hook.after_iteration(context)
                        break
                if spec.evaluation_completion_probe is not None:
                    completion = spec.evaluation_completion_probe()
                    if completion:
                        final_content = completion
                        stop_reason = "objective_completed"
                        self._append_final_message(messages, final_content)
                        context.final_content = final_content
                        context.stop_reason = stop_reason
                        logger.info(
                            "Evaluation objective completed deterministically on turn {} for {}",
                            iteration,
                            spec.session_key or "default",
                        )
                        await hook.after_iteration(context)
                        break
                if spec.verification_queue is not None:
                    verification_guidance = spec.verification_queue.guidance_message()
                    if verification_guidance:
                        self._queue_runtime_notice(
                            pending_runtime_notices,
                            verification_guidance,
                            kind="verification_guidance",
                        )
                empty_content_retries = 0
                length_recovery_count = 0
                previous_length_output = ""
                length_partial_messages.clear()
                if output_regenerations and any(outcome.status == "success" for outcome in outcomes):
                    output_regenerations = 0
                    previously_recovered = True
                all_failed = all_tool_events_failed(new_events)
                semantic_failure = any(
                    outcome.failed and outcome.failure_kind not in {"tool_error", "nonzero_exit"}
                    for outcome in outcomes
                )
                # All heuristic signals share one user-facing advisory cadence.
                # Keep observations for telemetry, never turn them into permission gates.
                advice_cooldown = iteration - last_heuristic_notice < 6
                semantic_recovery_injected = advice_cooldown
                if (
                    progress_signal is not None
                    and progress_signal.escalation >= 2
                    and progress_signal.repeated_outcome
                ):
                    strategy_gate.arm(progress_signal.action_families)
                if (
                    progress_signal is not None
                    and (not all_failed or semantic_failure)
                    and not semantic_recovery_injected
                ):
                    # Goal already reviews the trajectory. Keep heuristic evidence
                    # in telemetry without a second planner demanding a full recap
                    # or directing Action to switch subgoals independently.
                    goal_managed = spec.action_handoff is not None
                    if not goal_managed:
                        self._queue_runtime_notice(
                            pending_runtime_notices,
                            build_exploration_recovery_message(progress_signal),
                        )
                    tool_events.append(
                        {
                            "name": "progress_monitor",
                            "status": "observation" if goal_managed else "recovery",
                            "detail": (
                                f"semantic stagnation={progress_signal.stagnation_count}; "
                                f"missing={','.join(progress_signal.missing_gains) or 'none'}; "
                                f"families={','.join(progress_signal.action_families)}"
                            )[:120],
                        }
                    )
                    semantic_recovery_injected = True
                    logger.info(
                        "Recorded semantic stagnation {} for {}",
                        progress_signal.stagnation_count,
                        spec.session_key or "default",
                    )
                # 里程碑级全局熔断：动作在变但客观里程碑长期不涨（逐步监测抓不到）。
                # 同一 iteration 最多注入一条恢复消息，语义停滞优先。
                milestone_signal = _safe_monitor_observe(
                    "milestone",
                    milestone_monitor.observe,
                    list(results),
                    list(response.tool_calls),
                )
                if milestone_signal is not None and not semantic_recovery_injected:
                    # Remember the plateau for the next advisory; tools remain available.
                    strategy_gate.arm(action_families(list(response.tool_calls)))
                    self._queue_runtime_notice(
                        pending_runtime_notices,
                        build_milestone_stagnation_message(milestone_signal),
                    )
                    tool_events.append(
                        {
                            "name": "progress_monitor",
                            "status": "recovery",
                            "detail": (
                                f"milestone stagnation={milestone_signal.steps_since_gain} "
                                f"iters; best={milestone_signal.best_value:.0f}"
                            )[:120],
                        }
                    )
                    semantic_recovery_injected = True
                    logger.info(
                        "Injected milestone-stagnation checkpoint after {} flat iterations for {}",
                        milestone_signal.steps_since_gain,
                        spec.session_key or "default",
                    )
                # 计划占比过高（planning theater）：改计划不是产出，提示转执行。
                # 同为行为侧提示，不 arm 策略门。
                # 同 domain：压制时不 observe，避免白耗 _fires 永久额度（审查修复）
                churn_signal = (
                    _safe_monitor_observe(
                        "plan_churn",
                        plan_churn_monitor.observe,
                        list(response.tool_calls),
                    )
                    if not semantic_recovery_injected
                    else None
                )
                if churn_signal is not None:
                    self._queue_runtime_notice(
                        pending_runtime_notices,
                        build_plan_churn_message(churn_signal),
                    )
                    tool_events.append(
                        {
                            "name": "progress_monitor",
                            "status": "recovery",
                            "detail": (
                                f"plan churn {churn_signal.ratio:.0%}/{churn_signal.window}"
                            )[:120],
                        }
                    )
                    semantic_recovery_injected = True
                    logger.info(
                        "Injected plan-churn checkpoint ({:.0%}) for {}",
                        churn_signal.ratio,
                        spec.session_key or "default",
                    )
                # Generic commitment advice is the lowest-priority recovery.
                # Previously it was injected before the richer progress
                # signal, consuming the shared cooldown at exactly the same
                # thresholds and permanently suppressing the diagnostic that
                # said *why* the run was stalled.
                if commitment_advisories and not semantic_recovery_injected:
                    advisory = commitment_advisories[0]
                    self._queue_runtime_notice(
                        pending_runtime_notices,
                        (
                            "[Execution advisory] Recent actions may not be producing new evidence. "
                            "Use the latest concrete observation to choose one executable next step. "
                            "This is a suggestion, not a restriction: legitimate retries and polling "
                            "remain available."
                        ),
                        kind="execution_advisory",
                    )
                    tool_events.append(
                        {
                            "name": "execution_commitment_gate",
                            "status": "advisory",
                            "detail": advisory[:120],
                        }
                    )
                    semantic_recovery_injected = True
                    last_heuristic_notice = iteration
                # Stuck detection: when several iterations in a row produce only
                # tool failures, inject one reflection nudge to break the loop of
                # repeating a failing approach (OpenHands/Codex-style recovery).
                if all_failed:
                    consecutive_failed_iters += 1
                else:
                    consecutive_failed_iters = 0
                    reflection_injected_this_streak = False
                if (
                    consecutive_failed_iters >= _STUCK_ERROR_THRESHOLD
                    and not reflection_injected_this_streak
                    and not semantic_recovery_injected
                ):
                    self._queue_runtime_notice(
                        pending_runtime_notices,
                        build_stuck_reflection_message(),
                    )
                    tool_events.append(
                        {
                            "name": "progress_monitor",
                            "status": "recovery",
                            "detail": f"runtime error streak={consecutive_failed_iters}",
                        }
                    )
                    reflection_injected_this_streak = True
                    semantic_recovery_injected = True
                    logger.info(
                        "Injected stuck-reflection nudge after {} consecutive failed "
                        "iterations for {}",
                        consecutive_failed_iters,
                        spec.session_key or "default",
                    )
                # 预算检查点（通用确定性兜底）：用掉设定比例的迭代预算仍未完成 →
                # 强制复盘、换策略或收尾。纯按迭代计数触发、对任务无感知，覆盖模式类
                # 停滞检测（可能被“动作多样但无进展”的长程 thrash 绕过）的盲区。
                if not semantic_recovery_injected:
                    fraction = await dispatch.budget_checkpoint()
                    if fraction is not None:
                        assert spec.max_iterations is not None
                        self._queue_runtime_notice(
                            pending_runtime_notices,
                            build_budget_reassessment_message(
                                iteration + 1,
                                spec.max_iterations,
                            ),
                        )
                        tool_events.append(
                            {
                                "name": "progress_monitor",
                                "status": "recovery",
                                "detail": (
                                    f"budget checkpoint {int(fraction * 100)}% "
                                    f"({iteration + 1}/{spec.max_iterations})"
                                ),
                            }
                        )
                        semantic_recovery_injected = True
                        logger.info(
                            "Injected budget-reassessment checkpoint at {}/{} for {}",
                            iteration + 1,
                            spec.max_iterations,
                            spec.session_key or "default",
                        )
                if semantic_recovery_injected and not advice_cooldown:
                    last_heuristic_notice = iteration
                # Checkpoint 1: drain injections after tools, before next LLM call
                _drained, injection_cycles = await self._try_drain_injections(
                    spec,
                    messages,
                    None,
                    injection_cycles,
                    phase="after tool execution",
                )
                if _drained:
                    had_injections = True
                await hook.after_iteration(context)
                if context.terminal_outcome is not None:
                    last_terminal_outcome = context.terminal_outcome
                if handoff := await self._action_boundary_handoff(
                    spec, context, messages, hook, iteration_recorded=True,
                ):
                    stop_reason, final_content = handoff
                    break
                continue

            kernel.transition(KernelPhase.CHECK_TERMINATION, iteration)
            # A truncated decision may contain a memory update. Do not apply it
            # before we know whether this generation is usable.
            clean = (response.content if response.finish_reason == "length" else
                     hook.finalize_content(context, response.content))
            if response.finish_reason not in {"error", "length"} and is_blank_text(clean):
                empty_content_retries += 1
                if empty_content_retries < _MAX_EMPTY_RETRIES:
                    logger.warning(
                        "Empty response on turn {} for {} ({}/{}); retrying",
                        iteration,
                        spec.session_key or "default",
                        empty_content_retries,
                        _MAX_EMPTY_RETRIES,
                    )
                    if hook.wants_streaming():
                        await hook.on_stream_end(context, resuming=False)
                    await hook.after_iteration(context)
                    continue
                logger.warning(
                    "Empty response on turn {} for {} after {} retries; attempting finalization",
                    iteration,
                    spec.session_key or "default",
                    empty_content_retries,
                )
                if hook.wants_streaming():
                    await hook.on_stream_end(context, resuming=False)
                response = await self._request_finalization_retry(spec, messages_for_model)
                retry_usage = self._usage_dict(response.usage)
                self._accumulate_usage(usage, retry_usage)
                raw_usage = self._merge_usage(raw_usage, retry_usage)
                context.response = response
                context.usage = dict(raw_usage)
                context.tool_calls = list(response.tool_calls)
                clean = (response.content if response.finish_reason == "length" else
                         hook.finalize_content(context, response.content))

            if response.finish_reason == "length":
                length_recovery_count += 1
                tail = output_tail(clean or response.reasoning_content)
                repeated = repeats_truncated_output(tail, previous_length_output)
                if repeated or length_recovery_count > _MAX_LENGTH_RECOVERIES:
                    # Remove only this unfinished answer chain. Keep real tool
                    # receipts and any user steering received during recovery.
                    partial_ids = {id(message) for message in length_partial_messages}
                    messages[:] = [message for message in messages if id(message) not in partial_ids]
                    length_partial_messages.clear()
                    pending_runtime_notices.pop("length_recovery", None)
                    if not repeated:
                        recovery_status = "length_exhausted"
                    elif output_regenerations:
                        recovery_status = "consecutive_failure"
                    else:
                        recovery_status = "relapse" if previously_recovered else "first_incident"
                    retry_generation = repeated and output_regenerations < _MAX_OUTPUT_REGENERATIONS
                    if retry_generation:
                        output_regenerations += 1
                    await self._emit_checkpoint(spec, {
                        "phase": "output_recovery_retry" if retry_generation else "output_recovery_failed",
                        "iteration": iteration, "model": spec.model,
                        "finish_reason": response.finish_reason,
                        "failure_kind": "repeated_output" if repeated else "length_exhausted",
                        "recovery_status": recovery_status,
                        "regenerations_used": output_regenerations,
                        "regeneration_limit": _MAX_OUTPUT_REGENERATIONS,
                        "assistant_message": build_assistant_message(
                            clean or "", reasoning_content=response.reasoning_content,
                            thinking_blocks=response.thinking_blocks,
                            provider_state=response.provider_state,
                        ),
                        "completed_tool_results": [], "pending_tool_calls": [],
                    })
                    if retry_generation:
                        regeneration_temperature = max(
                            _REGENERATION_TEMPERATURE, spec.temperature or 0.0,
                        )
                        regeneration_max_tokens = _REGENERATION_MAX_TOKENS
                        length_recovery_count = 0
                        previous_length_output = ""
                        self._queue_runtime_notice(
                            pending_runtime_notices,
                            "[Output regeneration] 上一次生成在推理中陷入循环被截断，异常输出已丢弃。"
                            "这次不要再比较方案、反复权衡或复述已有结论：推理控制在几句话内，"
                            "直接选定一个具体、尚未执行的动作并立即调用对应工具；不要续写或重建被丢弃的文字。"
                            "已有操作不会回滚，不要重做已确认完成的动作；缺少关键事实时选择必要的工具核实。"
                            "这是文本生成故障，不表示环境操作失败或用户目标无法完成。",
                            kind="output_regeneration",
                        )
                        if hook.wants_streaming():
                            await hook.on_stream_end(context, resuming=True)
                        await hook.after_iteration(context)
                        continue
                    stop_reason = "output_recovery_failed"
                    if repeated:
                        error = (
                            f"模型输出连续失败，本次故障的 {output_regenerations} 次重新生成额度"
                            "已用尽，输出仍出现重复截断。"
                        )
                    else:
                        error = "模型输出恢复失败：续写次数已耗尽，输出仍被长度上限截断。"
                    final_content = error + " 已有工具结果保留，任务尚未完成判定；异常输出未作为最终答案。"
                    if hook.wants_streaming():
                        await hook.on_stream_end(context, resuming=False)
                    self._append_final_message(messages, final_content)
                    context.error = error
                    context.final_content = final_content
                    context.stop_reason = stop_reason
                    await hook.after_iteration(context)
                    break
                previous_length_output = tail
                if length_recovery_count <= _MAX_LENGTH_RECOVERIES:
                    logger.info(
                        "Output truncated on turn {} for {} ({}/{}); continuing",
                        iteration,
                        spec.session_key or "default",
                        length_recovery_count,
                        _MAX_LENGTH_RECOVERIES,
                    )
                    if hook.wants_streaming():
                        await hook.on_stream_end(context, resuming=True)
                    partial = build_assistant_message(
                        clean or "(输出被截断，尚无正文。)",
                        reasoning_content=response.reasoning_content,
                        thinking_blocks=response.thinking_blocks,
                        provider_state=response.provider_state,
                    )
                    messages.append(partial)
                    length_partial_messages.append(partial)
                    self._queue_runtime_notice(
                        pending_runtime_notices,
                        build_length_recovery_message(),
                    )
                    await hook.after_iteration(context)
                    continue

            assistant_message: dict[str, Any] | None = None
            if response.finish_reason != "error" and not is_blank_text(clean):
                assistant_message = build_assistant_message(
                    clean,
                    reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                    provider_state=response.provider_state,
                )

            # Check for mid-turn injections BEFORE signaling stream end.
            # If injections are found we keep the stream alive (resuming=True)
            # so streaming channels don't prematurely finalize the card.
            should_continue, injection_cycles = await self._try_drain_injections(
                spec,
                messages,
                assistant_message,
                injection_cycles,
                phase="after final response",
                iteration=iteration,
            )
            if should_continue:
                had_injections = True

            if hook.wants_streaming():
                await hook.on_stream_end(context, resuming=should_continue)

            if should_continue:
                await hook.after_iteration(context)
                continue

            if response.finish_reason == "error":
                if LLMProvider.is_quota_exhausted(response):
                    stop_reason = "provider_quota_exhausted"
                    error = clean or "Provider quota exhausted."
                    final_content = self._budget_handoff(
                        spec,
                        "Execution paused because the model provider's quota or balance "
                        "is exhausted. Task completion is not verified. The conversation "
                        "and recorded tool results are preserved; resume after provider "
                        f"access is restored. Provider error: {error[:200]}",
                    )
                    self._append_final_message(messages, final_content)
                    context.error = error
                    context.final_content = final_content
                    context.stop_reason = stop_reason
                    await hook.after_iteration(context)
                    break
                if context_recovery_exhausted:
                    error_text = (
                        clean or "Model context remained too long after one bounded recovery."
                    )
                    error = error_text
                    final_content = error_text
                    stop_reason = "context_build_blocked"
                    self._append_model_error_placeholder(messages)
                    context.error = error
                    context.final_content = final_content
                    context.stop_reason = stop_reason
                    await hook.after_iteration(context)
                    break
                llm_error_retries += 1
                error_text = clean or spec.error_message or _DEFAULT_ERROR_MESSAGE
                # 确定性错误（4xx，429/408/409 除外）原样重发必然同样失败：
                # 上游对这份 payload 的判断不会因为等 2 秒就改变。实证：一次
                # DataInspectionFailed 让每轮白等 12 秒，直到耗尽预算。
                deterministic = self._is_deterministic_llm_error(response)
                reasoning_replay_error = self._is_reasoning_replay_error(response)
                provider_retry_exhausted = bool(getattr(response, "retry_exhausted", False))
                if (
                    not deterministic
                    and not provider_retry_exhausted
                    and llm_error_retries <= _MAX_LLM_ERROR_RETRIES
                ):
                    # 先原样快速重试，兜住被 provider 漏判的瞬时故障。
                    delay = min(
                        _LLM_ERROR_RETRY_BASE_DELAY * llm_error_retries,
                        _LLM_ERROR_RETRY_MAX_DELAY,
                    )
                    logger.warning(
                        "LLM error on turn {} for {} ({}/{}); retrying in {}s: {}",
                        iteration,
                        spec.session_key or "default",
                        llm_error_retries,
                        _MAX_LLM_ERROR_RETRIES,
                        int(delay),
                        (error_text or "")[:120],
                    )
                    await asyncio.sleep(delay)
                    await hook.after_iteration(context)
                    continue
                # 降级。此前"降级"只是**追加**一条恢复提示，而触发拒绝的内容
                # 仍留在历史里、历史又只增不减 ⇒ 下一轮必然重蹈，循环到预算耗尽。
                # 真正的降级必须**移除**可疑内容，并且在连续降级若干次后收手。
                llm_error_retries = 0
                llm_error_degrades += 1
                if reasoning_replay_error:
                    dropped = self._drop_unreplayable_tool_exchanges(messages)
                else:
                    dropped = self._drop_last_exchange(messages) if deterministic else 0
                if provider_retry_exhausted and dropped == 0:
                    # The provider already retried the identical request to its
                    # configured limit.  With no request-envelope repair to
                    # apply, another runner-level loop only multiplies calls and
                    # warning lines.  Preserve the conversation and stop with a
                    # resumable error instead of replaying the same payload.
                    stop_reason = "llm_error"
                    error = error_text
                    final_content = self._budget_handoff(
                        spec,
                        "I stopped because the model provider exhausted its retry "
                        f"budget: {error_text[:200]}",
                    )
                    # 停止说明只给用户，历史里写中性占位：说明原文留在对话里时，续跑后
                    # 模型会照抄整段报错（连请求 ID 都编造）并直接结束回合（run
                    # 20261014-162631-03ef12 续跑三次均如此，网关其实未报错）。
                    self._append_model_error_placeholder(messages)
                    context.error = error
                    context.final_content = final_content
                    context.stop_reason = stop_reason
                    logger.warning(
                        "Provider retry budget exhausted on turn {} for {}; "
                        "no request repair was available",
                        iteration,
                        spec.session_key or "default",
                    )
                    await hook.after_iteration(context)
                    break
                logger.warning(
                    "LLM error persists on turn {} for {} (degrade {}/{}, "
                    "deterministic={}, replay_repair={}, dropped {} message(s))",
                    iteration,
                    spec.session_key or "default",
                    llm_error_degrades,
                    _MAX_LLM_ERROR_DEGRADES,
                    deterministic,
                    reasoning_replay_error,
                    dropped,
                )
                if llm_error_degrades >= _MAX_LLM_ERROR_DEGRADES:
                    # 连续降级仍不恢复：上下文层面已无能为力，据实收尾并交接，
                    # 而不是把剩余预算全部烧在同一个上游错误上。
                    stop_reason = "llm_error"
                    error = error_text
                    final_content = self._budget_handoff(
                        spec,
                        "I stopped because the model provider kept rejecting the request "
                        f"after {llm_error_degrades} recovery attempts: {error_text[:200]}",
                    )
                    # 同上：停止说明不进入模型可见历史，避免续跑后被照抄。
                    self._append_model_error_placeholder(messages)
                    context.error = error
                    context.final_content = final_content
                    context.stop_reason = stop_reason
                    await hook.after_iteration(context)
                    break
                if reasoning_replay_error:
                    # This is a request-envelope defect, not task guidance the
                    # model can act on. Retry the repaired history directly;
                    # injecting "simplify the task" only pollutes the contract.
                    context.error = error_text
                    await hook.after_iteration(context)
                    continue
                recovery = build_llm_error_recovery_message(error_text)
                if not (dropped and messages and messages[-1].get("role") == "user"):
                    self._append_model_error_placeholder(messages)
                self._queue_runtime_notice(
                    pending_runtime_notices,
                    recovery,
                )
                context.error = error_text
                await hook.after_iteration(context)
                should_continue, injection_cycles = await self._try_drain_injections(
                    spec,
                    messages,
                    None,
                    injection_cycles,
                    phase="after LLM error",
                )
                if should_continue:
                    had_injections = True
                continue
            if is_blank_text(clean):
                final_content = EMPTY_FINAL_RESPONSE_MESSAGE
                stop_reason = "empty_final_response"
                error = final_content
                self._append_final_message(messages, final_content)
                context.final_content = final_content
                context.error = error
                context.stop_reason = stop_reason
                await hook.after_iteration(context)
                should_continue, injection_cycles = await self._try_drain_injections(
                    spec,
                    messages,
                    None,
                    injection_cycles,
                    phase="after empty response",
                )
                if should_continue:
                    had_injections = True
                    continue
                break

            # Some model/provider combinations leak attempted function calls as raw XML-like
            # text.  Treating that nonblank payload as a final answer silently drops the
            # intended action (the failure mode observed in run 20260818-113128-bb155d).
            if _looks_like_unparsed_tool_call(clean):
                logger.warning(
                    "Rejected unparsed tool-call markup on turn {} for {}",
                    iteration,
                    spec.session_key or "default",
                )
                messages.append(
                    assistant_message
                    or build_assistant_message(
                        clean,
                        reasoning_content=response.reasoning_content,
                        thinking_blocks=response.thinking_blocks,
                        provider_state=response.provider_state,
                    )
                )
                self._queue_runtime_notice(
                    pending_runtime_notices,
                    _TOOL_CALL_REPAIR_PROMPT,
                    kind="tool_call_repair",
                )
                await hook.after_iteration(context)
                continue

            if spec.action_review_guard is not None:
                review_notice = spec.action_review_guard(clean)
                if review_notice:
                    deferred_final_streak += 1
                    messages.append(assistant_message or build_assistant_message(clean))
                    self._queue_runtime_notice(
                        pending_runtime_notices,
                        _escalate_deferred_final(review_notice, deferred_final_streak),
                        kind="action_review",
                    )
                    await hook.after_iteration(context)
                    continue

            # Action final text reports to Goal; root acceptance guards run in GoalAgent.
            # 外部长期任务硬闸：工具显式报告 running 时，不允许模型以文字收尾。
            if spec.action_handoff is None and spec.completion_guard is not None:
                guard_text = spec.completion_guard()
                if guard_text:
                    deferred_final_streak += 1
                    logger.info(
                        "External completion guard deferred final answer on turn {} for {}",
                        iteration,
                        spec.session_key or "default",
                    )
                    messages.append(
                        assistant_message
                        or build_assistant_message(
                            clean,
                            reasoning_content=response.reasoning_content,
                            thinking_blocks=response.thinking_blocks,
                            provider_state=response.provider_state,
                        )
                    )
                    self._queue_runtime_notice(
                        pending_runtime_notices,
                        _escalate_deferred_final(guard_text, deferred_final_streak),
                        kind="external_completion_guard",
                    )
                    await hook.after_iteration(context)
                    continue

            if spec.action_handoff is None and spec.completion_contract is not None:
                contract_guard = spec.completion_contract.final_guard_message()
                if contract_guard:
                    deferred_final_streak += 1
                    logger.info(
                        "Completion contract deferred final answer on turn {} for {}",
                        iteration,
                        spec.session_key or "default",
                    )
                    messages.append(
                        assistant_message
                        or build_assistant_message(
                            clean,
                            reasoning_content=response.reasoning_content,
                            thinking_blocks=response.thinking_blocks,
                            provider_state=response.provider_state,
                        )
                    )
                    self._queue_runtime_notice(
                        pending_runtime_notices,
                        _escalate_deferred_final(contract_guard, deferred_final_streak),
                        kind="completion_contract_guard",
                    )
                    await hook.after_iteration(context)
                    continue

            if spec.action_handoff is None and spec.verification_queue is not None:
                verification_guard = spec.verification_queue.final_guard_message()
                if verification_guard:
                    deferred_final_streak += 1
                    logger.info(
                        "Pending verification deferred final answer on turn {} for {}",
                        iteration,
                        spec.session_key or "default",
                    )
                    messages.append(
                        assistant_message
                        or build_assistant_message(
                            clean,
                            reasoning_content=response.reasoning_content,
                            thinking_blocks=response.thinking_blocks,
                            provider_state=response.provider_state,
                        )
                    )
                    self._queue_runtime_notice(
                        pending_runtime_notices,
                        _escalate_deferred_final(verification_guard, deferred_final_streak),
                        kind="verification_guard",
                    )
                    await hook.after_iteration(context)
                    continue

            # 持续推进收尾闸：调用方（如有状态成长任务）可拦截过早 final，
            # 注入任务级自检提示后继续。防死锁：触发上限 + 闸后短窗内坚持收尾放行。
            if (
                spec.action_handoff is None
                and spec.continuation_gate is not None
                and continuation_gate_count < spec.max_continuation_gates
                and (
                    last_continuation_gate_iteration is None
                    or iteration - last_continuation_gate_iteration >= _CONTINUATION_GATE_MIN_GAP
                )
            ):
                gate_text = spec.continuation_gate(iteration + 1, spec.max_iterations)
                if gate_text:
                    continuation_gate_count += 1
                    last_continuation_gate_iteration = iteration
                    logger.info(
                        "Continuation gate fired on turn {} for {} ({}/{}): deferring final answer",
                        iteration,
                        spec.session_key or "default",
                        continuation_gate_count,
                        spec.max_continuation_gates,
                    )
                    messages.append(
                        assistant_message
                        or build_assistant_message(
                            clean,
                            reasoning_content=response.reasoning_content,
                            thinking_blocks=response.thinking_blocks,
                            provider_state=response.provider_state,
                        )
                    )
                    self._queue_runtime_notice(
                        pending_runtime_notices,
                        gate_text,
                        kind="continuation_gate",
                    )
                    await hook.after_iteration(context)
                    continue

            messages.append(
                assistant_message
                or build_assistant_message(
                    clean,
                    reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                    provider_state=response.provider_state,
                )
            )
            await self._emit_checkpoint(
                spec,
                {
                    "phase": "final_response",
                    "iteration": iteration,
                    "model": spec.model,
                    "assistant_message": messages[-1],
                    "completed_tool_results": [],
                    "pending_tool_calls": [],
                },
            )
            final_content = clean
            context.final_content = final_content
            context.stop_reason = stop_reason
            await hook.after_iteration(context)
            break
        else:
            stop_reason = "max_iterations"
            if spec.max_iterations_message:
                final_content = spec.max_iterations_message.format(
                    max_iterations=spec.max_iterations,
                )
            else:
                final_content = render_template(
                    "agent/max_iterations_message.md",
                    strip=True,
                    max_iterations=spec.max_iterations,
                )
            final_content = self._budget_handoff(spec, final_content)
            self._append_final_message(messages, final_content)
            # Drain any remaining injections so they are appended to the
            # conversation history instead of being re-published as
            # independent inbound messages by _dispatch's finally block.
            # Scheduling already exhausted all iterations.
            drained_after_max_iterations, injection_cycles = await self._try_drain_injections(
                spec,
                messages,
                None,
                injection_cycles,
                phase="after max_iterations",
            )
            if drained_after_max_iterations:
                had_injections = True

        # Terminal/tool-error paths also leave a safe boundary. Their hooks have
        # already recorded the receipts; retain any ready formal review request.
        if spec.action_boundary_handoff is not None:
            handoff = spec.action_boundary_handoff()
            if handoff is not None:
                stop_reason, final_content = handoff
                self._append_final_message(messages, final_content)

        terminal_for_outcome = last_terminal_outcome
        if (
            spec.completion_contract is not None
            and spec.completion_contract.requires_terminal_evidence
        ):
            terminal_for_outcome = (
                "success"
                if spec.completion_contract.succeeded
                else "failure"
                if spec.completion_contract.terminal_failure
                else None
            )
        task_outcome = task_outcome_from_terminal(
            terminal_for_outcome,
            stop_reason=stop_reason,
            error=error,
        )
        kernel.complete(
            final_content=final_content,
            stop_reason=stop_reason,
            error=error,
            usage=usage,
            task_outcome=task_outcome,
        )
        return AgentRunResult(
            final_content=final_content,
            messages=messages,
            tools_used=tools_used,
            usage=usage,
            stop_reason=stop_reason,
            task_outcome=task_outcome,
            error=error,
            tool_events=tool_events,
            had_injections=had_injections,
            run_state=kernel.state,
        )

    async def _action_boundary_handoff(
        self, spec: AgentRunSpec, context: AgentHookContext,
        messages: list[dict[str, Any]], hook: AgentHook, *, iteration_recorded: bool = False,
    ) -> tuple[str, str] | None:
        if spec.action_boundary_handoff is None:
            return None
        handoff = spec.action_boundary_handoff()
        if handoff is None:
            return None
        context.stop_reason, context.final_content = handoff
        if not context.tool_results:
            # Generated calls without receipts were never dispatched.
            context.tool_calls = []
        self._append_final_message(messages, context.final_content)
        if not iteration_recorded and hook.wants_streaming() and context.response is not None:
            await hook.on_stream_end(context, resuming=False)
        if not iteration_recorded:
            await hook.after_iteration(context)
        return handoff

    def _build_request_kwargs(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        temperature: float | None = None,
        max_tokens_cap: int | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "messages": [strip_message_origin(message) for message in messages],
            "tools": tools,
            "model": spec.model,
            "retry_mode": spec.provider_retry_mode,
            "on_retry_wait": spec.progress_callback,
            "caller": "main",
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        elif spec.temperature is not None:
            kwargs["temperature"] = spec.temperature
        if (spec.context_window_tokens and
                getattr(getattr(spec.context_engine, "settings", None), "budget_mode", "fixed") == "window"):
            from sn_agent.runtime.context_budget import estimate_context_tokens
            prompt_tokens, _ = estimate_context_tokens(self.provider, spec.model, messages, tools)
            if prompt_tokens > self._context_input_budget(spec):
                raise ValueError("Window governance left an oversized model input")
            # Governance and the actual request reserve exactly the same output.
            # Never mask an input overflow by reducing the generation allowance.
            kwargs["max_tokens"] = self._context_output_reserve(spec)
        elif spec.max_tokens is not None:
            max_tokens = spec.max_tokens
            if spec.context_window_tokens:
                # Match history governance: count the serialized provider view,
                # not persisted fields that the provider will discard.
                from sn_agent.runtime.context_budget import estimate_context_tokens

                prompt_tokens, _ = estimate_context_tokens(
                    self.provider,
                    spec.model,
                    messages,
                    tools,
                )
                available = spec.context_window_tokens - prompt_tokens - _SNIP_SAFETY_BUFFER
                if available <= 0:
                    raise ValueError(
                        "Context governance could not fit the model input inside "
                        f"the {spec.context_window_tokens}-token context window."
                    )
                output_cap = max(
                    256,
                    int(spec.context_window_tokens * _MAX_OUTPUT_WINDOW_FRACTION),
                )
                max_tokens = min(max_tokens, available, output_cap)
            kwargs["max_tokens"] = max(1, max_tokens)
        if max_tokens_cap is not None:  # one-shot cap, never raises the configured allowance
            kwargs["max_tokens"] = min(kwargs.get("max_tokens") or max_tokens_cap, max_tokens_cap)
        if spec.reasoning_effort is not None:
            kwargs["reasoning_effort"] = spec.reasoning_effort
        if spec.tool_choice is not None:
            kwargs["tool_choice"] = spec.tool_choice
        return kwargs

    @staticmethod
    def _is_context_too_long(response: Any) -> bool:
        if getattr(response, "finish_reason", None) != "error":
            return False
        fields = " ".join(
            str(value or "")
            for value in (
                getattr(response, "error_kind", None),
                getattr(response, "error_type", None),
                getattr(response, "error_code", None),
                getattr(response, "content", None),
            )
        ).lower()
        markers = (
            "context_too_long",
            "context length",
            "context window",
            "maximum context",
            "too many tokens",
            "prompt is too long",
            "input is too long",
        )
        return any(marker in fields for marker in markers)

    async def _request_model(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        hook: AgentHook,
        context: AgentHookContext,
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens_cap: int | None = None,
    ):
        kwargs = self._build_request_kwargs(
            spec,
            messages,
            tools=spec.tools.get_definitions() if tools is None else tools,
            temperature=temperature,
            max_tokens_cap=max_tokens_cap,
        )
        from copy import deepcopy

        context.decision_context = deepcopy(kwargs["messages"])
        context.task_epoch = spec.task_epoch_fn() if spec.task_epoch_fn else 1
        streaming = hook.wants_streaming()
        if spec.model_input_callback is not None:
            try:
                spec.model_input_callback(
                    kwargs["messages"], spec.trace_step_offset + context.iteration + 1
                )
            except Exception:
                logger.exception("Model input notification failed; continuing the run")
        _t0 = time.monotonic()
        _ts_start = self._utc_iso()
        if streaming:

            async def _stream(delta: str) -> None:
                await hook.on_stream(context, delta)

            response = await self.provider.chat_stream_with_retry(
                **kwargs,
                on_content_delta=_stream,
            )
        else:
            response = await self.provider.chat_with_retry(**kwargs)
        self._record_llm_io(
            spec,
            kwargs,
            response,
            streaming,
            iteration=getattr(context, "iteration", None),
            label="turn",
            t0=_t0,
            ts_start=_ts_start,
        )
        return response

    async def _request_finalization_retry(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
    ):
        retry_messages = list(messages)
        retry_messages.append(build_finalization_retry_message())
        kwargs = self._build_request_kwargs(spec, retry_messages, tools=None)
        kwargs["caller"] = "finalization"
        _t0 = time.monotonic()
        _ts_start = self._utc_iso()
        response = await self.provider.chat_with_retry(**kwargs)
        self._record_llm_io(
            spec,
            kwargs,
            response,
            False,
            iteration=None,
            label="finalization",
            t0=_t0,
            ts_start=_ts_start,
        )
        return response

    @staticmethod
    def _utc_iso() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _record_llm_io(
        self,
        spec: AgentRunSpec,
        kwargs: dict[str, Any],
        response: Any,
        streaming: bool,
        *,
        iteration: int | None,
        label: str,
        t0: float,
        ts_start: str,
    ) -> None:
        """把一次 LLM 调用快照入队到 io_recorder。关闭时零开销；任何异常绝不外抛。"""
        rec = self.io_recorder
        if rec is None:
            return
        try:
            rec.submit(
                iteration=iteration,
                label=label,
                model=spec.model,
                streaming=streaming,
                endpoint=getattr(self.provider, "api_base", None),
                ts_start=ts_start,
                ts_end=self._utc_iso(),
                duration_ms=int((time.monotonic() - t0) * 1000),
                messages=kwargs.get("messages"),
                tools=kwargs.get("tools"),
                params={
                    "temperature": kwargs.get("temperature"),
                    "max_tokens": kwargs.get("max_tokens"),
                    "reasoning_effort": kwargs.get("reasoning_effort"),
                },
                response=response,
            )
        except Exception:  # noqa: BLE001 - 遥测旁路，绝不影响主链路
            logger.debug("llm_io submit 失败(忽略)")

    # 4xx 里仍值得原样重试的：限流与请求冲突，这些等一等真的会变。
    _RETRYABLE_CLIENT_STATUSES = frozenset({408, 409, 429})

    @classmethod
    def _is_deterministic_llm_error(cls, response: Any) -> bool:
        """上游对这份 payload 的判断是否不会随重试改变。

        4xx（限流/冲突除外）是对请求内容本身的拒绝：内容安全拦截、参数非法、
        上下文超长。重发一模一样的 payload 只是等价地再被拒一次。
        """
        status = getattr(response, "error_status_code", None)
        if status is None:
            return False
        try:
            status = int(status)
        except (TypeError, ValueError):
            return False
        return 400 <= status < 500 and status not in cls._RETRYABLE_CLIENT_STATUSES

    @staticmethod
    def _is_reasoning_replay_error(response: Any) -> bool:
        """Whether the provider rejected missing thinking replay state."""
        if str(getattr(response, "error_code", "") or "").lower() == ("missing_reasoning_content"):
            return True
        content = str(getattr(response, "content", "") or "").lower()
        return (
            "reasoning_content" in content
            and "thinking mode" in content
            and ("passed back" in content or "pass back" in content)
        )

    @staticmethod
    def _drop_unreplayable_tool_exchanges(messages: list[dict[str, Any]]) -> int:
        """Remove only tool transactions lacking required replay state.

        The provider has explicitly told us that this history is in thinking
        mode, so an assistant tool call without non-empty reasoning_content is
        unusable. Remove that assistant message and its adjacent/matching tool
        results while preserving later valid transactions. Durable event and
        history logs remain untouched by this request-projection repair.
        """
        bad_call_ids: set[str] = set()
        bad_assistant_indices: set[int] = set()
        for index, message in enumerate(messages):
            if message.get("role") != "assistant" or not message.get("tool_calls"):
                continue
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                continue
            bad_assistant_indices.add(index)
            for tool_call in message.get("tool_calls") or []:
                if isinstance(tool_call, dict) and tool_call.get("id"):
                    bad_call_ids.add(str(tool_call["id"]))

        if not bad_assistant_indices:
            return 0

        repaired: list[dict[str, Any]] = []
        removed = 0
        dropping_adjacent_tools = False
        for index, message in enumerate(messages):
            if index in bad_assistant_indices:
                removed += 1
                dropping_adjacent_tools = True
                continue
            if message.get("role") == "tool":
                tool_call_id = str(message.get("tool_call_id") or "")
                if dropping_adjacent_tools or tool_call_id in bad_call_ids:
                    removed += 1
                    continue
            else:
                dropping_adjacent_tools = False
            repaired.append(message)
        messages[:] = repaired
        return removed

    @staticmethod
    def _drop_last_exchange(messages: list[dict[str, Any]]) -> int:
        """移除最近一轮完整的工具事务，返回移除的消息条数。

        确定性拒绝几乎总是由最近进入上下文的内容触发（工具刚抓回来的正文）。
        只动发给模型的这份列表——events.jsonl 与 history.jsonl 仍是完整记录，
        所以这是"从对话里摘掉"，不是"丢失数据"。
        始终保留 system 与第一条 user 消息：删掉它们等于换了个任务。
        """
        floor = 0
        for index, message in enumerate(messages):
            if message.get("role") == "system":
                floor = index + 1
            elif message.get("role") == "user":
                floor = index + 1
                break
        cut = None
        for index in range(len(messages) - 1, floor - 1, -1):
            if messages[index].get("role") == "assistant":
                cut = index
                break
        if cut is None or cut < floor:
            return 0
        removed = len(messages) - cut
        del messages[cut:]
        return removed

    @staticmethod
    def _without_untrusted_success(
        outcome: Any,
        envelope: Any,
        spec: AgentRunSpec,
    ) -> Any:
        """压制非可信来源的**成功**终局，其余字段原样保留。

        与完成契约同一条信任边界，但落在 outcome 上——outcome 会流向 hook、
        working memory、奖励与终局判定等多条链路，逐个消费方各判一次必然漏。
        负面终局任何来源都可报，与 ``verification.report_terminal``
        「只有失败可由模型自报」同原则。
        """
        if outcome.terminal_outcome is None:
            return outcome
        if envelope.terminal_kind != "success" or envelope.trusted:
            return outcome
        logger.info(
            "Ignored untrusted success terminal from {} ({}) for {}",
            outcome.tool_name,
            envelope.source,
            spec.session_key or "default",
        )
        return dataclasses.replace(outcome, terminal_outcome=None)

    @staticmethod
    def _normalize_tool_arguments(
        spec: AgentRunSpec,
        tool_calls: list[ToolCallRequest],
    ) -> None:
        """就地把每个 tool call 的参数换成规范化后的版本。

        尽力而为：工具不存在、参数非法或规范化抛错时保留原参数，让 ``_run_tool``
        产出与此前完全一致的报错，本函数不改变任何错误语义。
        """
        normalize = getattr(spec.tools, "normalized_arguments", None)
        if not callable(normalize):
            return
        for tool_call in tool_calls:
            if not isinstance(tool_call.arguments, dict):
                continue
            try:
                normalized = normalize(tool_call.name, tool_call.arguments)
            except Exception:
                continue
            # 只接受 dict：spec.tools 可以是任意实现（测试替身、自定义注册表），
            # 拿回非 dict 时保留原参数，绝不把非法值塞进后续序列化路径。
            if isinstance(normalized, dict):
                tool_call.arguments = normalized

    @staticmethod
    def _budget_handoff(spec: AgentRunSpec, reason: str) -> str:
        """把默认的一句话终止说明换成结构化交接。

        交接是**非必要**的收尾增强：它失败绝不能让终局回答整个丢失，任何异常都
        降级回默认说明（与 _emit_checkpoint 同模式）。
        """
        if spec.handoff_callback is None:
            return reason
        try:
            enriched = spec.handoff_callback(reason)
        except Exception:
            logger.exception(
                "handoff_callback failed (non-fatal); falling back to the plain "
                "budget message for {}",
                spec.session_key or "default",
            )
            return reason
        return enriched.strip() if isinstance(enriched, str) and enriched.strip() else reason

    @staticmethod
    def _used_tokens(usage: dict[str, int]) -> int:
        """已消耗 token = prompt + completion。

        不直接对 usage 求和：provider 常额外回传 ``total_tokens`` 或缓存类计数，
        全量相加会重复计入。
        """
        return int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))

    @staticmethod
    def _usage_dict(usage: dict[str, Any] | None) -> dict[str, int]:
        if not usage:
            return {}
        result: dict[str, int] = {}
        for key, value in usage.items():
            try:
                result[key] = int(value or 0)
            except (TypeError, ValueError):
                continue
        return result

    @staticmethod
    def _accumulate_usage(target: dict[str, int], addition: dict[str, int]) -> None:
        for key, value in addition.items():
            target[key] = target.get(key, 0) + value

    @staticmethod
    def _merge_usage(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
        merged = dict(left)
        for key, value in right.items():
            merged[key] = merged.get(key, 0) + value
        return merged

    async def _execute_tools(
        self,
        spec: AgentRunSpec,
        tool_calls: list[ToolCallRequest],
        external_lookup_counts: dict[str, int],
        dispatch: RustDispatch | None = None,
    ) -> tuple[list[Any], list[dict[str, str]], BaseException | None]:
        batches = await self._partition_tool_batches(spec, tool_calls, dispatch)
        tool_results: list[tuple[Any, dict[str, str], BaseException | None]] = []
        for batch in batches:
            if len(batch) > 1:
                tool_results.extend(
                    await asyncio.gather(
                        *(
                            self._run_tool(spec, tool_call, external_lookup_counts)
                            for tool_call in batch
                        )
                    )
                )
            else:
                for tool_call in batch:
                    tool_results.append(
                        await self._run_tool(spec, tool_call, external_lookup_counts)
                    )

        results: list[Any] = []
        events: list[dict[str, str]] = []
        fatal_error: BaseException | None = None
        for result, event, error in tool_results:
            results.append(result)
            events.append(event)
            if error is not None and fatal_error is None:
                fatal_error = error
        return results, events, fatal_error

    async def _run_tool(
        self,
        spec: AgentRunSpec,
        tool_call: ToolCallRequest,
        external_lookup_counts: dict[str, int],
    ) -> tuple[Any, dict[str, str], BaseException | None]:
        if spec.action_dispatch_guard is not None:
            reason = spec.action_dispatch_guard(tool_call)
            if reason:
                result = f"Action rejected: {reason}"
                return result, {"name": tool_call.name, "status": "rejected", "detail": result[:120]}, None
        lookup_error = repeated_external_lookup_error(
            tool_call.name,
            tool_call.arguments,
            external_lookup_counts,
        )
        if lookup_error:
            event = {
                "name": tool_call.name,
                "status": "error",
                "detail": "repeated external lookup blocked",
            }
            if spec.fail_on_tool_error:
                return lookup_error + _TOOL_ERROR_HINT, event, RuntimeError(lookup_error)
            return lookup_error + _TOOL_ERROR_HINT, event, None
        prepare_call = getattr(spec.tools, "prepare_call", None)
        tool, params, prep_error = None, tool_call.arguments, None
        if callable(prepare_call):
            try:
                prepared = prepare_call(tool_call.name, tool_call.arguments)
                if isinstance(prepared, tuple) and len(prepared) == 3:
                    tool, params, prep_error = prepared
            except Exception:
                pass
        if prep_error:
            event = {
                "name": tool_call.name,
                "status": "error",
                "detail": prep_error.split(": ", 1)[-1][:120],
            }
            return (
                prep_error + _TOOL_ERROR_HINT,
                event,
                RuntimeError(prep_error) if spec.fail_on_tool_error else None,
            )
        try:
            if tool is not None:
                result = await tool.execute(**params)
            else:
                result = await spec.tools.execute(tool_call.name, params)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            event = {
                "name": tool_call.name,
                "status": "error",
                "detail": str(exc),
            }
            if spec.fail_on_tool_error:
                return f"Error: {type(exc).__name__}: {exc}", event, exc
            return f"Error: {type(exc).__name__}: {exc}", event, None

        if isinstance(result, str) and result.startswith("Error"):
            event = {
                "name": tool_call.name,
                "status": "error",
                "detail": result.replace("\n", " ").strip()[:120],
            }
            if spec.fail_on_tool_error:
                return result + _TOOL_ERROR_HINT, event, RuntimeError(result)
            return result + _TOOL_ERROR_HINT, event, None

        if isinstance(result, dict) and not (tool is not None and tool.result_kind == "content"):
            status = str(result.get("status", "")).lower()
            exit_code = result.get("exit_code")
            failed = (
                status in {"error", "failure", "failed", "cancelled", "blocked"}
                or result.get("timed_out") is True
                or (status == "exited" and isinstance(exit_code, int) and exit_code != 0)
            )
            if failed:
                detail = str(
                    result.get("message")
                    or result.get("failure_category")
                    or f"process exited with code {exit_code}"
                )[:120]
                event = {"name": tool_call.name, "status": "error", "detail": detail}
                error = RuntimeError(detail) if spec.fail_on_tool_error else None
                return result, event, error

        detail = "" if result is None else str(result)
        detail = detail.replace("\n", " ").strip()
        if not detail:
            detail = "(empty)"
        elif len(detail) > 120:
            detail = detail[:120] + "..."
        event = {"name": tool_call.name, "status": "ok", "detail": detail}
        if tool is not None:
            event["result_kind"] = tool.result_kind
            event["semantic_observation"] = bool(tool.interactive_session)
        outcome = normalize_action_outcome(tool_call.name, result, event)
        if outcome.failed:
            event = {
                "name": tool_call.name,
                "status": "error",
                "detail": outcome.summary or outcome.failure_kind or "semantic action failure",
                "result_kind": tool.result_kind if tool is not None else "action",
                "semantic_observation": bool(tool is not None and tool.interactive_session),
            }
        return result, event, None

    async def _emit_checkpoint(
        self,
        spec: AgentRunSpec,
        payload: dict[str, Any],
    ) -> None:
        callback = spec.checkpoint_callback
        if callback is None:
            return
        # 检查点是**非必要**的旁路持久化：它失败绝不能掀翻整轮任务。任何异常降级为
        # 告警，react 循环照常推进（真实实证：二进制工具输出曾让 checkpoint 落盘崩溃、
        # 连累整个任务中断）。
        try:
            await callback(payload)
        except Exception:
            logger.exception(
                "checkpoint_callback failed (non-fatal); continuing for {}",
                spec.session_key or "default",
            )

    @staticmethod
    def _append_final_message(messages: list[dict[str, Any]], content: str | None) -> None:
        if not content:
            return
        if (
            messages
            and messages[-1].get("role") == "assistant"
            and not messages[-1].get("tool_calls")
        ):
            if messages[-1].get("content") == content:
                return
            messages[-1] = build_assistant_message(content)
            return
        messages.append(build_assistant_message(content))

    @staticmethod
    def _append_model_error_placeholder(messages: list[dict[str, Any]]) -> None:
        if (
            messages
            and messages[-1].get("role") == "assistant"
            and not messages[-1].get("tool_calls")
        ):
            return
        messages.append(build_assistant_message(_PERSISTED_MODEL_ERROR_PLACEHOLDER))

    def _normalize_tool_result(
        self,
        spec: AgentRunSpec,
        tool_call_id: str,
        tool_name: str,
        result: Any,
    ) -> Any:
        result = ensure_nonempty_tool_result(tool_name, result)
        if getattr(getattr(spec.context_engine, "settings", None), "budget_mode", "fixed") == "window":
            # The complete captured receipt participates in the shared budget.
            return json.dumps(result, ensure_ascii=False) if isinstance(result, dict) else result
        if spec.max_tool_result_chars is None:
            return result
        try:
            content = maybe_persist_tool_result(
                spec.workspace,
                spec.session_key,
                tool_call_id,
                result,
                max_chars=spec.max_tool_result_chars,
            )
        except Exception as exc:
            logger.warning(
                "Tool result persist failed for {} in {}: {}; using raw result",
                tool_call_id,
                spec.session_key or "default",
                exc,
            )
            content = result
        # 结构化工具结果必须序列化成字符串：tool message 的 content 只能是
        # str/内容块，dict 直接下发会被网关序列化成空或损坏。
        if isinstance(content, dict):
            content = json.dumps(content, ensure_ascii=False)
        if isinstance(content, str) and len(content) > spec.max_tool_result_chars:
            return truncate_text(content, spec.max_tool_result_chars)
        return content

    @staticmethod
    def _drop_orphan_tool_results(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Drop tool results that have no matching assistant tool_call earlier in the history."""
        declared: set[str] = set()
        updated: list[dict[str, Any]] | None = None
        for idx, msg in enumerate(messages):
            role = msg.get("role")
            if role == "assistant":
                for tc in msg.get("tool_calls") or []:
                    if isinstance(tc, dict) and tc.get("id"):
                        declared.add(str(tc["id"]))
            if role == "tool":
                tid = msg.get("tool_call_id")
                if tid and str(tid) not in declared:
                    if updated is None:
                        updated = [dict(m) for m in messages[:idx]]
                    continue
            if updated is not None:
                updated.append(dict(msg))

        if updated is None:
            return messages
        return updated

    @staticmethod
    def _backfill_missing_tool_results(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Insert synthetic error results for orphaned tool_use blocks."""
        declared: list[tuple[int, str, str]] = []  # (assistant_idx, call_id, name)
        fulfilled: set[str] = set()
        for idx, msg in enumerate(messages):
            role = msg.get("role")
            if role == "assistant":
                for tc in msg.get("tool_calls") or []:
                    if isinstance(tc, dict) and tc.get("id"):
                        name = ""
                        func = tc.get("function")
                        if isinstance(func, dict):
                            name = func.get("name", "")
                        declared.append((idx, str(tc["id"]), name))
            elif role == "tool":
                tid = msg.get("tool_call_id")
                if tid:
                    fulfilled.add(str(tid))

        missing = [(ai, cid, name) for ai, cid, name in declared if cid not in fulfilled]
        if not missing:
            return messages

        updated = list(messages)
        offset = 0
        for assistant_idx, call_id, name in missing:
            insert_at = assistant_idx + 1 + offset
            while insert_at < len(updated) and updated[insert_at].get("role") == "tool":
                insert_at += 1
            updated.insert(
                insert_at,
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": _BACKFILL_CONTENT,
                },
            )
            offset += 1
        return updated

    @staticmethod
    def _microcompact(
        messages: list[dict[str, Any]],
        *,
        keep_recent: int = _MICROCOMPACT_KEEP_RECENT,
        tool_names: frozenset[str] | None = _COMPACTABLE_TOOLS,
    ) -> list[dict[str, Any]]:
        """Replace old eligible tool results with structured summaries.

        ``tool_names=None`` intentionally means all tool receipts are eligible;
        task-memory uses that mode while the public action path retains the
        historic allowlist.
        """
        compactable_indices: list[int] = []
        for idx, msg in enumerate(messages):
            if (msg.get("role") == "tool" and
                    (tool_names is None or msg.get("name") in tool_names)):
                compactable_indices.append(idx)

        keep_recent = max(0, keep_recent)
        if len(compactable_indices) <= keep_recent:
            return messages

        stale = compactable_indices[: len(compactable_indices) - keep_recent]
        updated: list[dict[str, Any]] | None = None
        for idx in stale:
            msg = messages[idx]
            content = msg.get("content")
            if not isinstance(content, str) or len(content) < _MICROCOMPACT_MIN_CHARS:
                continue
            name = msg.get("name", "tool")
            # 结构化摘要替代整条丢弃：同等体量下保留「做了什么、指标怎么变、
            # 失败多少次」，模型仍可据此决策，而不是只看到一句 omitted。
            summary = summarize_tool_result(content, name=name)
            if len(summary) >= len(content):
                continue
            if updated is None:
                updated = [dict(m) for m in messages]
            updated[idx]["content"] = summary

        return updated if updated is not None else messages

    def _exceeds_context_input_budget(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
    ) -> bool:
        """Return whether this exact provider request exceeds its hard input cap."""
        budget = self._context_input_budget(spec)
        if budget is None:
            return False
        from sn_agent.runtime.context_budget import estimate_context_tokens

        estimated_tokens, _ = estimate_context_tokens(
            self.provider, spec.model, messages, tools,
        )
        return estimated_tokens > budget

    def _apply_tool_result_budget(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        updated = messages
        for idx, message in enumerate(messages):
            if message.get("role") != "tool":
                continue
            normalized = self._normalize_tool_result(
                spec,
                str(message.get("tool_call_id") or f"tool_{idx}"),
                str(message.get("name") or "tool"),
                message.get("content"),
            )
            if normalized != message.get("content"):
                if updated is messages:
                    updated = [dict(m) for m in messages]
                updated[idx]["content"] = normalized
        return updated

    @staticmethod
    def _history_units(
        messages: list[dict[str, Any]],
    ) -> list[list[dict[str, Any]]]:
        """Group an assistant tool call and its results into one atomic unit."""
        units: list[list[dict[str, Any]]] = []
        idx = 0
        while idx < len(messages):
            message = messages[idx]
            unit = [message]
            idx += 1
            if message.get("role") == "assistant" and message.get("tool_calls"):
                while idx < len(messages) and messages[idx].get("role") == "tool":
                    unit.append(messages[idx])
                    idx += 1
            units.append(unit)
        return units

    @staticmethod
    def _fit_message_to_budget(
        message: dict[str, Any],
        token_budget: int,
    ) -> dict[str, Any] | None:
        """Truncate one oversized text message while preserving its head and tail."""
        if token_budget < 16:
            return None
        if estimate_message_tokens(message) <= token_budget:
            return message
        content = message.get("content")
        if not isinstance(content, str) or not content:
            return None

        marker = "\n\n[... context truncated ...]\n\n"
        low, high = 0, len(content)
        best: dict[str, Any] | None = None
        while low <= high:
            keep = (low + high) // 2
            head = int(keep * 0.65)
            tail = keep - head
            compacted = content[:head] + marker + (content[-tail:] if tail else "")
            candidate = dict(message)
            candidate["content"] = compacted
            if estimate_message_tokens(candidate) <= token_budget:
                best = candidate
                low = keep + 1
            else:
                high = keep - 1
        return best

    async def _finalize_context(
        self, spec: AgentRunSpec, messages: list[dict[str, Any]], *,
        tools: list[dict[str, Any]], trace_step: int, recovery: bool = False,
    ) -> list[dict[str, Any]]:
        finalize = getattr(spec.context_engine, "finalize_async", None) or getattr(spec.context_engine, "finalize", None)
        if callable(finalize):
            result = finalize(
                messages, tools=tools, target_tokens=self._context_input_budget(spec),
                task_epoch=spec.task_epoch_fn() if spec.task_epoch_fn else 1,
                iteration=trace_step - 1, recovery=recovery,
            )
            messages = await result if inspect.isawaitable(result) else result
        # Pin only framework-owned current guidance after all history/layout
        # passes (including recovery). Do not move human text or split tools.
        # A newer background notice or memory gate must follow dispatch advice.
        tail_kinds = (
            "goal.empty_handoff_facts", "goal.empty_handoff_recovery",
            "goal.communication_state", "goal.advisory", "goal.trajectory",
        )
        tail = {kind: [] for kind in tail_kinds}
        history = []
        for message in messages:
            kind = runtime_notice_kind(message, allow_legacy_prefix=False)
            if message.get("role") == "user" and kind in tail:
                tail[kind].append(message)
            else:
                history.append(message)
        return history + [message for kind in tail_kinds for message in tail[kind]]

    def _reserve_fixed_context(
        self, spec: AgentRunSpec, fixed_messages: list[dict[str, str]],
    ) -> AgentRunSpec:
        """Budget ordinary context separately; the final request keeps the full cap."""
        budget = self._context_input_budget(spec)
        if not fixed_messages or budget is None:
            return spec
        from sn_agent.runtime.context_budget import estimate_context_tokens

        fixed_tokens, _ = estimate_context_tokens(self.provider, spec.model, fixed_messages, [])
        # Reserve at least 20k, growing with the intact ledger if it gets larger.
        # Extra framing covers joins with the ordinary provider messages.
        reserve = max(20_000, fixed_tokens + 8)
        return dataclasses.replace(spec, context_block_limit=max(1, budget - reserve))

    @staticmethod
    def _with_fixed_context_messages(
        messages: list[dict[str, Any]], fixed_messages: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        """Insert Hook-owned fixed blocks after the compiled view.

        Fixed system rules join the system prefix; fixed data goes just before
        the final ``[TASK STATE]``/``[FOCUS]`` message so the focus card stays last.
        """
        if not fixed_messages:
            return messages
        system = [dict(message) for message in fixed_messages if message.get("role") == "system"]
        non_system = [dict(message) for message in fixed_messages if message.get("role") != "system"]
        prefix_end = 0
        while prefix_end < len(messages) and messages[prefix_end].get("role") == "system":
            prefix_end += 1
        tail = len(messages) - 1 if messages and messages[-1].get("role") == "user" else len(messages)
        tail = max(tail, prefix_end)
        return [*messages[:prefix_end], *system, *messages[prefix_end:tail], *non_system, *messages[tail:]]

    def _context_input_budget(self, spec: AgentRunSpec) -> int | None:
        window = spec.context_window_tokens
        if not window or window <= 0:
            return None
        from sn_agent.runtime.context_budget import hard_input_budget
        return hard_input_budget(window, self._context_output_reserve(spec),
                                 spec.context_block_limit,
                                 settings=getattr(spec.context_engine, "settings", None))

    def _context_output_reserve(self, spec: AgentRunSpec) -> int:
        """Use the same output reservation for governance and provider calls.

        Reserving an unbounded configured ``max_tokens`` previously left only
        ~18% of a large context window for input even though the provider path
        later capped output to 25%.  The mismatch forced compaction on nearly
        every turn and discarded useful history for output tokens that could
        never be requested.
        """
        provider_max_tokens = getattr(
            getattr(self.provider, "generation", None),
            "max_tokens",
            4096,
        )
        requested_output = (
            spec.max_tokens
            if isinstance(spec.max_tokens, int) and spec.max_tokens > 0
            else (
                provider_max_tokens
                if isinstance(provider_max_tokens, int) and provider_max_tokens > 0
                else 4096
            )
        )
        if spec.context_window_tokens and spec.context_window_tokens > 0:
            return min(
                requested_output,
                max(
                    256,
                    int(spec.context_window_tokens * _MAX_OUTPUT_WINDOW_FRACTION),
                ),
            )
        return requested_output

    def _snip_history(
        self,
        spec: AgentRunSpec,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        if not messages:
            return messages

        budget = self._context_input_budget(spec)
        if budget is None:
            return messages
        tool_definitions = spec.tools.get_definitions() if tools is None else tools

        from sn_agent.runtime.context_budget import estimate_context_tokens

        estimate, _ = estimate_context_tokens(
            self.provider,
            spec.model,
            messages,
            tool_definitions,
        )
        if estimate <= budget:
            return messages

        system_messages = [dict(msg) for msg in messages if msg.get("role") == "system"]
        non_system = [dict(msg) for msg in messages if msg.get("role") != "system"]
        if not non_system:
            return messages

        system_tokens = sum(estimate_message_tokens(msg) for msg in system_messages)
        tool_tokens, _ = estimate_context_tokens(
            self.provider,
            spec.model,
            [],
            tool_definitions,
        )
        remaining_budget = budget - system_tokens - tool_tokens
        if remaining_budget <= 0:
            logger.warning(
                "System prompt and tool schemas consume the entire context input "
                "budget (budget={}, system={}, tools={})",
                budget,
                system_tokens,
                tool_tokens,
            )
            return system_messages

        units = self._history_units(non_system)
        latest_user_unit: int | None = None
        for unit_idx, unit in enumerate(units):
            if any(message.get("role") == "user" for message in unit):
                latest_user_unit = unit_idx

        selected: dict[int, list[dict[str, Any]]] = {}
        used_tokens = 0
        if latest_user_unit is not None:
            user_unit = units[latest_user_unit]
            user_tokens = sum(estimate_message_tokens(msg) for msg in user_unit)
            user_budget = min(
                remaining_budget,
                max(256, remaining_budget // 4),
            )
            if user_tokens <= remaining_budget:
                selected[latest_user_unit] = user_unit
                used_tokens += user_tokens
            elif len(user_unit) == 1:
                fitted = self._fit_message_to_budget(user_unit[0], user_budget)
                if fitted is not None:
                    selected[latest_user_unit] = [fitted]
                    used_tokens += estimate_message_tokens(fitted)

        candidate_indices = [idx for idx in range(len(units) - 1, -1, -1) if idx not in selected]
        for unit_idx in candidate_indices:
            unit = units[unit_idx]
            unit_tokens = sum(estimate_message_tokens(msg) for msg in unit)
            if used_tokens + unit_tokens > remaining_budget:
                continue
            selected[unit_idx] = unit
            used_tokens += unit_tokens

        kept = [message for unit_idx in sorted(selected) for message in selected[unit_idx]]
        start = find_legal_message_start(kept)
        if start:
            kept = kept[start:]
        return system_messages + kept

    async def _partition_tool_batches(
        self,
        spec: AgentRunSpec,
        tool_calls: list[ToolCallRequest],
        dispatch: RustDispatch | None,
    ) -> list[list[ToolCallRequest]]:
        if spec.concurrent_tools:
            get_tool = getattr(spec.tools, "get", None)
            tools = (get_tool(call.name) if callable(get_tool) else None for call in tool_calls)
            profile = "".join("1" if tool and tool.concurrency_safe else "0" for tool in tools)
        else:
            profile = "0" * len(tool_calls)
        if dispatch is None:
            async with RustDispatch(None, None) as standalone:
                lengths = await standalone.tool_batches(profile)
        else:
            lengths = await dispatch.tool_batches(profile)

        batches: list[list[ToolCallRequest]] = []
        offset = 0
        for length in lengths:
            batches.append(tool_calls[offset:offset + length])
            offset += length
        return batches
