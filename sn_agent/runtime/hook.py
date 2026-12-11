"""Shared lifecycle hook primitives for agent runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from sn_agent.runtime.context_item import ContextItem, ContextKind
from sn_agent.runtime.decision_postprocess import ActionRejected
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.utils.helpers import estimate_message_tokens, truncate_text


@dataclass(slots=True)
class AgentHookContext:
    """Mutable per-iteration state exposed to runner hooks."""

    iteration: int
    messages: list[dict[str, Any]]
    decision_context: list | None = None
    task_epoch: int | None = None
    response: LLMResponse | None = None
    usage: dict[str, int] = field(default_factory=dict)
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    tool_results: list[Any] = field(default_factory=list)
    tool_events: list[dict[str, str]] = field(default_factory=list)
    # Canonical side channel. Raw tool_results remain untouched for model compatibility.
    action_outcomes: list[Any] = field(default_factory=list)
    final_content: str | None = None
    stop_reason: str | None = None
    error: str | None = None
    # step 级遥测（runner 在模型调用后填充；旁路字段，缺省 None 零影响）
    model: str | None = None
    llm_duration_ms: int | None = None
    # Side-channel notes from runtime components. They are not model messages;
    # presentation hooks may render them after the corresponding iteration.
    runtime_notes: list[dict[str, Any]] = field(default_factory=list)
    # Hooks later in a CompositeHook can align sidecar ledgers with AgentStep.
    step_number: int | None = None
    segment_id: str | None = None
    objective_progress: float | None = None
    objective_progress_confidence: float = 0.0
    objective_progress_source: str | None = None
    objective_event_ids: tuple[str, ...] = ()
    objective_evidence_refs: tuple[str, ...] = ()
    terminal_outcome: str | None = None
    # A successful explicit memory-write tool can own this step's snapshot.
    preserve_working_memory: bool = False
    # Ephemeral, typed model context. Hooks publish current snapshots here
    # instead of rewriting the canonical conversation history. The runner
    # materializes these items only for the current provider request.
    context_items: dict[str, ContextItem] = field(default_factory=dict)
    suppressed_context_markers: set[str] = field(default_factory=set)
    # Fixed request blocks bypass the ordinary context-item compiler and final
    # budget gate.  Their owner is responsible for their complete content and
    # lifecycle; the runner reserves their budget before ordinary governance
    # and inserts them into the provider request afterwards.
    fixed_context_messages: list[dict[str, str]] = field(default_factory=list)

    def suppress_context_marker(self, marker: str) -> None:
        """Hide a legacy persisted snapshot owned by the current hook."""
        if marker:
            self.suppressed_context_markers.add(marker)

    def set_fixed_context_messages(self, messages: list[dict[str, str]]) -> None:
        """Set raw, request-scoped messages that must not be compacted.

        This is intentionally separate from ``set_context_item``: fixed
        messages have no token cap and are inserted only after normal context
        governance has completed.
        """
        self.fixed_context_messages = [
            {"role": str(message["role"]), "content": str(message["content"])}
            for message in messages
            if message.get("role") in {"system", "user"}
            and isinstance(message.get("content"), str)
        ]

    def set_context_item(
        self,
        *,
        item_id: str,
        kind: ContextKind,
        source: str,
        content: str,
        priority: int = 50,
        required: bool = False,
        marker: str | None = None,
        max_tokens: int = 10_000,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Publish one bounded, request-scoped context snapshot.

        Stable item IDs make multiple hooks deterministic and let later hooks
        intentionally supersede an earlier snapshot without creating a model
        message or a context-history rebase.
        """
        bounded = str(content)
        token_cap = max(256, min(10_000, int(max_tokens)))
        estimate = estimate_message_tokens({"role": "user", "content": bounded})
        # Required snapshots must not lose facts silently. Optional sections
        # are selected by their owner; the final request budget remains hard.
        protected = required or bool((metadata or {}).get("protected"))
        while estimate > token_cap and bounded and not protected:
            ratio = token_cap / max(estimate, 1)
            next_chars = max(32, int(len(bounded) * ratio * 0.92))
            if next_chars >= len(bounded):
                next_chars = max(32, len(bounded) - 32)
            next_value = truncate_text(bounded, next_chars)
            if next_value == bounded:
                break
            bounded = next_value
            estimate = estimate_message_tokens({"role": "user", "content": bounded})
        self.context_items[item_id] = ContextItem(
            item_id=item_id,
            kind=kind,
            source=source,
            role="user",
            content=bounded,
            scope="step",
            freshness="step",
            priority=priority,
            required=required,
            metadata={
                **dict(metadata or {}),
                "ephemeral_overlay": True,
                "marker": marker,
                "max_tokens": token_cap,
                "truncated": bounded != content,
                "over_budget": estimate > token_cap,
            },
        )


def refresh_tail_context_message(messages: list[dict[str, Any]], marker: str, content: str) -> bool:
    """Compatibility helper for legacy hooks that still persist snapshots.

    New hooks should use ``AgentHookContext.set_context_item`` so dynamic state
    never enters canonical history. Return whether the legacy list was mutated.
    """
    matches: list[int] = []
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if (
            msg.get("role") == "user"
            and isinstance(msg.get("content"), str)
            and msg["content"].startswith(marker)
        ):
            matches.append(i)
    if len(matches) == 1 and messages[matches[0]].get("content") == content:
        return False
    for i in matches:
        del messages[i]
    messages.append({"role": "user", "content": content})
    return True


class AgentHook:
    """Minimal lifecycle surface for shared runner customization."""

    def __init__(self, reraise: bool = False) -> None:
        self._reraise = reraise

    def wants_streaming(self) -> bool:
        return False

    async def before_iteration(self, context: AgentHookContext) -> None:
        pass

    async def on_stream(self, context: AgentHookContext, delta: str) -> None:
        pass

    async def on_stream_end(self, context: AgentHookContext, *, resuming: bool) -> None:
        pass

    async def before_execute_tools(self, context: AgentHookContext) -> None:
        pass

    async def after_iteration(self, context: AgentHookContext) -> None:
        pass

    def transform_assistant_text(self, context: AgentHookContext, text: str) -> str:
        """入 history 前转换 assistant 文本（如剥离 decision block）。

        只改 content 文本，不触碰 thinking_blocks/tool_calls。默认恒等。
        """
        return text

    def finalize_content(self, context: AgentHookContext, content: str | None) -> str | None:
        return content


class CompositeHook(AgentHook):
    """Fan-out hook that delegates to an ordered list of hooks.

    Error isolation: async methods catch and log per-hook exceptions
    so a faulty custom hook cannot crash the agent loop.
    ``finalize_content`` is a pipeline (no isolation — bugs should surface).
    """

    __slots__ = ("_hooks",)

    def __init__(self, hooks: list[AgentHook]) -> None:
        super().__init__()
        self._hooks = list(hooks)

    def wants_streaming(self) -> bool:
        return any(h.wants_streaming() for h in self._hooks)

    async def _for_each_hook_safe(self, method_name: str, *args: Any, **kwargs: Any) -> None:
        for h in self._hooks:
            if getattr(h, "_reraise", False):
                await getattr(h, method_name)(*args, **kwargs)
                continue

            try:
                await getattr(h, method_name)(*args, **kwargs)
            except ActionRejected:
                # 拒发是协议信号而非 hook 故障，必须穿透到 runner
                raise
            except Exception:
                logger.exception("AgentHook.{} error in {}", method_name, type(h).__name__)

    async def before_iteration(self, context: AgentHookContext) -> None:
        await self._for_each_hook_safe("before_iteration", context)

    async def on_stream(self, context: AgentHookContext, delta: str) -> None:
        await self._for_each_hook_safe("on_stream", context, delta)

    async def on_stream_end(self, context: AgentHookContext, *, resuming: bool) -> None:
        await self._for_each_hook_safe("on_stream_end", context, resuming=resuming)

    async def before_execute_tools(self, context: AgentHookContext) -> None:
        await self._for_each_hook_safe("before_execute_tools", context)

    async def after_iteration(self, context: AgentHookContext) -> None:
        await self._for_each_hook_safe("after_iteration", context)

    def transform_assistant_text(self, context: AgentHookContext, text: str) -> str:
        for h in self._hooks:
            text = h.transform_assistant_text(context, text)
        return text

    def finalize_content(self, context: AgentHookContext, content: str | None) -> str | None:
        for h in self._hooks:
            content = h.finalize_content(context, content)
        return content
