"""Base LLM provider interface."""

import asyncio
import inspect
import json
import os
import random
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

from loguru import logger

from sn_agent.runtime.llm_usage_monitor import active_recorder
from sn_agent.utils.helpers import image_placeholder_text


@dataclass
class ToolCallRequest:
    """A tool call request from the LLM."""
    id: str
    name: str
    arguments: dict[str, Any]
    extra_content: dict[str, Any] | None = None
    provider_specific_fields: dict[str, Any] | None = None
    function_provider_specific_fields: dict[str, Any] | None = None

    def to_openai_tool_call(self) -> dict[str, Any]:
        """Serialize to an OpenAI-style tool_call payload."""
        tool_call = {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }
        if self.extra_content:
            tool_call["extra_content"] = self.extra_content
        if self.provider_specific_fields:
            tool_call["provider_specific_fields"] = self.provider_specific_fields
        if self.function_provider_specific_fields:
            tool_call["function"]["provider_specific_fields"] = self.function_provider_specific_fields
        return tool_call


@dataclass
class LLMResponse:
    """Response from an LLM provider."""
    content: str | None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    retry_after: float | None = None  # Provider supplied retry wait in seconds.
    reasoning_content: str | None = None  # Kimi, DeepSeek-R1, MiMo etc.
    thinking_blocks: list[dict] | None = None  # Anthropic extended thinking
    # Opaque provider-owned continuation state.  It is persisted with the
    # assistant message and replayed only by the provider that understands it.
    provider_state: dict[str, Any] | None = None
    # Structured error metadata used by retry policy when finish_reason == "error".
    error_status_code: int | None = None
    error_kind: str | None = None  # e.g. "timeout", "connection"
    error_type: str | None = None  # Provider/type semantic, e.g. insufficient_quota.
    error_code: str | None = None  # Provider/code semantic, e.g. rate_limit_exceeded.
    error_retry_after_s: float | None = None
    error_should_retry: bool | None = None
    # True only when the provider retry loop has already spent its complete
    # budget.  Outer orchestration must not start a second identical retry
    # loop; it may still retry after a real request repair.
    retry_exhausted: bool = False
    # 重试链（由 _run_with_retry 填充）：每次尝试一条
    # {attempt, finish_reason, error_kind, error_status_code, content_head, retry_after, ts}。
    # 缺省空列表 = 单次成功、无重试；向后兼容旧调用方。
    attempts: list[dict[str, Any]] = field(default_factory=list)
    # 重试耗尽时最后一次实际发出的请求体（provider 构造后的完整参数，不含密钥），
    # 供 llm_io 脱敏落盘后原样重放；其余情况为 None。
    failed_request: dict[str, Any] | None = None

    @property
    def has_tool_calls(self) -> bool:
        """Check if response contains tool calls."""
        return len(self.tool_calls) > 0


@dataclass(frozen=True)
class GenerationSettings:
    """Default generation settings."""

    temperature: float = 0.7
    max_tokens: int = 4096
    reasoning_effort: str | None = None



# 关闭思考的取值。此前各 provider 各自解读同一个字符串，语义甚至相反：
# OpenAI-compat 路径显式排除 "none"，而 Anthropic 的 `bool(reasoning_effort)`
# 把 "none" 当真值 → 反而开启思考。而 status 代理与上下文摘要固定传 "none"，
# 于是这些本该省钱的旁路请求在 Anthropic 下会偷偷启用推理。
_THINKING_DISABLED = frozenset({"", "none", "off", "disabled", "minimal", "provider_default"})


def thinking_requested(reasoning_effort: object) -> bool:
    """本次请求是否真的要求了思考。各 provider 一律走这里，不再各自解读字符串。"""
    if not isinstance(reasoning_effort, str):
        return bool(reasoning_effort)
    return reasoning_effort.strip().lower() not in _THINKING_DISABLED


def provider_request_timeout_seconds(default: float = 180.0) -> float:
    """Bound one physical provider request at the SDK transport layer.

    SDK defaults are commonly ten minutes. A dead socket at that duration can
    consume the whole autonomous-run wall clock before our retry policy gets a
    chance to classify the failure. The environment override keeps deployments
    tunable without creating another provider-specific config dialect.
    """
    raw = os.environ.get("SN_AGENT_LLM_REQUEST_TIMEOUT_S", "").strip()
    if not raw:
        return default
    try:
        return max(1.0, float(raw))
    except ValueError:
        return default


class LLMProvider(ABC):
    """Base class for LLM providers."""

    _CHAT_RETRY_DELAYS = (1, 2, 4)
    _PERSISTENT_MAX_DELAY = 60
    _PERSISTENT_IDENTICAL_ERROR_LIMIT = 10
    # A dropped network is not a bad request: learn3 lost 宗师 at step 1244 and 种花 runs 4–5 to an
    # outage of a few hours, after 4 tries in 7 seconds. Wait it out this long before giving up.
    _OUTAGE_WAIT_SECONDS = 1800
    _RETRY_HEARTBEAT_CHUNK = 30
    # 原始 C0 控制字符（除 \t\n\r 外）与 DEL 在 JSON 字符串体中非法，
    # 部分上游网关会因此拒绝请求（如 "messages 参数非法" / error 1214）。
    # 终端和远程会话日志常内嵌这些字节，读入对话后会污染 messages。
    _CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
    # 替换字符占比超过此值即视为整段解码失败。
    # 阈值刻意比 web_fetch 的 2% 宽：在源头拒收只损失一次抓取，可以严格；
    # 到了传输层，被丢掉的是**已经产生的工作内容**，所以只兜住整段损坏
    # （满屏 U+FFFD），偶发几个坏字符照常放行。
    _MOJIBAKE_RATIO = 0.10
    _TRANSIENT_ERROR_MARKERS = (
        "429",
        "rate limit",
        "500",
        "502",
        "503",
        "504",
        "overloaded",
        "timeout",
        "timed out",
        "connection",
        "context canceled",
        "context cancelled",
        "server error",
        "temporarily unavailable",
    )
    _RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})
    _TRANSIENT_ERROR_KINDS = frozenset({"timeout", "connection"})
    _NON_RETRYABLE_429_ERROR_TOKENS = frozenset({
        "insufficient_quota",
        "quota_exceeded",
        "quota_exhausted",
        "billing_hard_limit_reached",
        "insufficient_balance",
        "credit_balance_too_low",
        "billing_not_active",
        "payment_required",
        "org_monthly_quota_exhausted",
        "monthly_budget_exceeded",
    })
    _RETRYABLE_429_ERROR_TOKENS = frozenset({
        "rate_limit_exceeded",
        "rate_limit_error",
        "too_many_requests",
        "request_limit_exceeded",
        "requests_limit_exceeded",
        "overloaded_error",
    })
    _NON_RETRYABLE_429_TEXT_MARKERS = (
        "insufficient_quota",
        "insufficient quota",
        "quota exceeded",
        "quota exhausted",
        "billing hard limit",
        "billing_hard_limit_reached",
        "billing not active",
        "insufficient balance",
        "insufficient_balance",
        "credit balance too low",
        "payment required",
        "out of credits",
        "out of quota",
        "exceeded your current quota",
        "org_monthly_quota_exhausted",
        "monthly budget exhausted",
        "部门月度预算已用尽",
        "余额不足",
    )
    _RETRYABLE_429_TEXT_MARKERS = (
        "rate limit",
        "rate_limit",
        "too many requests",
        "retry after",
        "try again in",
        "temporarily unavailable",
        "overloaded",
        "concurrency limit",
    )

    _SENTINEL = object()

    def __init__(self, api_key: str | None = None, api_base: str | None = None):
        self.api_key = api_key
        self.api_base = api_base
        self.generation: GenerationSettings = GenerationSettings()
        self.usage_monitor: Any = None  # 可选的逐次请求用量台账（尽力而为）。

    async def aclose(self) -> None:
        """Close the SDK HTTP client while its owning event loop is still alive."""
        client = getattr(self, "_client", None)
        if client is None:
            return
        self._client = None
        close = getattr(client, "close", None) or getattr(client, "aclose", None)
        if not callable(close):
            return
        result = close()
        if inspect.isawaitable(result):
            await result

    @classmethod
    def _clean_control_text(cls, text: str) -> str:
        """移除非法控制字节并压掉整段乱码，返回清洗后的字符串。

        控制字节之外还要处理**解码失败的正文**：编码判错的网页会解出满屏
        U+FFFD，网关据此判 DataInspectionFailed 拒掉整个请求。这类内容一旦
        进了历史就永久留在那里，而历史只增不减 ⇒ 后续每一轮都被同样拒绝。
        源头修复在 web_fetch 的编码判定；这里是传输层兜底，任何来源（终端
        输出、日志、文件读取）的乱码都不该被送到上游。
        """
        cleaned = cls._CONTROL_CHAR_RE.sub("", text)
        if not cleaned:
            return cleaned
        replacements = cleaned.count("�")
        if replacements and replacements / len(cleaned) > cls._MOJIBAKE_RATIO:
            return (
                f"[{replacements} undecodable characters removed — content was not "
                "valid text in any detected encoding]"
            )
        return cleaned

    @classmethod
    def _sanitize_control_chars(
        cls, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """清除消息 content 中的非法控制字节，避免上游因 "参数非法"(1214) 拒绝请求。

        仅在实际发生改动时复制对应消息/块，未命中则原样返回，避免无谓拷贝。
        """
        result: list[dict[str, Any]] = []
        changed_any = False
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                cleaned = cls._clean_control_text(content)
                if cleaned != content:
                    new_msg = dict(msg)
                    new_msg["content"] = cleaned
                    result.append(new_msg)
                    changed_any = True
                    continue
            elif isinstance(content, list):
                new_items: list[Any] = []
                block_changed = False
                for item in content:
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        cleaned = cls._clean_control_text(item["text"])
                        if cleaned != item["text"]:
                            item = {**item, "text": cleaned}
                            block_changed = True
                    new_items.append(item)
                if block_changed:
                    new_msg = dict(msg)
                    new_msg["content"] = new_items
                    result.append(new_msg)
                    changed_any = True
                    continue
            elif isinstance(content, dict) and isinstance(content.get("text"), str):
                cleaned = cls._clean_control_text(content["text"])
                if cleaned != content["text"]:
                    new_msg = dict(msg)
                    new_msg["content"] = {**content, "text": cleaned}
                    result.append(new_msg)
                    changed_any = True
                    continue
            result.append(msg)
        return result if changed_any else messages

    @staticmethod
    def _sanitize_empty_content(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Sanitize message content: fix empty blocks, strip internal _meta fields."""
        messages = LLMProvider._sanitize_control_chars(messages)
        result: list[dict[str, Any]] = []
        for msg in messages:
            content = msg.get("content")

            if isinstance(content, str) and not content:
                clean = dict(msg)
                clean["content"] = None if (msg.get("role") == "assistant" and msg.get("tool_calls")) else "(empty)"
                result.append(clean)
                continue

            if isinstance(content, list):
                new_items: list[Any] = []
                changed = False
                for item in content:
                    if (
                        isinstance(item, dict)
                        and item.get("type") in ("text", "input_text", "output_text")
                        and not item.get("text")
                    ):
                        changed = True
                        continue
                    if isinstance(item, dict) and "_meta" in item:
                        new_items.append({k: v for k, v in item.items() if k != "_meta"})
                        changed = True
                    else:
                        new_items.append(item)
                if changed:
                    clean = dict(msg)
                    if new_items:
                        clean["content"] = new_items
                    elif msg.get("role") == "assistant" and msg.get("tool_calls"):
                        clean["content"] = None
                    else:
                        clean["content"] = "(empty)"
                    result.append(clean)
                    continue

            if isinstance(content, dict):
                clean = dict(msg)
                clean["content"] = [content]
                result.append(clean)
                continue

            result.append(msg)
        return result

    @staticmethod
    def _tool_name(tool: dict[str, Any]) -> str:
        """Extract tool name from either OpenAI or Anthropic-style tool schemas."""
        name = tool.get("name")
        if isinstance(name, str):
            return name
        fn = tool.get("function")
        if isinstance(fn, dict):
            fname = fn.get("name")
            if isinstance(fname, str):
                return fname
        return ""

    @classmethod
    def _tool_cache_marker_indices(cls, tools: list[dict[str, Any]]) -> list[int]:
        """Return cache marker indices: builtin/MCP boundary and tail index."""
        if not tools:
            return []

        tail_idx = len(tools) - 1
        last_builtin_idx: int | None = None
        for i in range(tail_idx, -1, -1):
            if not cls._tool_name(tools[i]).startswith("mcp_"):
                last_builtin_idx = i
                break

        ordered_unique: list[int] = []
        for idx in (last_builtin_idx, tail_idx):
            if idx is not None and idx not in ordered_unique:
                ordered_unique.append(idx)
        return ordered_unique

    @staticmethod
    def _sanitize_request_messages(
        messages: list[dict[str, Any]],
        allowed_keys: frozenset[str],
    ) -> list[dict[str, Any]]:
        """Keep only provider-safe message keys and normalize assistant content."""
        sanitized = []
        for msg in messages:
            clean = {k: v for k, v in msg.items() if k in allowed_keys}
            if clean.get("role") == "assistant" and "content" not in clean:
                clean["content"] = None
            sanitized.append(clean)
        return sanitized

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        """
        Send a chat completion request.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            tools: Optional list of tool definitions.
            model: Model identifier (provider-specific).
            max_tokens: Maximum tokens in response.
            temperature: Sampling temperature.
            tool_choice: Tool selection strategy ("auto", "required", or specific tool dict).

        Returns:
            LLMResponse with content and/or tool calls.
        """
        pass

    @classmethod
    def _is_transient_error(cls, content: str | None) -> bool:
        err = (content or "").lower()
        return any(marker in err for marker in cls._TRANSIENT_ERROR_MARKERS)

    @property
    def routing_affinity_tag(self) -> str | None:
        """当前会话亲和值的短标签（写进重试记录便于核对）；不支持的 provider 为 None。"""
        return None

    def rotate_routing_affinity(self) -> bool:
        """更换会话亲和值并返回是否更换；默认 provider 没有亲和头，什么都不做。"""
        return False

    @classmethod
    def is_quota_exhausted(cls, response: LLMResponse) -> bool:
        """Billing/quota blocks cannot be repaired by waiting or changing context."""
        if response.finish_reason != "error":
            return False
        tokens = {
            cls._normalize_error_token(response.error_type),
            cls._normalize_error_token(response.error_code),
            *cls._extract_error_type_code(response.content),
        }
        if any(token in cls._NON_RETRYABLE_429_ERROR_TOKENS for token in tokens):
            return True
        content = (response.content or "").lower()
        return any(marker in content for marker in cls._NON_RETRYABLE_429_TEXT_MARKERS)

    @classmethod
    def _is_transient_response(cls, response: LLMResponse) -> bool:
        """Prefer structured error metadata, fallback to text markers for legacy providers."""
        if cls.is_quota_exhausted(response):
            return False
        if response.error_should_retry is not None:
            return bool(response.error_should_retry)

        if response.error_status_code is not None:
            status = int(response.error_status_code)
            if status == 429:
                return cls._is_retryable_429_response(response)
            if status in cls._RETRYABLE_STATUS_CODES or status >= 500:
                return True

        kind = (response.error_kind or "").strip().lower()
        if kind in cls._TRANSIENT_ERROR_KINDS:
            return True

        return cls._is_transient_error(response.content)

    @staticmethod
    def _normalize_error_token(value: Any) -> str | None:
        if value is None:
            return None
        token = str(value).strip().lower()
        return token or None

    @classmethod
    def _extract_error_type_code(cls, payload: Any) -> tuple[str | None, str | None]:
        data: dict[str, Any] | None = None
        if isinstance(payload, dict):
            data = payload
        elif isinstance(payload, str):
            text = payload.strip()
            if text:
                try:
                    parsed = json.loads(text)
                except Exception:
                    parsed = None
                if isinstance(parsed, dict):
                    data = parsed
        if not isinstance(data, dict):
            return None, None

        error_obj = data.get("error")
        type_value = data.get("type")
        code_value = data.get("code")
        if isinstance(error_obj, dict):
            type_value = error_obj.get("type") or type_value
            code_value = error_obj.get("code") or code_value

        return cls._normalize_error_token(type_value), cls._normalize_error_token(code_value)

    @classmethod
    def _is_retryable_429_response(cls, response: LLMResponse) -> bool:
        type_token = cls._normalize_error_token(response.error_type)
        code_token = cls._normalize_error_token(response.error_code)
        semantic_tokens = {
            token for token in (type_token, code_token)
            if token is not None
        }
        if any(token in cls._NON_RETRYABLE_429_ERROR_TOKENS for token in semantic_tokens):
            return False

        content = (response.content or "").lower()
        if any(marker in content for marker in cls._NON_RETRYABLE_429_TEXT_MARKERS):
            return False

        if any(token in cls._RETRYABLE_429_ERROR_TOKENS for token in semantic_tokens):
            return True
        if any(marker in content for marker in cls._RETRYABLE_429_TEXT_MARKERS):
            return True
        # Unknown 429 defaults to WAIT+retry.
        return True

    @staticmethod
    def _enforce_role_alternation(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Merge consecutive same-role messages and drop trailing assistant messages.

        Some providers (OpenAI-compat, Azure, vLLM, Ollama, etc.) reject requests
        where the last message is 'assistant' (prefill not supported) or two
        consecutive non-system messages share the same role.
        """
        if not messages:
            return messages

        merged: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if (
                merged
                and role != "system"
                and role not in ("tool",)
                and merged[-1].get("role") == role
                and role in ("user", "assistant")
            ):
                prev = merged[-1]
                if role == "assistant":
                    prev_has_tools = bool(prev.get("tool_calls"))
                    curr_has_tools = bool(msg.get("tool_calls"))
                    if curr_has_tools:
                        merged[-1] = dict(msg)
                        continue
                    if prev_has_tools:
                        continue
                prev_content = prev.get("content") or ""
                curr_content = msg.get("content") or ""
                if isinstance(prev_content, str) and isinstance(curr_content, str):
                    prev["content"] = (prev_content + "\n\n" + curr_content).strip()
                elif role == "user" and isinstance(prev_content, (str, list)) and isinstance(curr_content, (str, list)):
                    # A dynamic tail may follow an image/audio user turn. Keep
                    # every content block when coalescing these adjacent turns.
                    prev_parts = prev_content if isinstance(prev_content, list) else [{"type": "text", "text": prev_content}]
                    curr_parts = curr_content if isinstance(curr_content, list) else [{"type": "text", "text": curr_content}]
                    prev["content"] = [*prev_parts, *curr_parts]
                else:
                    merged[-1] = dict(msg)
            else:
                merged.append(dict(msg))

        last_popped = None
        while merged and merged[-1].get("role") == "assistant":
            last_popped = merged.pop()

        # If removing trailing assistant messages left only system messages,
        # the request would be invalid for most providers (e.g. Zhipu/GLM
        # error 1214).  Recover by converting the last popped assistant
        # message to a user message so the LLM can still see the content.
        if (
            merged
            and last_popped is not None
            and not any(m.get("role") in ("user", "tool") for m in merged)
        ):
            recovered = dict(last_popped)
            recovered["role"] = "user"
            merged.append(recovered)

        return merged

    @staticmethod
    def _strip_image_content(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
        """Replace image_url blocks with text placeholder. Returns None if no images found."""
        found = False
        result = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                new_content = []
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "image_url":
                        path = (b.get("_meta") or {}).get("path", "")
                        placeholder = image_placeholder_text(path, empty="[image omitted]")
                        new_content.append({"type": "text", "text": placeholder})
                        found = True
                    else:
                        new_content.append(b)
                result.append({**msg, "content": new_content})
            else:
                result.append(msg)
        return result if found else None

    @staticmethod
    def _strip_image_content_inplace(messages: list[dict[str, Any]]) -> bool:
        """Replace image_url blocks with text placeholder *in-place*.

        Mutates the content lists of the original message dicts so that
        callers holding references to those dicts also see the stripped
        version.
        """
        found = False
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                for i, b in enumerate(content):
                    if isinstance(b, dict) and b.get("type") == "image_url":
                        path = (b.get("_meta") or {}).get("path", "")
                        placeholder = image_placeholder_text(path, empty="[image omitted]")
                        content[i] = {"type": "text", "text": placeholder}
                        found = True
        return found

    async def _safe_chat(self, **kwargs: Any) -> LLMResponse:
        """Call chat() and convert unexpected exceptions to error responses."""
        try:
            if "response_schema" in kwargs:
                return await self.chat_structured(**kwargs)
            return await self.chat(**kwargs)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return LLMResponse(content=f"Error calling LLM: {exc}", finish_reason="error")

    def structured_capabilities(self, model: str | None) -> dict[str, Any]:
        """No guesses for unknown routes; profiles are exact-model, never cached."""
        name = model or self.get_default_model()
        profile = getattr(self, "model_capabilities", {}).get(name, {})
        return {"response_mode": "text", "thinking_control": "unknown",
                "context_window_tokens": profile.get("context_window_tokens"),
                "requested_response_mode": profile.get("structured_output", "text"),
                "route": type(self).__name__, "model": name}

    async def chat_structured(self, *, response_schema: dict[str, Any], **kwargs: Any) -> LLMResponse:
        """Portable text fallback. Native backends override for one physical request."""
        return await self.chat(**kwargs)

    def _validate_response_protocol(
        self,
        response: LLMResponse,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        """Convert incomplete provider state into a retryable response error.

        Providers may override this when their responses contain opaque state
        that must be replayed on later calls. Validation happens before tool
        execution so an unreplayable tool transaction never enters history.
        """
        return response

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        on_content_delta: Callable[[str], Awaitable[None]] | None = None,
        on_reasoning_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> LLMResponse:
        """Stream a chat completion, calling *on_content_delta* for each text chunk.

        Returns the same ``LLMResponse`` as :meth:`chat`.  The default
        implementation falls back to a non-streaming call and delivers the
        full content as a single delta.  Providers that support native
        streaming should override this method.
        """
        response = await self.chat(
            messages=messages, tools=tools, model=model,
            max_tokens=max_tokens, temperature=temperature,
            reasoning_effort=reasoning_effort, tool_choice=tool_choice,
        )
        if on_reasoning_delta and response.reasoning_content:
            await on_reasoning_delta(response.reasoning_content)
        if on_content_delta and response.content:
            await on_content_delta(response.content)
        return response

    async def _safe_chat_stream(self, **kwargs: Any) -> LLMResponse:
        """Call chat_stream() and convert unexpected exceptions to error responses."""
        try:
            return await self.chat_stream(**kwargs)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return LLMResponse(content=f"Error calling LLM: {exc}", finish_reason="error")

    _QWEN_AUXILIARY_REASONING_EFFORT: dict[str, str] = {
        "ledger_curator": "none",
        "procedure_memory": "none",
        "goal_progress_reply": "none",
        "goal_reflection": "low",
        "goal_initial_planner": "low",
    }

    def _resolve_reasoning_effort(
        self,
        reasoning_effort: object,
        model: str | None,
        caller: str,
    ) -> Any:
        if reasoning_effort is not self._SENTINEL:
            return reasoning_effort
        default_effort = self.generation.reasoning_effort
        if default_effort is not None:
            return default_effort
        effective_model = (model or self.get_default_model() or "").lower()
        if "qwen" in effective_model:
            return self._QWEN_AUXILIARY_REASONING_EFFORT.get(caller)
        return None

    async def chat_stream_with_retry(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: object = _SENTINEL,
        temperature: object = _SENTINEL,
        reasoning_effort: object = _SENTINEL,
        tool_choice: str | dict[str, Any] | None = None,
        on_content_delta: Callable[[str], Awaitable[None]] | None = None,
        on_reasoning_delta: Callable[[str], Awaitable[None]] | None = None,
        retry_mode: str = "standard",
        on_retry_wait: Callable[[str], Awaitable[None]] | None = None,
        caller: str = "unknown",
    ) -> LLMResponse:
        """Call chat_stream() with retry on transient provider failures.

        ``caller`` 标明是哪个子系统发起的调用（main / status / summary /
        judge / mining / evolver）。没有它就无法回答「这条 provider 警告来自
        主代理还是旁路请求」——而旁路调用既不进 llm_io 也不进 TaskResult.usage，
        实测 status 代理几乎每个成功步都会额外发一次请求。
        """
        if max_tokens is self._SENTINEL or max_tokens is None:
            max_tokens = self.generation.max_tokens
        if temperature is self._SENTINEL or temperature is None:
            temperature = self.generation.temperature
        reasoning_effort = self._resolve_reasoning_effort(reasoning_effort, model, caller)

        kw: dict[str, Any] = dict(
            messages=messages, tools=tools, model=model,
            max_tokens=max_tokens, temperature=temperature,
            reasoning_effort=reasoning_effort, tool_choice=tool_choice,
            on_content_delta=on_content_delta,
        )
        if on_reasoning_delta is not None:
            kw["on_reasoning_delta"] = on_reasoning_delta
        return await self._run_with_retry(
            self._safe_chat_stream,
            kw,
            messages,
            retry_mode=retry_mode,
            on_retry_wait=on_retry_wait,
            caller=caller,
        )

    async def chat_with_retry(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: object = _SENTINEL,
        temperature: object = _SENTINEL,
        reasoning_effort: object = _SENTINEL,
        tool_choice: str | dict[str, Any] | None = None,
        retry_mode: str = "standard",
        on_retry_wait: Callable[[str], Awaitable[None]] | None = None,
        caller: str = "unknown",
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Call chat() with retry on transient provider failures.

        Parameters default to ``self.generation`` when not explicitly passed,
        so callers no longer need to thread temperature / max_tokens /
        reasoning_effort through every layer. Explicit ``None`` is also
        normalized to the provider's generation defaults so that downstream
        ``_build_kwargs`` never sees ``None`` for ``max_tokens`` / ``temperature``
        (which would crash ``max(1, max_tokens)``).
        """
        if max_tokens is self._SENTINEL or max_tokens is None:
            max_tokens = self.generation.max_tokens
        if temperature is self._SENTINEL or temperature is None:
            temperature = self.generation.temperature
        reasoning_effort = self._resolve_reasoning_effort(reasoning_effort, model, caller)

        kw: dict[str, Any] = dict(
            messages=messages, tools=tools, model=model,
            max_tokens=max_tokens, temperature=temperature,
            reasoning_effort=reasoning_effort, tool_choice=tool_choice,
        )
        if response_schema is not None:
            kw["response_schema"] = response_schema
        return await self._run_with_retry(
            self._safe_chat,
            kw,
            messages,
            retry_mode=retry_mode,
            on_retry_wait=on_retry_wait,
            caller=caller,
        )

    @classmethod
    def _extract_retry_after(cls, content: str | None) -> float | None:
        text = (content or "").lower()
        patterns = (
            r"retry after\s+(\d+(?:\.\d+)?)\s*(ms|milliseconds|s|sec|secs|seconds|m|min|minutes)?",
            r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|milliseconds|s|sec|secs|seconds|m|min|minutes)",
            r"wait\s+(\d+(?:\.\d+)?)\s*(ms|milliseconds|s|sec|secs|seconds|m|min|minutes)\s*before retry",
            r"retry[_-]?after[\"'\s:=]+(\d+(?:\.\d+)?)",
        )
        for idx, pattern in enumerate(patterns):
            match = re.search(pattern, text)
            if not match:
                continue
            value = float(match.group(1))
            unit = match.group(2) if idx < 3 else "s"
            return cls._to_retry_seconds(value, unit)
        return None

    @classmethod
    def _to_retry_seconds(cls, value: float, unit: str | None = None) -> float:
        normalized_unit = (unit or "s").lower()
        if normalized_unit in {"ms", "milliseconds"}:
            return max(0.1, value / 1000.0)
        if normalized_unit in {"m", "min", "minutes"}:
            return max(0.1, value * 60.0)
        return max(0.1, value)

    @classmethod
    def _extract_retry_after_from_headers(cls, headers: Any) -> float | None:
        if not headers:
            return None

        def _header_value(name: str) -> Any:
            if hasattr(headers, "get"):
                value = headers.get(name) or headers.get(name.title())
                if value is not None:
                    return value
            if isinstance(headers, dict):
                for key, value in headers.items():
                    if isinstance(key, str) and key.lower() == name.lower():
                        return value
            return None

        try:
            retry_ms = _header_value("retry-after-ms")
            if retry_ms is not None:
                value = float(retry_ms) / 1000.0
                if value > 0:
                    return value
        except (TypeError, ValueError):
            pass

        retry_after = _header_value("retry-after")
        if retry_after is None:
            return None
        retry_after_text = str(retry_after).strip()
        if not retry_after_text:
            return None
        if re.fullmatch(r"\d+(?:\.\d+)?", retry_after_text):
            return cls._to_retry_seconds(float(retry_after_text), "s")
        try:
            retry_at = parsedate_to_datetime(retry_after_text)
        except Exception:
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        remaining = (retry_at - datetime.now(retry_at.tzinfo)).total_seconds()
        return max(0.1, remaining)

    @classmethod
    def _extract_retry_after_from_response(cls, response: LLMResponse) -> float | None:
        if response.error_retry_after_s is not None and response.error_retry_after_s > 0:
            return response.error_retry_after_s
        if response.retry_after is not None and response.retry_after > 0:
            return response.retry_after
        return cls._extract_retry_after(response.content)

    async def _sleep_with_heartbeat(
        self,
        delay: float,
        *,
        attempt: int,
        persistent: bool,
        on_retry_wait: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        remaining = max(0.0, delay)
        while remaining > 0:
            if on_retry_wait:
                kind = "persistent retry" if persistent else "retry"
                await on_retry_wait(
                    f"Model request failed, {kind} in {max(1, int(round(remaining)))}s "
                    f"(attempt {attempt})."
                )
            chunk = min(remaining, self._RETRY_HEARTBEAT_CHUNK)
            await asyncio.sleep(chunk)
            remaining -= chunk

    async def _run_with_retry(
        self,
        call: Callable[..., Awaitable[LLMResponse]],
        kw: dict[str, Any],
        original_messages: list[dict[str, Any]],
        *,
        retry_mode: str,
        on_retry_wait: Callable[[str], Awaitable[None]] | None,
        caller: str = "unknown",
    ) -> LLMResponse:
        attempt = 0
        delays = list(self._CHAT_RETRY_DELAYS)
        persistent = retry_mode == "persistent"
        last_response: LLMResponse | None = None
        last_error_key: str | None = None
        identical_error_count = 0
        outage_waited = 0.0
        attempts_log: list[dict[str, Any]] = []

        def _finish(resp: LLMResponse) -> LLMResponse:
            # 把累积的重试链挂到最终返回的响应上（异常绝不外抛，保护主链路）。
            # 每次重试都是一次真实计费请求。只返回最后一次的 usage 会让
            # max_total_tokens 预算保护失真——实测一次 run 里 27 次重试的
            # token 一个都没算进去，而预算是 runner 循环首判的硬终止条件。
            try:
                totals: dict[str, int] = {}
                for item in attempts_log:
                    for key, value in (item.get("usage") or {}).items():
                        if isinstance(value, int) and not isinstance(value, bool):
                            totals[key] = totals.get(key, 0) + value
                if totals and totals != dict(resp.usage or {}):
                    resp.usage = totals
            except Exception:  # noqa: BLE001 - 计费汇总失败不阻断主链路
                pass
            try:
                resp.attempts = list(attempts_log)
            except Exception:  # noqa: BLE001 - 遥测旁路，失败不影响主流程
                pass
            return resp

        def _record_attempt(resp: LLMResponse, number: int, duration_ms: int | None = None) -> None:
            try:
                attempts_log.append({
                    "attempt": number,
                    "caller": caller,
                    "usage": dict(resp.usage or {}),
                    "finish_reason": resp.finish_reason,
                    "error_kind": resp.error_kind,
                    "error_status_code": resp.error_status_code,
                    "content_head": (
                        (resp.content or "")[:200]
                        if resp.finish_reason == "error" else None
                    ),
                    "retry_after": self._extract_retry_after_from_response(resp),
                    "routing_affinity": self.routing_affinity_tag,
                    "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                })
            except Exception:  # noqa: BLE001 - 遥测旁路
                pass
            try:
                # 只做非阻塞入队；未显式挂载时回退到当前会话台账，旁路 provider 无需逐处接线。
                monitor = getattr(self, "usage_monitor", None) or active_recorder()
                if monitor is not None:
                    monitor.record(
                        caller=caller, model=kw.get("model") or self.get_default_model(),
                        attempt=number, finish_reason=resp.finish_reason,
                        usage=resp.usage, duration_ms=duration_ms,
                        error_kind=resp.error_kind,
                        error_status_code=resp.error_status_code,
                    )
            except Exception:  # noqa: BLE001 - 监控绝不改变 provider 结果
                pass

        async def _call_and_record(
            call_kw: dict[str, Any], number: int,
            validation_messages: list[dict[str, Any]] | None,
        ) -> LLMResponse:
            """发起一次真实请求并记录耗时；异常与取消照常上抛，只额外记一条失败尝试。"""
            started = time.monotonic()
            try:
                response = await call(**call_kw)
            except asyncio.CancelledError:
                _record_attempt(
                    LLMResponse(content=None, finish_reason="cancelled",
                                error_kind="cancelled"), number,
                    int((time.monotonic() - started) * 1000),
                )
                raise
            except Exception as exc:
                _record_attempt(
                    LLMResponse(content=None, finish_reason="error",
                                error_kind=type(exc).__name__), number,
                    int((time.monotonic() - started) * 1000),
                )
                raise
            duration_ms = int((time.monotonic() - started) * 1000)
            if validation_messages is not None:
                try:
                    response = self._validate_response_protocol(
                        response, validation_messages,
                        reasoning_effort=call_kw.get("reasoning_effort"),
                    )
                except Exception as exc:
                    _record_attempt(
                        LLMResponse(content=None, finish_reason="error",
                                    error_kind=type(exc).__name__), number, duration_ms,
                    )
                    raise
            _record_attempt(response, number, duration_ms)
            return response

        while True:
            attempt += 1
            # Streaming delivery is transactional at the retry boundary.  A
            # failed attempt may already have emitted partial text; forwarding
            # it immediately would make the next attempt duplicate or diverge
            # in the terminal.  Buffer one attempt and publish only after the
            # response has passed protocol validation.
            external_delta = kw.get("on_content_delta")
            pending_deltas: list[str] = []
            call_kw = kw
            if callable(external_delta):
                async def _collect_delta(delta: str) -> None:
                    if delta:
                        pending_deltas.append(delta)

                call_kw = {**kw, "on_content_delta": _collect_delta}

            response = await _call_and_record(call_kw, attempt, list(kw.get("messages") or []))
            if retry_mode == "single" and response.finish_reason == "error":
                return _finish(response)
            if response.finish_reason != "error":
                if callable(external_delta):
                    for delta in pending_deltas:
                        await external_delta(delta)
                return _finish(response)
            if self.is_quota_exhausted(response):
                # Do not retry even the image-stripping fallback: it cannot
                # restore quota and would damage a resumable request's context.
                return _finish(response)
            last_response = response
            # 网关每次报错都附不同的 request id；不去掉它，「连续相同错误」永远计不满，
            # persistent 模式会无限重试下去。
            error_key = re.sub(
                r"request id:\s*[0-9a-z]+", "request id",
                (response.content or "").strip().lower(),
            ) or None
            if error_key and error_key == last_error_key:
                identical_error_count += 1
            else:
                last_error_key = error_key
                identical_error_count = 1 if error_key else 0

            if not self._is_transient_response(response):
                stripped = self._strip_image_content(original_messages)
                if stripped is not None and stripped != kw["messages"]:
                    logger.warning(
                        "Non-transient LLM error with image content, retrying without images"
                    )
                    retry_kw = dict(kw)
                    retry_kw["messages"] = stripped
                    fallback_deltas: list[str] = []
                    if callable(external_delta):
                        async def _collect_fallback_delta(delta: str) -> None:
                            if delta:
                                fallback_deltas.append(delta)

                        retry_kw["on_content_delta"] = _collect_fallback_delta
                    attempt += 1
                    result = await _call_and_record(retry_kw, attempt, list(stripped))
                    # Permanently strip images from the original messages so
                    # subsequent iterations do not repeat the error-retry cycle.
                    if result.finish_reason != "error":
                        self._strip_image_content_inplace(original_messages)
                        if callable(external_delta):
                            for delta in fallback_deltas:
                                await external_delta(delta)
                    return _finish(result)
                return _finish(response)

            # A local endpoint that refuses is a server not running (evolution.llm at localhost:8080
            # in the user's config), not an outage: fail as before instead of holding the run 30 min.
            remote = urlparse(getattr(self, "api_base", None) or "").hostname not in {"localhost", "127.0.0.1", "::1"}
            # A 429 reaching here is transient (quota 429s returned above); learn4 lost two runs to a
            # 12-second burst after 7s of retries. Jitter so parallel runs do not retry in lockstep.
            rate_limited = response.error_status_code == 429
            if (response.error_kind == "connection" or rate_limited) and remote \
                    and outage_waited < self._OUTAGE_WAIT_SECONDS:
                delay = min(60, 2 ** min(attempt, 6))
                if rate_limited:
                    delay = self._extract_retry_after_from_response(response) or delay + random.uniform(0, delay / 2)
                logger.warning("LLM {}（第 {} 次），{}s 后重试；最多等 {} 分钟（已等 {}s）",
                               "限流" if rate_limited else "连接失败", attempt, int(delay),
                               self._OUTAGE_WAIT_SECONDS // 60, int(outage_waited))
                await self._sleep_with_heartbeat(delay, attempt=attempt, persistent=True,
                                                 on_retry_wait=on_retry_wait)
                outage_waited += delay
                continue

            if persistent and identical_error_count >= self._PERSISTENT_IDENTICAL_ERROR_LIMIT:
                response.retry_exhausted = True
                response.failed_request = getattr(self, "_last_request_body", None)
                logger.warning(
                    "Stopping persistent retry after {} identical transient errors: {}",
                    identical_error_count,
                    (response.content or "")[:120].lower(),
                )
                if on_retry_wait:
                    await on_retry_wait(
                        f"Persistent retry stopped after {identical_error_count} identical errors."
                    )
                return _finish(response)

            if not persistent and attempt > len(delays):
                response.retry_exhausted = True
                response.failed_request = getattr(self, "_last_request_body", None)
                logger.warning(
                    "LLM request failed after {} attempts, giving up: {}",
                    attempt,
                    (response.content or "")[:120].lower(),
                )
                if on_retry_wait:
                    await on_retry_wait(
                        f"Model request failed after {attempt} attempts, giving up."
                    )
                break

            base_delay = delays[min(attempt - 1, len(delays) - 1)]
            delay = self._extract_retry_after_from_response(response) or base_delay
            error_text = (response.content or "").lower()
            if "concurrency limit" in error_text or "context cancel" in error_text:
                # Concurrent replay calls often fail together. Identical waits make every
                # request retry together and recreate the same burst, so spread only this
                # capacity-related failure class without changing ordinary retry timing.
                delay += random.uniform(0.05, min(max(delay * 0.5, 0.05), 2.0))
            if persistent:
                delay = min(delay, self._PERSISTENT_MAX_DELAY)
            if (response.error_status_code or 0) >= 500:
                old_tag = self.routing_affinity_tag
                if self.rotate_routing_affinity():
                    # 今天 9 次 500 都是同一会话持续失败、其他会话同时正常；若网关按
                    # 会话亲和值固定后端，原样重试总落在同一处。换值让重试有机会改投，
                    # 前后标签写进日志与重试记录，下次出现时可直接核对是否有效。
                    logger.warning(
                        "HTTP {} 后更换会话亲和值再重试：{} -> {}",
                        response.error_status_code, old_tag, self.routing_affinity_tag,
                    )

            logger.warning(
                "LLM transient error (attempt {}{}), retrying in {}s: {}",
                attempt,
                "+" if persistent and attempt > len(delays) else f"/{len(delays)}",
                int(round(delay)),
                (response.content or "")[:120].lower(),
            )
            await self._sleep_with_heartbeat(
                delay,
                attempt=attempt,
                persistent=persistent,
                on_retry_wait=on_retry_wait,
            )

        return _finish(last_response if last_response is not None else await call(**kw))

    @abstractmethod
    def get_default_model(self) -> str:
        """Get the default model for this provider."""
        pass
