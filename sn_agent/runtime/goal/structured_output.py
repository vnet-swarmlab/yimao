"""Reliable, auditable JSON responses for Goal-side model calls."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Generic, Mapping, Sequence, TypeVar

import json_repair
from pydantic import BaseModel, ValidationError

from sn_agent.runtime.goal.live_thinking import LiveGoalThinking
from sn_agent.runtime.trace import utc_now_iso
from sn_agent.utils.redaction import redact_tree

ModelT = TypeVar("ModelT", bound=BaseModel)
ValueT = TypeVar("ValueT")


@dataclass(frozen=True, slots=True)
class StructuredAttempt:
    """One transport + parse + validation attempt."""

    attempt: int
    finish_reason: str
    raw_response: str
    parse_method: str | None
    error: str | None
    request_mode: str = "normal"
    usage: Mapping[str, int] = field(default_factory=dict)
    thinking_blocks_count: int = 0
    reasoning_content_chars: int = 0


@dataclass(frozen=True, slots=True)
class StructuredResult(Generic[ValueT]):
    value: ValueT
    raw_response: str
    attempts: tuple[StructuredAttempt, ...]


class StructuredOutputError(ValueError):
    """All JSON generation/repair attempts failed without changing world state."""

    def __init__(self, schema_name: str, attempts: Sequence[StructuredAttempt]) -> None:
        self.schema_name = schema_name
        self.attempts = tuple(attempts)
        last = self.attempts[-1] if self.attempts else None
        detail = last.error if last is not None else "no model response"
        finish_reason = last.finish_reason if last is not None else "unknown"
        super().__init__(
            f"{schema_name} remained invalid after {len(self.attempts)} attempts: "
            f"{detail} (finish_reason={finish_reason!r})"
        )


def _balanced_objects(text: str) -> list[str]:
    """Extract complete JSON object candidates while respecting quoted braces."""
    candidates: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if start is None:
            if char == "{":
                start, depth, in_string, escaped = index, 1, False, False
            continue
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidates.append(text[start:index + 1])
                start = None
    # json-repair can safely repair a truncated object only when one actually
    # started; prose without an object must go through a model repair attempt.
    if start is not None:
        candidates.append(text[start:])
    return candidates


def extract_json_object(text: str) -> tuple[dict[str, Any], str]:
    """Parse a JSON object from plain/fenced/prose output, then repair syntax locally."""
    candidates = _balanced_objects(str(text or ""))
    if not candidates:
        raise ValueError("response contains no JSON object")
    errors: list[str] = []
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value, "json"
            errors.append("JSON value is not an object")
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            errors.append(str(exc))
        try:
            value = json_repair.loads(candidate)
            if isinstance(value, dict):
                return value, "json_repair"
            errors.append("repaired JSON value is not an object")
        except Exception as exc:  # noqa: BLE001 - repair failure becomes retry context
            errors.append(str(exc))
    raise ValueError(errors[-1] if errors else "response contains no valid JSON object")


def _append_audit(path: Path | None, record: Mapping[str, Any]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(redact_tree(dict(record)), ensure_ascii=False) + "\n")
    except OSError:
        # Audit must never become a new reason for Goal execution to fail.
        return


def _repair_messages(
    original: Sequence[Mapping[str, Any]],
    *,
    raw_response: str,
    error: str,
    schema: type[BaseModel],
    attempt: int,
) -> list[dict[str, Any]]:
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
    previous = raw_response[-12000:] if raw_response.strip() else "（空响应）"
    mode = "修复上一次输出" if attempt == 2 else "根据最初任务重新生成"
    repair = (
        f"上一次结构化输出未通过校验。请{mode}。\n"
        f"校验错误：{error}\n"
        f"必须满足的 JSON Schema：{schema_json}\n"
        "只输出一个 JSON 对象，不要 Markdown、解释或前后缀。\n"
        f"<invalid_output>\n{previous}\n</invalid_output>"
    )
    return [dict(message) for message in original] + [{"role": "user", "content": repair}]


def _blank_length_recovery_messages(
    compact: Sequence[Mapping[str, Any]],
    *,
    attempt: int,
) -> list[dict[str, Any]]:
    """Retry an upstream empty max-token response without pretending JSON existed."""
    return [dict(message) for message in compact] + [{
        "role": "user",
        "content": (
            "上一次请求在输出额度耗尽时没有返回任何可见文本；这不是可修复的 JSON。"
            f"这是第 {attempt} 次生成请求。请跳过内部长篇分析，立即输出一个简短、完整、"
            "符合 Schema 的 JSON 对象。JSON 之外不要输出任何内容。"
        ),
    }]


def _with_schema_contract(
    messages: Sequence[Mapping[str, Any]],
    schema: type[BaseModel],
) -> list[dict[str, Any]]:
    """Attach the machine-readable contract to the first attempt as well as repairs."""
    contract = (
        "\n\n结构化输出契约：最终响应必须是且只能是一个符合以下 JSON Schema 的对象：\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
    )
    result = [dict(message) for message in messages]
    for message in result:
        if message.get("role") == "system" and isinstance(message.get("content"), str):
            message["content"] += contract
            return result
    return [{"role": "system", "content": contract.strip()}, *result]


def _is_context_overflow_error(finish_reason: str, raw: str) -> bool:
    if finish_reason != "error":
        return False
    lower = (raw or "").lower()
    if "maximum context length" in lower:
        return True
    if "context length" in lower and ("exceed" in lower or "limit" in lower or "reduce" in lower):
        return True
    if "input tokens" in lower and "exceed" in lower:
        return True
    if "prompt is too long" in lower or "too many tokens" in lower:
        return True
    return False


async def request_structured_json(
    provider: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    schema: type[ModelT],
    schema_name: str,
    call_kwargs: Mapping[str, Any],
    validator: Callable[[ModelT], ValueT] | None = None,
    max_attempts: int = 3,
    blank_length_messages: Sequence[Mapping[str, Any]] | None = None,
    blank_length_call_kwargs: Mapping[str, Any] | None = None,
    audit_path: Path | None = None,
    audit_context: Mapping[str, Any] | None = None,
) -> StructuredResult[ModelT | ValueT]:
    """Request one typed JSON object, locally repair it, then retry invalid output."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    original = _with_schema_contract(messages, schema)
    compact = _with_schema_contract(blank_length_messages, schema) if blank_length_messages else original
    current = original
    repair_base = original
    active_call_kwargs = dict(call_kwargs)
    request_mode = "normal"
    attempts: list[StructuredAttempt] = []
    last_raw = ""
    last_error = "response contains no JSON object"
    context = dict(audit_context or {})

    for attempt_number in range(1, max_attempts + 1):
        # Foreground handoff/consult and user-input requests expose a live preview.
        # Periodic background observations do not collect preview deltas.
        show_thinking = context.get("phase") in {
            "fast_reflection",
            "reflection", "reflection_after_evidence_lookup",
            "consultation", "consultation_after_evidence_lookup",
            "initial_planning", "ask_user_reply",
        }
        trace = (
            LiveGoalThinking(audit_path.parent, context, attempt=attempt_number)
            if audit_path and show_thinking else None
        )
        stream_kwargs = dict(active_call_kwargs)
        if trace is not None:
            # Older/custom providers may support only the final response. Do
            # not turn an optional dashboard preview into a protocol failure.
            try:
                parameters = inspect.signature(provider.chat_stream_with_retry).parameters
            except (TypeError, ValueError):
                parameters = {}
            accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
            for name, preview in (("on_reasoning_delta", trace.on_reasoning),
                                  ("on_content_delta", trace.on_content),
                                  ("on_retry_wait", trace.on_retry)):
                if accepts_kwargs or name in parameters:
                    original_callback = stream_kwargs.get(name)
                    async def notify(value, preview=preview, original_callback=original_callback):
                        await preview(value)
                        if original_callback is not None:
                            await original_callback(value)
                    stream_kwargs[name] = notify
        try:
            response = await provider.chat_stream_with_retry(current, **stream_kwargs)
        finally:
            if trace is not None:
                trace.close()
        raw = str(getattr(response, "content", "") or "")
        finish_reason = str(getattr(response, "finish_reason", "stop") or "stop")
        usage = {
            str(key): int(value)
            for key, value in dict(getattr(response, "usage", {}) or {}).items()
            if isinstance(value, (int, float))
        }
        thinking_blocks = getattr(response, "thinking_blocks", None) or []
        reasoning_content = str(getattr(response, "reasoning_content", "") or "")
        parse_method: str | None = None
        error: str | None = None
        value: ModelT | ValueT | None = None
        try:
            payload, parse_method = extract_json_object(raw)
            parsed = schema.model_validate(payload)
            value = validator(parsed) if validator is not None else parsed
        except (ValueError, TypeError, ValidationError) as exc:
            error = str(exc)

        attempt = StructuredAttempt(
            attempt_number,
            finish_reason,
            raw,
            parse_method,
            error,
            request_mode=request_mode,
            usage=usage,
            thinking_blocks_count=len(thinking_blocks),
            reasoning_content_chars=len(reasoning_content),
        )
        attempts.append(attempt)
        _append_audit(audit_path, {
            **context,
            "schema": schema_name,
            "attempt": attempt_number,
            "finish_reason": finish_reason,
            "raw_response": raw,
            "content_chars": len(raw),
            "parse_method": parse_method,
            "error": error,
            "request_mode": request_mode,
            "requested_max_tokens": active_call_kwargs.get("max_tokens"),
            "usage": usage,
            "thinking_blocks_count": len(thinking_blocks),
            "reasoning_content_chars": len(reasoning_content),
            "success": error is None,
            "timestamp": utc_now_iso(),
        })
        if error is None:
            return StructuredResult(value=value, raw_response=raw, attempts=tuple(attempts))
        last_raw, last_error = raw, error
        if finish_reason == "length" and not raw.strip():
            request_mode = "blank_length_recovery"
            repair_base = compact
            active_call_kwargs = {
                **dict(call_kwargs),
                **dict(blank_length_call_kwargs or {}),
            }
            current = _blank_length_recovery_messages(
                compact,
                attempt=attempt_number + 1,
            )
        elif (
            _is_context_overflow_error(finish_reason, raw)
            and blank_length_messages is not None
            and request_mode != "context_overflow_recovery"
        ):
            request_mode = "context_overflow_recovery"
            repair_base = compact
            active_call_kwargs = dict(call_kwargs)
            current = compact
        else:
            current = _repair_messages(
                repair_base,
                raw_response=last_raw,
                error=last_error,
                schema=schema,
                attempt=attempt_number + 1,
            )

    raise StructuredOutputError(schema_name, attempts)
