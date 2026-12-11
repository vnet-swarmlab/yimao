"""Utility functions for sn_agent."""

import base64
import json
import re
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import tiktoken
from loguru import logger


def strip_think(text: str) -> str:
    """Remove thinking blocks and any unclosed trailing tag."""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text)
    text = re.sub(r"^\s*<think>[\s\S]*$", "", text)
    # Gemma 4 and similar models use <thought>...</thought> blocks
    text = re.sub(r"<thought>[\s\S]*?</thought>", "", text)
    text = re.sub(r"^\s*<thought>[\s\S]*$", "", text)
    return text.strip()


def detect_image_mime(data: bytes) -> str | None:
    """Detect image MIME type from magic bytes, ignoring file extension."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def build_image_content_blocks(raw: bytes, mime: str, path: str, label: str) -> list[dict[str, Any]]:
    """Build native image blocks plus a short text label."""
    b64 = base64.b64encode(raw).decode()
    return [
        {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
            "_meta": {"path": path},
        },
        {"type": "text", "text": label},
    ]


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists, return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp() -> str:
    """Current ISO timestamp."""
    return datetime.now().isoformat()


def current_time_str(timezone: str | None = None) -> str:
    """Return the current time string."""
    from zoneinfo import ZoneInfo

    try:
        tz = ZoneInfo(timezone) if timezone else None
    except (KeyError, Exception):
        tz = None

    now = datetime.now(tz=tz) if tz else datetime.now().astimezone()
    offset = now.strftime("%z")
    offset_fmt = f"{offset[:3]}:{offset[3:]}" if len(offset) == 5 else offset
    tz_name = timezone or (time.strftime("%Z") or "UTC")
    return f"{now.strftime('%Y-%m-%d %H:%M (%A)')} ({tz_name}, UTC{offset_fmt})"


_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*]')
_TOOL_RESULT_PREVIEW_CHARS = 1200
_TOOL_RESULTS_DIR = ".sn_agent/tool-results"

# ---- 工具结果游程折叠（上下文优化①）----
# 逐步回显型交互环境的工具结果里可能有大量整行重复。折叠成
# ``行 ×N`` 后信息不丢，模型也更容易识别重复失败。
# 过短的行（提示符 ">"、分隔线）折叠收益低且易误伤。按「折叠后是否更短」判断更准，
# 这里只做下限兜底：4 字符足以放过 ">" ">>" "---" 之类，又不误伤中文短句。
_RUNLENGTH_MIN_LINE_CHARS = 4
_RUNLENGTH_MIN_REPEATS = 3      # 重复达到此次数才折叠，偶发两次保持原样


_SUMMARY_HEAD_CHARS = 300    # 无结构长文本的兜底：保留开头这么多字符
_SUMMARY_HEAD_LINES = 2      # 保留开头：命令/上下文锚点
_SUMMARY_TAIL_LINES = 3      # 保留结尾：最终状态与退出码
_SUMMARY_METRIC_RE = re.compile(r"([A-Za-z一-鿿]{2,12})[:：=\s]{1,3}(-?\d{1,9})")
_SUMMARY_ERROR_RE = re.compile(
    r"(?i)(error|failed|failure|traceback|exception|不能|无法|没有|不对|错误)"
)


def summarize_tool_result(text: str, *, name: str = "tool") -> str:
    """把一条旧工具结果压成**结构化摘要**（替代整条丢弃）。

    旧实现把过期结果换成 ``[result omitted]``，信息归零——模型再也看不到
    「那一步做了什么、结果如何」。这里在同等甚至更小的体量下保留可决策事实：
    首尾原文锚点、数值指标的首→末变化、失败信号计数。
    """
    if not text:
        return text
    lines = [line for line in text.splitlines() if line.strip()]
    # 本就很短的结果没有压缩空间，原样返回（摘要前缀会让它变长）
    if not lines or len(text) <= _SUMMARY_HEAD_CHARS:
        return text

    parts: list[str] = []
    head = lines[:_SUMMARY_HEAD_LINES]
    tail = lines[-_SUMMARY_TAIL_LINES:] if len(lines) > _SUMMARY_HEAD_LINES else []

    # 数值指标的变化轨迹（score/经验/金钱…）：只留首值与末值，中间省略
    metrics: dict[str, list[str]] = {}
    for line in lines:
        for key, value in _SUMMARY_METRIC_RE.findall(line):
            metrics.setdefault(key.lower(), []).append(value)
    moved = [
        f"{key} {values[0]}→{values[-1]}"
        for key, values in metrics.items()
        if len(values) >= 2 and values[0] != values[-1]
    ][:4]

    errors = sum(1 for line in lines if _SUMMARY_ERROR_RE.search(line))

    parts.append(f"[{name} 结果摘要 · 原 {len(lines)} 行]")
    parts.extend(head)
    if moved:
        parts.append("· 指标变化: " + "; ".join(moved))
    if errors:
        parts.append(f"· 含失败/错误信号 {errors} 处")
    if tail:
        parts.append("…")
        parts.extend(tail)
    summary = "\n".join(parts)
    if len(summary) < len(text):
        return summary
    # 少数病态形态（单行超长、无结构可抽）摘要不会更短：退回「头部保留 + 标注省略」，
    # 仍比整条丢弃保留更多信息。
    head_text = text[:_SUMMARY_HEAD_CHARS]
    return f"[{name} 结果摘要 · 原 {len(text)} 字符，保留开头]\n{head_text}…"


def collapse_repeated_lines(text: str, *, min_repeats: int = _RUNLENGTH_MIN_REPEATS) -> str:
    """折叠块内重复行：首现保留全文，重复出现折叠为占位计数（保序、可还原语义）。

    - **连续**重复直接压成 ``行  ×N``；
    - **非连续**重复（真实轨迹的常态：同一失败提示被别的输出隔开）首现保留原文，
      之后每次出现替换为 ``↺ 同上第N行`` 短占位，末尾补一行总计。
    模型仍能看出「这个动作反复失败、共 59 次」及其分布位置，信息不丢；
    省下的是同一句话被逐字重复几十遍的 token。
    """
    if not text:
        return text
    lines = text.splitlines()
    if len(lines) < min_repeats:
        return text

    counts: dict[str, int] = {}
    for line in lines:
        if len(line.strip()) >= _RUNLENGTH_MIN_LINE_CHARS:
            counts[line] = counts.get(line, 0) + 1
    frequent = {line for line, n in counts.items() if n >= min_repeats}
    if not frequent:
        return text

    out: list[str] = []
    first_line_no: dict[str, int] = {}
    seen: dict[str, int] = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        run = 1
        while index + run < len(lines) and lines[index + run] == line:
            run += 1
        if line in frequent:
            if line not in first_line_no:
                first_line_no[line] = len(out) + 1
                out.append(f"{line}  ×{run}" if run > 1 else line)
            else:
                # 重复出现只留短引用；相邻的多条引用在下面合并成一段，避免
                # 「↺ 同上第N行」自身刷屏（真实轨迹里这类引用可占数百行）。
                ref = f"↺{first_line_no[line]}"
                out.append(f"{ref}×{run}" if run > 1 else ref)
            seen[line] = seen.get(line, 0) + run
        else:
            out.extend(lines[index:index + run])
        index += run

    # 合并连续的引用行：``↺12`` ``↺15`` ``↺12`` → ``↺ 12,15,12``。
    # 合并会改变行号，故同步重算首现行号映射，保证 ↺N 与 [重复行统计] 指向正确。
    merged: list[str] = []
    buffer: list[str] = []
    old_to_new: dict[int, int] = {}

    def _flush() -> None:
        if buffer:
            merged.append("↺ " + ",".join(item[1:] for item in buffer))
            buffer.clear()

    for old_no, item in enumerate(out, 1):
        if item.startswith("↺"):
            buffer.append(item)
        else:
            _flush()
            merged.append(item)
            old_to_new[old_no] = len(merged)
    _flush()

    if old_to_new:
        remap = {str(old): str(new) for old, new in old_to_new.items()}
        merged = [
            re.sub(r"(?<=↺ )([\d,]+)",
                   lambda m: ",".join(remap.get(x, x) for x in m.group(1).split(",")),
                   item)
            if item.startswith("↺ ") else item
            for item in merged
        ]
        first_line_no = {
            line: old_to_new.get(no, no) for line, no in first_line_no.items()
        }
    out = merged

    repeated = {line: n for line, n in seen.items() if n > 1}
    if repeated:
        summary = "、".join(
            f"第{first_line_no[line]}行×{n}" for line, n in
            sorted(repeated.items(), key=lambda kv: -kv[1])[:6]
        )
        out.append(f"[重复行统计] {summary}")
    return "\n".join(out)
_TOOL_RESULT_RETENTION_SECS = 7 * 24 * 60 * 60
_TOOL_RESULT_MAX_BUCKETS = 32

def safe_filename(name: str) -> str:
    """Replace unsafe path characters with underscores."""
    return _UNSAFE_CHARS.sub("_", name).strip()


def image_placeholder_text(path: str | None, *, empty: str = "[image]") -> str:
    """Build an image placeholder string."""
    return f"[image: {path}]" if path else empty


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate text with a stable suffix."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... (truncated)"


def find_legal_message_start(messages: list[dict[str, Any]]) -> int:
    """Find the first index whose tool results have matching assistant calls."""
    declared: set[str] = set()
    start = 0
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict) and tc.get("id"):
                    declared.add(str(tc["id"]))
        elif role == "tool":
            tid = msg.get("tool_call_id")
            if tid and str(tid) not in declared:
                start = i + 1
                declared.clear()
                for prev in messages[start : i + 1]:
                    if prev.get("role") == "assistant":
                        for tc in prev.get("tool_calls") or []:
                            if isinstance(tc, dict) and tc.get("id"):
                                declared.add(str(tc["id"]))
    return start


def stringify_text_blocks(content: list[dict[str, Any]]) -> str | None:
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            return None
        if block.get("type") != "text":
            return None
        text = block.get("text")
        if not isinstance(text, str):
            return None
        parts.append(text)
    return "\n".join(parts)


def _render_tool_result_reference(
    filepath: Path,
    *,
    original_size: int,
    preview: str,
    truncated_preview: bool,
) -> str:
    result = (
        f"[tool output persisted]\n"
        f"Full output saved to: {filepath}\n"
        f"Original size: {original_size} chars\n"
        f"Preview:\n{preview}"
    )
    if truncated_preview:
        result += "\n...\n(Read the saved file if you need the full output.)"
    return result


def _bucket_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _cleanup_tool_result_buckets(root: Path, current_bucket: Path) -> None:
    siblings = [path for path in root.iterdir() if path.is_dir() and path != current_bucket]
    cutoff = time.time() - _TOOL_RESULT_RETENTION_SECS
    for path in siblings:
        if _bucket_mtime(path) < cutoff:
            shutil.rmtree(path, ignore_errors=True)
    keep = max(_TOOL_RESULT_MAX_BUCKETS - 1, 0)
    siblings = [path for path in siblings if path.exists()]
    if len(siblings) <= keep:
        return
    siblings.sort(key=_bucket_mtime, reverse=True)
    for path in siblings[keep:]:
        shutil.rmtree(path, ignore_errors=True)


def _write_text_atomic(path: Path, content: str) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def maybe_persist_tool_result(
    workspace: Path | None,
    session_key: str | None,
    tool_call_id: str,
    content: Any,
    *,
    max_chars: int,
) -> Any:
    """Persist oversized tool output and replace it with a stable reference string."""
    if workspace is None or max_chars <= 0:
        return content

    text_payload: str | None = None
    suffix = "txt"
    if isinstance(content, str):
        text_payload = content
    elif isinstance(content, list):
        text_payload = stringify_text_blocks(content)
        if text_payload is None:
            return content
        suffix = "json"
    else:
        return content

    # 游程折叠（上下文优化①）：先压掉连续重复行再判长度。折叠是无损的
    # （首现文本与行序保留），所以能同时降低「进 prompt 的体量」与「触发落盘的概率」。
    collapsed = collapse_repeated_lines(text_payload)
    if collapsed != text_payload and isinstance(content, str):
        content = collapsed
        text_payload = collapsed

    if len(text_payload) <= max_chars:
        return content

    root = ensure_dir(workspace / _TOOL_RESULTS_DIR)
    bucket = ensure_dir(root / safe_filename(session_key or "default"))
    try:
        _cleanup_tool_result_buckets(root, bucket)
    except Exception as exc:
        logger.warning("Failed to clean stale tool result buckets in {}: {}", root, exc)
    path = bucket / f"{safe_filename(tool_call_id)}.{suffix}"
    if not path.exists():
        if suffix == "json" and isinstance(content, list):
            _write_text_atomic(path, json.dumps(content, ensure_ascii=False, indent=2))
        else:
            _write_text_atomic(path, text_payload)

    preview = text_payload[:_TOOL_RESULT_PREVIEW_CHARS]
    return _render_tool_result_reference(
        path,
        original_size=len(text_payload),
        preview=preview,
        truncated_preview=len(text_payload) > _TOOL_RESULT_PREVIEW_CHARS,
    )


def split_message(content: str, max_len: int = 2000) -> list[str]:
    """
    Split content into chunks within max_len, preferring line breaks.

    Args:
        content: The text content to split.
        max_len: Maximum length per chunk (default 2000 for Discord compatibility).

    Returns:
        List of message chunks, each within max_len.
    """
    if not content:
        return []
    if len(content) <= max_len:
        return [content]
    chunks: list[str] = []
    while content:
        if len(content) <= max_len:
            chunks.append(content)
            break
        cut = content[:max_len]
        # Try to break at newline first, then space, then hard break
        pos = cut.rfind('\n')
        if pos <= 0:
            pos = cut.rfind(' ')
        if pos <= 0:
            pos = max_len
        chunks.append(content[:pos])
        content = content[pos:].lstrip()
    return chunks


def build_assistant_message(
    content: str | None,
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning_content: str | None = None,
    thinking_blocks: list[dict] | None = None,
    provider_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a provider-safe assistant message with optional reasoning fields."""
    msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    if reasoning_content is not None or thinking_blocks:
        msg["reasoning_content"] = reasoning_content if reasoning_content is not None else ""
    if thinking_blocks:
        msg["thinking_blocks"] = thinking_blocks
    if provider_state:
        msg["provider_state"] = provider_state
    return msg


def estimate_prompt_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Estimate prompt tokens with tiktoken.

    Counts all fields that providers send to the LLM: content, tool_calls,
    reasoning_content, tool_call_id, name, plus per-message framing overhead.
    """
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        parts: list[str] = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        txt = part.get("text", "")
                        if txt:
                            parts.append(txt)

            tc = msg.get("tool_calls")
            if tc:
                parts.append(json.dumps(tc, ensure_ascii=False))

            rc = msg.get("reasoning_content")
            if isinstance(rc, str) and rc:
                parts.append(rc)

            provider_state = msg.get("provider_state")
            if isinstance(provider_state, dict) and provider_state:
                parts.append(json.dumps(provider_state, ensure_ascii=False, default=str))

            for key in ("name", "tool_call_id"):
                value = msg.get(key)
                if isinstance(value, str) and value:
                    parts.append(value)

        if tools:
            parts.append(json.dumps(tools, ensure_ascii=False))

        per_message_overhead = len(messages) * 4
        return len(enc.encode("\n".join(parts))) + per_message_overhead
    except Exception:
        return 0


def estimate_message_tokens(message: dict[str, Any]) -> int:
    """Estimate prompt tokens contributed by one persisted message."""
    content = message.get("content")
    parts: list[str] = []
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text", "")
                if text:
                    parts.append(text)
            else:
                parts.append(json.dumps(part, ensure_ascii=False))
    elif content is not None:
        parts.append(json.dumps(content, ensure_ascii=False))

    for key in ("name", "tool_call_id"):
        value = message.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
    if message.get("tool_calls"):
        parts.append(json.dumps(message["tool_calls"], ensure_ascii=False))

    rc = message.get("reasoning_content")
    if isinstance(rc, str) and rc:
        parts.append(rc)
    provider_state = message.get("provider_state")
    if isinstance(provider_state, dict) and provider_state:
        parts.append(json.dumps(provider_state, ensure_ascii=False, default=str))

    payload = "\n".join(parts)
    if not payload:
        return 4
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return max(4, len(enc.encode(payload)) + 4)
    except Exception:
        return max(4, len(payload) // 4 + 4)


def estimate_prompt_tokens_chain(
    provider: Any,
    model: str | None,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[int, str]:
    """Estimate prompt tokens via provider counter first, then tiktoken fallback."""
    provider_counter = getattr(provider, "estimate_prompt_tokens", None)
    if callable(provider_counter):
        try:
            tokens, source = provider_counter(messages, tools, model)
            if isinstance(tokens, (int, float)) and tokens > 0:
                return int(tokens), str(source or "provider_counter")
        except Exception:
            pass

    estimated = estimate_prompt_tokens(messages, tools)
    if estimated > 0:
        return int(estimated), "tiktoken"
    return 0, "none"


def sync_workspace_templates(workspace: Path, silent: bool = False) -> list[str]:
    """Sync bundled templates to workspace. Only creates missing files."""
    from importlib.resources import files as pkg_files
    try:
        tpl = pkg_files("sn_agent") / "templates"
    except Exception:
        return []
    if not tpl.is_dir():
        return []

    added: list[str] = []

    def _write(src, dest: Path):
        if dest.exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(src.read_text(encoding="utf-8") if src else "", encoding="utf-8")
        added.append(str(dest.relative_to(workspace)))

    for item in tpl.iterdir():
        if item.name.endswith(".md") and not item.name.startswith("."):
            _write(item, workspace / item.name)
    (workspace / "skills").mkdir(exist_ok=True)

    if added and not silent:
        for name in added:
            print(f"  Created {name}")

    return added
