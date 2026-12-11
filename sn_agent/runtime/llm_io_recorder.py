"""LLM I/O 原始级日志记录器（可读文本、异步落盘、与记忆区隔离）。

设计见 docs/llm_io_logging_design.md（v3）。要点：
- 主产物：人类可读 transcript 风格 `.log`，完整保留与 LLM 的交互内容 + 该步 agent 关键信息。
- messages 增量记录：前缀未变时只记新增条目（prefix 指纹引用），防 O(N²) 历史复读。
- 独立存储：`<data_dir>/llm_io/<session-id>.log`，与记忆/进化消费区 `runs/` 物理隔离，可随时删除。
- 无侵入：后台单线程队列异步写盘；主协程只做一次快照入队；任何异常全部吞掉，绝不外抛。
- 脱敏：落盘副本走 redact_secrets/redact_tree，与 history.jsonl 同纪律。
"""

from __future__ import annotations

import copy
import hashlib
import json
import queue
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from sn_agent.config.paths import get_runtime_subdir
from sn_agent.utils.helpers import ensure_dir
from sn_agent.utils.redaction import redact_secrets, redact_tree

_WIDTH = 80
_SENTINEL = object()


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LLMIORecorder:
    """每 session 一个文件，逐次 LLM 调用追加一"块"。异步、异常隔离。"""

    def __init__(
        self,
        session_id: str,
        *,
        base_dir: Path | None = None,
        max_field_bytes: int = 1_048_576,
        record_tools: str = "ref-after-first",
    ) -> None:
        self.session_id = session_id
        self.max_field_bytes = max(1024, int(max_field_bytes))
        self.record_tools = record_tools
        # 独立子目录，绝不落进 runs/（记忆/进化只扫 runs/）。
        # base_dir 指定时用它（与会话 data_dir 同源）；否则退回实例级运行目录。
        subdir = ensure_dir(base_dir) if base_dir is not None else get_runtime_subdir("llm_io")
        self.path = subdir / f"{session_id}.log"
        self._q: queue.Queue[Any] = queue.Queue()
        self._closed = False
        # 仅后台线程访问，无需锁
        self._seq = 0
        self._last_tools_fp: str | None = None
        # messages 前缀去重状态：上次调用的全量指纹与条数（O(N²)→O(N) 的关键，
        # 实测 654 条消息的会话单文件 445MB，99.5% 是历史复读）
        self._last_msgs_fp: str | None = None
        self._last_msgs_count = 0
        self._thread = threading.Thread(
            target=self._run, name="llm-io-recorder", daemon=True
        )
        self._thread.start()

    # ------------------------------------------------------------------ 入队
    def submit(self, **payload: Any) -> None:
        """主线程调用：快照后立即入队，不阻塞、不抛异常。"""
        if self._closed:
            return
        try:
            # 深拷贝快照：messages 后续会被上下文治理原地改写，避免后台线程读到竞争态。
            snap = copy.deepcopy(payload)
        except Exception:  # noqa: BLE001 - 快照失败则退回浅引用，最坏渲染出错也被吞
            snap = dict(payload)
        try:
            self._q.put_nowait(snap)
        except Exception:  # noqa: BLE001
            pass

    def close(self, timeout: float = 5.0) -> None:
        """flush 队列并 join 后台线程（带超时，避免卡退出）。"""
        if self._closed:
            return
        self._closed = True
        try:
            self._q.put_nowait(_SENTINEL)
        except Exception:  # noqa: BLE001
            return
        try:
            self._thread.join(timeout=timeout)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------- 后台写线程
    def _run(self) -> None:
        while True:
            try:
                item = self._q.get()
            except Exception:  # noqa: BLE001
                break
            if item is _SENTINEL:
                break
            try:
                block = self._format(item)
            except Exception as exc:  # noqa: BLE001 - 渲染失败不影响后续记录
                logger.debug("llm_io 渲染失败: {}", exc)
                continue
            try:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(block)
            except Exception as exc:  # noqa: BLE001 - 写盘失败仅降级日志
                logger.debug("llm_io 写盘失败: {}", exc)

    # ------------------------------------------------------------------ 渲染
    def _clip(self, text: str | None) -> str:
        """按字节上限截断，仅防病态巨块；正常内容完整保留。"""
        if not text:
            return ""
        data = text.encode("utf-8", "replace")
        if len(data) <= self.max_field_bytes:
            return text
        head = data[: self.max_field_bytes].decode("utf-8", "ignore")
        return f"{head}\n…[TRUNCATED {len(data)}→{self.max_field_bytes} bytes]"

    def _red(self, text: str | None) -> str:
        return self._clip(redact_secrets(text) or "")

    @staticmethod
    def _center(label: str) -> str:
        pad = _WIDTH - len(label) - 2
        left = pad // 2
        right = pad - left
        return f"{'─' * left} {label} {'─' * right}"

    @staticmethod
    def _content_to_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for b in content:
                if isinstance(b, dict):
                    t = b.get("type")
                    if t == "text":
                        parts.append(str(b.get("text", "")))
                    elif t in ("image_url", "image"):
                        parts.append("[image]")
                    else:
                        parts.append(json.dumps(b, ensure_ascii=False))
                else:
                    parts.append(str(b))
            return "\n".join(parts)
        return str(content)

    @staticmethod
    def _msgs_fp(messages: list[dict[str, Any]]) -> str:
        """messages 列表指纹；不可序列化时返回 "?"（当次退回全量记录）。"""
        try:
            return hashlib.sha1(json.dumps(
                messages, ensure_ascii=False, sort_keys=True, default=str
            ).encode("utf-8")).hexdigest()[:10]
        except Exception:  # noqa: BLE001
            return "?"

    def _render_messages(self, messages: list[dict[str, Any]]) -> list[str]:
        """messages 增量渲染：前缀未变时只记新增（引用行可完整重建全量）。

        与 tools 指纹同思路：上次调用的 messages 是本次的前缀（正常追加对话）
        时，只渲染新增条目；上下文治理改写历史（前缀指纹不匹配）则全量重记，
        保证任意时刻顺着引用链都能重建完整请求。
        """
        n = len(messages)
        prev_fp, prev_n = self._last_msgs_fp, self._last_msgs_count
        cur_fp = self._msgs_fp(messages)
        start = 0
        header = f"messages (n={n})"
        if (
            prev_fp is not None and prev_fp != "?" and cur_fp != "?"
            and 0 < prev_n <= n
            and self._msgs_fp(messages[:prev_n]) == prev_fp
        ):
            start = prev_n
            header = (f"messages: prefix sha1:{prev_fp} (n={prev_n}, 未变) "
                      f"+ {n - start} new")
        self._last_msgs_fp, self._last_msgs_count = cur_fp, n
        out = [header]
        for i, msg in enumerate(messages[start:], start + 1):
            role = str(msg.get("role", "?"))
            extra = ""
            if msg.get("tool_call_id"):
                extra += f" tool_call_id={msg['tool_call_id']}"
            if msg.get("name"):
                extra += f" name={msg['name']}"
            out.append(f"--- [{i}] {role}{extra} ---")
            body = self._red(self._content_to_text(msg.get("content")))
            if body:
                out.append(body)
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                for tc in tcs:
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    name = fn.get("name", "?")
                    args = self._red(str(fn.get("arguments", "")))
                    out.append(f"  ⇒ tool_call {name} {args}")
            if role == "assistant" and (
                bool(tcs)
                or "reasoning_content" in msg
                or "thinking_blocks" in msg
                or "provider_state" in msg
            ):
                reasoning = msg.get("reasoning_content")
                if reasoning is None:
                    reasoning_state = "absent"
                elif isinstance(reasoning, str) and reasoning:
                    reasoning_state = f"present chars={len(reasoning)}"
                elif isinstance(reasoning, str):
                    reasoning_state = "empty"
                else:
                    reasoning_state = f"invalid type={type(reasoning).__name__}"
                thinking = msg.get("thinking_blocks")
                thinking_count = len(thinking) if isinstance(thinking, list) else 0
                provider_state = msg.get("provider_state")
                provider_items = (
                    provider_state.get("openai_responses_items")
                    if isinstance(provider_state, dict)
                    else None
                )
                provider_state_count = (
                    len(provider_items) if isinstance(provider_items, list) else 0
                )
                out.append(
                    "  replay_state "
                    f"reasoning_content={reasoning_state} "
                    f"thinking_blocks={thinking_count} "
                    f"provider_state_items={provider_state_count}"
                )
        return out

    def _render_tools(self, tools: list[dict[str, Any]] | None) -> str:
        if not tools:
            return "tools: none"
        try:
            fp = hashlib.sha1(
                json.dumps(tools, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()[:10]
        except Exception:  # noqa: BLE001
            fp = "?"
        mode = self.record_tools
        first_or_changed = fp != self._last_tools_fp
        self._last_tools_fp = fp
        if mode == "off":
            return f"tools: off (n={len(tools)})"
        if mode == "names":
            names = [self._tool_name(t) for t in tools]
            return f"tools: names({len(tools)}) fingerprint=sha1:{fp}\n  " + ", ".join(names)
        if mode == "ref-after-first" and not first_or_changed:
            return f"tools: ref sha1:{fp} (n={len(tools)}, 未变)"
        # full
        lines = [f"tools: full({len(tools)}) fingerprint=sha1:{fp}"]
        for t in tools:
            name = self._tool_name(t)
            desc = ""
            if isinstance(t, dict):
                desc = str(t.get("function", {}).get("description", "")).split("\n", 1)[0]
            lines.append(f"  - {name}: {desc}")
        return "\n".join(lines)

    @staticmethod
    def _tool_name(t: Any) -> str:
        if isinstance(t, dict):
            return str(t.get("function", {}).get("name") or t.get("name") or "?")
        return "?"

    @staticmethod
    def _fmt_params(params: dict[str, Any]) -> str:
        keys = ("temperature", "max_tokens", "reasoning_effort")
        return "  ".join(f"{k}={params.get(k)}" for k in keys if params.get(k) is not None)

    @staticmethod
    def _fmt_usage(usage: dict[str, Any]) -> str:
        if not usage:
            return "-"
        return "  ".join(f"{k}={v}" for k, v in usage.items())

    def _render_response(self, resp: Any) -> list[str]:
        out: list[str] = []
        reasoning = getattr(resp, "reasoning_content", None)
        if reasoning is None:
            reasoning_state = "absent"
        elif isinstance(reasoning, str) and reasoning:
            reasoning_state = f"present chars={len(reasoning)}"
        elif isinstance(reasoning, str):
            reasoning_state = "empty"
        else:
            reasoning_state = f"invalid type={type(reasoning).__name__}"
        thinking = getattr(resp, "thinking_blocks", None)
        thinking_count = len(thinking) if isinstance(thinking, list) else 0
        provider_state = getattr(resp, "provider_state", None)
        provider_items = (
            provider_state.get("openai_responses_items")
            if isinstance(provider_state, dict)
            else None
        )
        provider_state_count = len(provider_items) if isinstance(provider_items, list) else 0
        out.append(
            "protocol  │ "
            f"reasoning_content={reasoning_state} "
            f"thinking_blocks={thinking_count} "
            f"provider_state_items={provider_state_count}"
        )
        if reasoning:
            out.append("reasoning │")
            out.append(self._red(reasoning))
        if thinking:
            out.append("thinking  │")
            try:
                out.append(self._clip(json.dumps(
                    redact_tree(thinking), ensure_ascii=False, indent=2
                )))
            except Exception:  # noqa: BLE001
                pass
        content = getattr(resp, "content", None)
        out.append("content   │")
        out.append(self._red(content))
        tool_calls = getattr(resp, "tool_calls", None) or []
        if tool_calls:
            out.append("tool_calls│")
            for j, tc in enumerate(tool_calls, 1):
                name = getattr(tc, "name", "?")
                try:
                    args = json.dumps(
                        redact_tree(getattr(tc, "arguments", {}) or {}), ensure_ascii=False
                    )
                except Exception:  # noqa: BLE001
                    args = "{}"
                out.append(f"  {j}) {name}  {self._clip(args)}")
        return out

    def _render_attempts(self, attempts: list[dict[str, Any]]) -> list[str]:
        out: list[str] = []
        for a in attempts:
            n = a.get("attempt")
            fr = a.get("finish_reason")
            affinity = f"  affinity={a['routing_affinity']}" if a.get("routing_affinity") else ""
            if fr == "error":
                head = redact_secrets(a.get("content_head") or "") or ""
                ra = a.get("retry_after")
                ra_txt = f"  → retry in {ra}s" if ra else ""
                out.append(
                    f"  #{n}  error kind={a.get('error_kind')} "
                    f"status={a.get('error_status_code')}{affinity}  \"{head}\"{ra_txt}"
                )
            else:
                out.append(f"  #{n}  ok ({fr}){affinity}")
        return out

    def _save_failed_request(self, seq: int, body: Any) -> str | None:
        """重试耗尽的请求体脱敏后单独落盘，可原样重放；失败只降级为不保存。"""
        try:
            path = self.path.with_name(f"{self.path.stem}.failed-seq{seq}.json")
            path.write_text(
                json.dumps(redact_tree(body), ensure_ascii=False, default=str, indent=1),
                encoding="utf-8",
            )
            return path.name
        except Exception as exc:  # noqa: BLE001 - 诊断副本，不影响主记录
            logger.debug("llm_io 失败请求落盘失败: {}", exc)
            return None

    def _format(self, p: dict[str, Any]) -> str:
        self._seq += 1
        seq = self._seq
        resp = p.get("response")
        finish = getattr(resp, "finish_reason", None)
        usage = getattr(resp, "usage", {}) or {}
        tool_calls = getattr(resp, "tool_calls", None) or []
        action = ",".join(getattr(tc, "name", "?") for tc in tool_calls) if tool_calls else "final_answer"

        lines: list[str] = ["=" * _WIDTH]
        lines.append(
            f"CALL  seq={seq}  iter={p.get('iteration')}  label={p.get('label')}  "
            f"model={p.get('model')}  streaming={p.get('streaming')}"
        )
        lines.append(
            f"time  {p.get('ts_start')} → {p.get('ts_end')}  ({p.get('duration_ms')} ms)"
        )
        lines.append(f"usage {self._fmt_usage(usage)}   finish={finish}")
        net = p.get("endpoint")
        if net:
            lines.append(f"net   {net}")
        lines.append(f"AGENT iter={p.get('iteration')}  action={action}")

        lines.append(self._center("REQUEST"))
        lines.extend(self._render_messages(p.get("messages") or []))
        lines.append(self._render_tools(p.get("tools")))
        params_txt = self._fmt_params(p.get("params") or {})
        if params_txt:
            lines.append(f"params: {params_txt}")

        lines.append(self._center("RESPONSE"))
        lines.extend(self._render_response(resp))

        attempts = getattr(resp, "attempts", None) or []
        if attempts:
            lines.append(self._center("ATTEMPTS"))
            lines.extend(self._render_attempts(attempts))
        failed_request = getattr(resp, "failed_request", None)
        if failed_request:
            saved = self._save_failed_request(seq, failed_request)
            if saved:
                lines.append(f"failed_request saved: {saved}")

        lines.append("=" * _WIDTH)
        lines.append("")
        return "\n".join(lines) + "\n"
