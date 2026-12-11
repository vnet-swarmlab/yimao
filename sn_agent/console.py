"""ConsoleHook：rich 终端过程渲染（思考 / 推理 / 工具 / 终局回答）。

与 WorkingMemoryHook 经 CompositeHook 组合使用；本 hook 只读不改运行状态。
不启用 token 流式（decision block JSON 是文本前缀，直接流式会把 JSON 打到屏幕），
以 spinner + 每轮结束整块渲染保证过程可见。

渲染风格向 codex CLI 看齐：
- 工具调用按用途渲染成 ``Ran / Explored / Wrote / Edited`` 事件；
- 多行命令输出展示有限树状预览，省略部分指向完整 transcript；普通工具结果压成同行摘要；
- **同族命令跨步折叠**：连续多步发同类命令时，
  只显示该组首行，其余压成一行 ``⋯ +N 条同类`` 摘要，避免几十行近似命令刷屏；
  归族对具体任务无感知（exec 按命令首个程序名归族，其余工具按工具名归族）。
- 仅**关键信息**保留展开：错误结果以 ``⎿`` 多行展开、动作拒发以 ``⚠`` 提示、
  task_plan 渲染为带状态字形的清单。思考 ``│`` 与自然语言进展项目是检查点：出现时
  先冲刷挂起的同族命令组再显示，保证关键思考始终可见、不被折叠吞没。
- **实时引导**：执行中用户随时输入一行 + 回车，下一步边界注入为 user 消息引导
  智能体（回显 ``↪ 已注入引导``），run 与 REPL 通用；stdin 非终端时自动关闭。
"""

from __future__ import annotations

import json
import os
import re
import select
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

from rich.console import Console
from rich.markdown import Markdown
from rich.rule import Rule
from rich.text import Text

from sn_agent.runtime.decision_postprocess import parse_decision
from sn_agent.runtime.hook import AgentHook, AgentHookContext

_ARG_SUMMARY_LEN = 120
_HEADLINE_LEN = 160
_RESULT_MAX_LINES = 4
_RESULT_LINE_LEN = 160
_THINKING_PREVIEW_LEN = 160

# task_plan 各状态的字形与配色
_PLAN_GLYPH: dict[str, tuple[str, str]] = {
    "completed": ("✔", "green"),
    "in_progress": ("▸", "bold cyan"),
    "pending": ("○", "dim"),
    "blocked": ("✗", "red"),
}


def _truncate(text: str, limit: int) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _result_summary(result_text: str) -> str:
    """正常执行结果压成一句摘要：单行→内容截断；多行→``N 行``；空→空串。"""
    text = (result_text or "").strip()
    if not text:
        return ""
    lines = text.splitlines()
    if len(lines) == 1:
        return _truncate(lines[0], 90)
    return f"{len(lines)} 行"


_PYTHON_NOTABLE = ("result", "notice", "previous_run", "earlier_runs", "earlier_output", "message")


def _python_result_text(result: dict[str, Any]) -> str:
    """Everything the python tool returned that a person needs to see, not only its stdout."""
    lines: list[str] = []
    status = str(result.get("status", ""))
    if status in {"running", "cancelled", "error"}:
        detail = f": {result['message']}" if result.get("message") else ""
        elapsed = f" after {result['elapsed_s']}s" if result.get("elapsed_s") is not None else ""
        lines.append(f"[{status}{elapsed}{detail}]")
    output = str(result.get("output") or "")
    if output and output != "(no output)":
        lines.append(output.rstrip())
    if result.get("result") is not None:
        lines.append(f"=> {result['result']}")
    if result.get("earlier_output"):
        lines.append("[earlier unread output]\n" + str(result["earlier_output"]).rstrip())
    for key in ("earlier_runs", "previous_run"):
        value = result.get(key)
        for item in (value if isinstance(value, list) else [value] if value else []):
            tail = item.get("message") or (f"=> {item['result']}" if item.get("result") is not None else "")
            lines.append(f"[run {item.get('run_id')} {item.get('status')}{': ' + tail if tail else ''}]")
    if result.get("notice"):
        lines.append(f"[{result['notice']}]")
    if result.get("has_more_output"):
        lines.append("More output available via python (empty code).")
    return "\n".join(lines) if lines else str(output or "(no output)")


def _summarize_args(name: str, arguments: dict[str, Any] | None) -> str:
    """未知工具的兜底参数摘要：紧凑 JSON 一行。"""
    summary = json.dumps(arguments or {}, ensure_ascii=False).replace("\n", " ")
    if len(summary) > _ARG_SUMMARY_LEN:
        summary = summary[: _ARG_SUMMARY_LEN - 1] + "…"
    return summary


def _tool_headline(name: str, arguments: dict[str, Any] | None) -> Text:
    """把一次工具调用渲染成「动词 + 目标」一行（codex 风格，隐藏原始参数）。"""
    args = arguments or {}
    line = Text()

    def verb(text: str) -> None:
        line.append(text, style="bold white")

    def target(text: str, style: str = "white") -> None:
        line.append("  ")
        line.append(text, style=style)

    if name == "exec":
        verb("Ran")
        target(_truncate(str(args.get("command", "")), _HEADLINE_LEN), "green")
    elif name == "python":
        verb("Ran")
        code = str(args.get("code") or "").strip()
        first = next((ln for ln in code.splitlines() if ln.strip()), "")
        target(_truncate(f"python: {first}" if first else "python (poll)", _HEADLINE_LEN), "green")
    elif name == "read_file":
        verb("Explored")
        target(f"Read {args.get('path', '')}", "cyan")
    elif name == "write_file":
        verb("Wrote")
        target(str(args.get("path", "")))
        content = str(args.get("content", ""))
        line.append(f"  (+{content.count(chr(10)) + 1 if content else 0} 行)", style="dim")
    elif name == "edit_file":
        verb("Edited")
        target(str(args.get("path", "")))
        old_lines = len(str(args.get("old_text", "")).splitlines())
        new_lines = len(str(args.get("new_text", "")).splitlines())
        if old_lines or new_lines:
            line.append("  (", style="dim")
            line.append(f"+{new_lines}", style="green")
            line.append(" ", style="dim")
            line.append(f"-{old_lines}", style="red")
            line.append(")", style="dim")
    elif name == "list_dir":
        verb("Explored")
        target(f"List {args.get('path', '.')}", "cyan")
    elif name == "glob":
        verb("Explored")
        target(f"Glob {args.get('pattern', '')}", "cyan")
    elif name == "grep":
        verb("Explored")
        target(f"Search {args.get('pattern', '')}", "cyan")
        if args.get("path"):
            line.append(f"  在 {args['path']}", style="dim")
    elif name == "web_search":
        verb("Searched")
        target(f'"{args.get("query", "")}"')
    elif name == "web_fetch":
        verb("Fetched")
        target(str(args.get("url", "")))
    elif name == "task_plan":
        verb("Updated Plan")  # 清单单独渲染
    else:
        verb(name.replace("_", " ").title())
        summary = _summarize_args(name, args)
        if summary and summary != "{}":
            target(summary)
    return line


_ESC = "\x1b"
_BRACKETED_PASTE_START = "\x1b[200~"
_BRACKETED_PASTE_END = "\x1b[201~"
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
# 未收全的转义序列保留多久。drain 之间隔着整整一步，给足余量。
_INCOMPLETE_ESCAPE_TTL = 1.0


def _escape_sequence_length(text: str) -> int | None:
    """``text[0]`` 是 ESC 时，返回整条转义序列的长度；尚未收全返回 ``None``。

    终端把它对查询的应答写回 stdin（渲染层问一次光标位置 ESC[6n，终端就回一句
    ESC[47;10R），而这些字节**可能分多次到达**——``\x1b`` / ``[47`` / ``;10R``。
    此前的做法是对单次读到的内容做正则剥离，于是既接不住被切开的序列，也会把
    ``\x1bOP``（F1）漏掉一个 ``P``；靠补分支去堵是堵不完的，必须按「未收全就
    先留着」来解析。
    """
    if len(text) < 2:
        return None
    kind = text[1]
    if kind == "[":                       # CSI：参数 [0-?]* 中间 [ -/]* 终止 [@-~]
        index = 2
        while index < len(text) and "\x30" <= text[index] <= "\x3f":
            index += 1
        while index < len(text) and "\x20" <= text[index] <= "\x2f":
            index += 1
        if index >= len(text):
            return None
        if "\x40" <= text[index] <= "\x7e":
            return index + 1
        # 位置上本该是终止符却不是 → 这段不是合法 CSI（多半是被截断的应答）。
        return 2                          # 丢掉 "ESC ["，其余按文本解析
    if kind == "O":                       # SS3：功能键，ESC O + 单字符
        return 3 if len(text) >= 3 else None
    if kind == "]":                       # OSC：BEL 或 ST(ESC \) 结束
        bel = text.find("\x07", 2)
        st = text.find("\x1b\\", 2)
        if bel == -1 and st == -1:
            return None
        if bel != -1 and (st == -1 or bel < st):
            return bel + 1
        return st + 2
    if "\x40" <= kind <= "\x5f":           # 其余单字符 Fe
        return 2
    # ESC 后跟未识别字节：按「孤立 ESC + 普通字符」处理，只丢 ESC 本身。
    # 终端里这是 Alt+字符，而对引导文本来说取那个字符才是对的。
    return 1


class StdinLineBuffer:
    """把终端字节流解析成「人真正敲进来的整行」。

    与单纯剥离转义的区别有三：跨调用保留未收全的序列；bracketed paste 作为**一个
    整体**产出（粘一段三行的引导不再被切成三条注入）；只有真正的文本才成行。
    """

    def __init__(self) -> None:
        self._pending = ""
        self._paste: str | None = None
        # 未收全的序列按**时间**过期，不按次数：真正在分块到达的序列毫秒级就补齐，
        # 而孤立的 ESC（用户按了 Esc）不会自己补齐，否则会永远滞留在缓冲里。
        self._incomplete_since: float | None = None

    def feed(self, data: str) -> list[str]:
        self._pending += data
        text_parts: list[str] = []
        lines: list[str] = []
        index = 0
        incomplete_at: int | None = None
        while index < len(self._pending):
            char = self._pending[index]
            if self._paste is not None:
                end = self._pending.find(_BRACKETED_PASTE_END, index)
                if end == -1:
                    self._paste += self._pending[index:]
                    index = len(self._pending)
                    break
                self._paste += self._pending[index:end]
                pasted = _CONTROL_CHARS.sub("", self._paste).strip()
                if pasted:
                    lines.append(pasted)
                self._paste = None
                index = end + len(_BRACKETED_PASTE_END)
                continue
            if char != _ESC:
                text_parts.append(char)
                index += 1
                continue
            rest = self._pending[index:]
            if rest.startswith(_BRACKETED_PASTE_START):
                self._paste = ""
                index += len(_BRACKETED_PASTE_START)
                continue
            length = _escape_sequence_length(rest)
            if length is None:
                incomplete_at = index
                break
            index += length                # 终端的应答，不是用户输入：丢弃
        now = time.monotonic()
        expired_remainder: str | None = None
        if incomplete_at is None:
            self._pending = ""
            self._incomplete_since = None
        elif (
            self._incomplete_since is not None
            and now - self._incomplete_since > _INCOMPLETE_ESCAPE_TTL
        ):
            # 久未补齐 → 孤立的 ESC。只丢那一个字节，其后的内容重新解析，
            # 否则跟在 Esc 后面敲的真实输入会被一起扔掉。
            expired_remainder = self._pending[incomplete_at + 1:]
            self._pending = ""
            self._incomplete_since = None
        else:
            self._pending = self._pending[incomplete_at:]
            self._incomplete_since = self._incomplete_since or now

        # 只产出「已换行」的整行；行尾未收全的部分留到下次 drain。
        complete, _, trailing = "".join(text_parts).rpartition("\n")
        for line in complete.splitlines():
            cleaned = _CONTROL_CHARS.sub("", line).strip()
            if cleaned:
                lines.append(cleaned)
        if trailing:
            self._pending = trailing + self._pending
        if expired_remainder:
            lines.extend(self.feed(expired_remainder))
        return lines


_STDIN_BUFFER = StdinLineBuffer()


def drain_pending_stdin_lines(fd: int | None = None) -> list[str]:
    """非阻塞取走终端里已回车的整行输入（实时引导用）。无输入/不可用 → []。

    直接 ``os.read`` 文件描述符，绕过 Python 流缓冲；解析交给 ``StdinLineBuffer``，
    它跨调用保留未收全的转义序列，并把 bracketed paste 作为一个整体产出。
    """
    if fd is None:
        try:
            fd = sys.stdin.fileno()
        except (ValueError, OSError, AttributeError):
            return []
    chunks: list[bytes] = []
    try:
        while select.select([fd], [], [], 0)[0]:
            data = os.read(fd, 4096)
            if not data:
                break
            chunks.append(data)
    except (OSError, ValueError):
        pass
    if not chunks:
        return []
    return _STDIN_BUFFER.feed(b"".join(chunks).decode("utf-8", errors="replace"))


def _group_sig(name: str, arguments: dict[str, Any] | None) -> tuple[str, str, str]:
    """把一次工具调用归一成 (合并签名, 展示动词, 目标文本)。

    连续同签名的调用会折叠成一行摘要。签名对具体任务无感知：exec 以命令首个
    程序名（bash/grep/python3…）归族，其余工具以工具名归族。
    """
    args = arguments or {}
    if name == "exec":
        cmd = str(args.get("command", "")).strip()
        prog = cmd.split()[0].rsplit("/", 1)[-1] if cmd else ""
        return (f"exec:{prog}", "Ran", _truncate(cmd, 90))
    verb_target = {
        "read_file": ("Explored", str(args.get("path", ""))),
        "write_file": ("Wrote", str(args.get("path", ""))),
        "edit_file": ("Edited", str(args.get("path", ""))),
        "list_dir": ("Explored", str(args.get("path", "."))),
        "glob": ("Explored", str(args.get("pattern", ""))),
        "grep": ("Explored", str(args.get("pattern", ""))),
        "web_search": ("Searched", str(args.get("query", ""))),
        "web_fetch": ("Fetched", str(args.get("url", ""))),
    }
    if name in verb_target:
        verb_text, target_text = verb_target[name]
        return (name, verb_text, target_text)
    return (name, name, "")


@dataclass
class _Group:
    """挂起的同族命令组：首行已打印，后续同族调用累计到此，边界处冲刷成摘要。"""

    sig: str
    verb: str
    suppressed: int = 0        # 折叠掉（未逐条打印）的同族调用数
    last_target: str = ""      # 最近一条的目标（命令/路径），用于摘要
    last_summary: str = ""     # 最近一条的结果摘要


class ConsoleHook(AgentHook):
    """把每轮执行过程渲染到终端（rich Console 可注入，便于测试）。"""

    def __init__(
        self,
        console: Console | None = None,
        start_step: int = 0,
        steering_input: Any = None,
        *,
        managed_terminal: bool = False,
        thinking_sink: Callable[[int, str, str], None] | None = None,
    ):
        super().__init__()
        self.console = console or Console()
        self._status: Any = None
        self._step = start_step
        self._group: _Group | None = None   # 挂起的同族命令组
        self._checkpoints = 0
        self._managed_terminal = managed_terminal
        self._thinking_sink = thinking_sink
        # 实时引导：执行中用户输入一行 + 回车 → 下一步边界注入为 user 消息。
        # 默认仅在 stdin 是终端时启用；可注入自定义来源便于测试。
        if managed_terminal:
            steering_input = None
        elif steering_input is None:
            try:
                steering_input = drain_pending_stdin_lines if sys.stdin.isatty() else None
            except (ValueError, OSError, AttributeError):
                steering_input = None
        self._steering_input = steering_input
        self._hint_shown = False
        self._activity = ""  # 最近动作（REPL 底栏状态行用）
        # 运行时状态源（可调用，返回一行短文本）。构造后由会话接线：底栏要显示的
        # 是判据观测情况，而不只是步数——那才是任务能否完成的前提。
        self.runtime_status: Any = None
        self.rendered_final_content: str | None = None

    # ------------------------------------------------------------------
    # 每轮开始：注入实时引导 + spinner；每轮结束：整块渲染
    # ------------------------------------------------------------------
    async def before_iteration(self, context: AgentHookContext) -> None:
        self._stop_status()
        self._inject_steering(context)
        self._activity = "思考中"
        if self._managed_terminal:
            return  # The persistent UI owns input, the cursor and the status dock.
        # spinner 反映挂起的同族命令组进度，折叠期间仍有实时反馈
        grp = self._group
        if grp is not None and grp.suppressed >= 1:
            msg = f"[dim]{grp.verb} ×{grp.suppressed + 1} 连发…[/dim]"
        else:
            msg = "[dim]思考中…[/dim]"
        self._status = self.console.status(msg, spinner="dots")
        self._status.start()

    async def before_execute_tools(self, context: AgentHookContext) -> None:
        # 底栏状态行：进入工具执行阶段，展示正在执行的动作（P3⑩）
        if context.tool_calls:
            tc = context.tool_calls[0]
            _sig, verb, target = _group_sig(tc.name, tc.arguments)
            self._activity = f"{verb} {_truncate(target, 48)}".strip()

    def status_summary(self) -> str:
        """一行运行状态（REPL 固定底栏用）：步数 + 最近动作 + 判据观测情况。"""
        parts = [f"step {self._step}", self._activity or "思考中"]
        if self.runtime_status is not None:
            try:
                extra = str(self.runtime_status() or "").strip()
            except Exception:  # noqa: BLE001 - 底栏是旁路，取不到就不显示
                extra = ""
            if extra:
                parts.append(extra)
        return " · ".join(parts)

    async def after_iteration(self, context: AgentHookContext) -> None:
        self._stop_status()
        # 记步守卫同 WorkingMemoryHook：非决策轮（无工具且无终局）静默
        if not context.tool_calls and context.final_content is None:
            return
        self._step += 1
        # 关键思考是检查点：出现时先冲刷挂起的同族命令组，再显示，保证不被折叠吞没
        thinking = self._thinking_text(context.response)
        reasoning = self._reasoning_text(context.response)
        if thinking or reasoning:
            self._flush_group()
            if self._checkpoints:
                self.console.print(Rule(style="grey23"))
            if thinking:
                preview, has_more = self._thinking_preview(thinking)
                if self._thinking_sink is not None:
                    self._thinking_sink(self._step, preview, thinking)
                if not self._managed_terminal:
                    self._print_thinking(preview, has_more)
            if reasoning:
                line = Text("• ", style="grey50")
                line.append(reasoning, style="white")
                self.console.print(line)
            self._checkpoints += 1
        self._render_tools(context)
        if context.final_content is not None:
            self._flush_group()
            self._render_final(context)

    def _inject_steering(self, context: AgentHookContext) -> None:
        """把执行期间用户已回车的指令注入为 user 消息（下一步决策即生效）。

        注入点在步边界（before_iteration，LLM 调用前），此时消息序列以 tool 结果或
        user 任务收尾，追加 user 消息合法（与 WM 饥饿注入同模式）。
        """
        if self._steering_input is None:
            return
        if not self._hint_shown:
            self._hint_shown = True
            self.console.print(Text(
                "（执行中可随时输入一行指令并回车，实时引导任务）", style="dim",
            ))
        lines = self._steering_input() or []
        if not lines:
            return
        self._flush_group()
        for text in lines:
            context.messages.append({
                "role": "user",
                "content": (
                    f"[用户实时引导] {text}\n"
                    "（在不偏离总任务的前提下，立即依据该引导调整后续行动。）"
                ),
            })
            self.console.print(Text(f"↪ 已注入引导：{text}", style="bold magenta"))

    def stop(self) -> None:
        """外部兜底：任务被取消/异常/结束时停掉 spinner 并冲刷挂起的命令组。"""
        self._stop_status()
        self._flush_group()

    def reset_status(self, start_step: int = 0) -> None:
        """A new session must not display the previous session's counters/activity."""
        self.stop()
        self._step = start_step
        self._activity = ""
        self._checkpoints = 0
        self.rendered_final_content = None

    def _stop_status(self) -> None:
        if self._status is not None:
            self._status.stop()
            self._status = None

    # ------------------------------------------------------------------
    # 思考 / 决策理由（检查点）
    # ------------------------------------------------------------------
    def _thinking_text(self, response: Any) -> str:
        parts: list[str] = []
        if response is not None:
            if getattr(response, "reasoning_content", None):
                parts.append(response.reasoning_content)
            for block in getattr(response, "thinking_blocks", None) or []:
                text = block.get("thinking") if isinstance(block, dict) else None
                if text:
                    parts.append(str(text))
        return "\n\n".join(parts)

    def _thinking_preview(self, text: str) -> tuple[str, bool]:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return "", False
        preview = _truncate(lines[0], _THINKING_PREVIEW_LEN)
        return preview, len(lines) > 1 or preview != lines[0]

    def _print_thinking(self, preview: str, has_more: bool) -> None:
        # 非交互终端保留紧凑摘要；交互终端由结构化历史视图负责渲染。
        if not preview:
            return
        body = Text()
        body.append("│ ", style="grey42")
        body.append(preview, style="italic grey58")
        if has_more:
            body.append(" (折叠)", style="dim")
        self.console.print(body)

    def _reasoning_text(self, response: Any) -> str:
        content = getattr(response, "content", None) if response is not None else None
        if not content:
            return ""
        decision = parse_decision(content)
        if decision.parse_ok and decision.reasoning:
            return decision.reasoning
        return ""

    # ------------------------------------------------------------------
    # 工具渲染（同族命令跨步折叠）
    # ------------------------------------------------------------------
    def _tool_header(self, tc: Any, *, ok: bool = True) -> Text:
        header = Text()
        header.append("• ", style="bold green" if ok else "bold red")
        header.append_text(_tool_headline(tc.name, tc.arguments))
        return header

    def _flush_group(self) -> None:
        """冲刷挂起的同族命令组：折叠掉的部分压成一行 ``⋯ +N 条同类`` 摘要。"""
        grp = self._group
        self._group = None
        if grp is None or grp.suppressed < 1:
            return
        line = Text("  ⋯ ", style="grey42")
        line.append(f"+{grp.suppressed} 条同类 {grp.verb}", style="dim")
        if grp.last_target:
            line.append(f"，最近 {_truncate(grp.last_target, 60)}", style="dim")
        if grp.last_summary:
            line.append(f" · {grp.last_summary}", style="dim")
        self.console.print(line)

    def _render_tools(self, context: AgentHookContext) -> None:
        events = context.tool_events or []
        results = context.tool_results or []
        for i, tc in enumerate(context.tool_calls):
            result = results[i] if i < len(results) else ""
            if tc.name == "python" and isinstance(result, dict):
                result_text = _python_result_text(result)
            elif tc.name in {"exec", "write_stdin"} and isinstance(result, dict):
                result_text = str(result.get("output") or result.get("message") or "")
                if result.get("status") == "exited":
                    result_text += f"\nExit code: {result.get('exit_code')}"
                elif result.get("process_id"):
                    result_text += f"\nProcess: {result['process_id']} ({result.get('status')})"
                if result.get("timed_out"):
                    result_text += f"\nTimed out ({result.get('timeout_kind') or 'deadline'})"
                if result.get("has_more_output"):
                    result_text += "\nMore output available via write_stdin."
            else:
                result_text = str(result)
            event = events[i] if i < len(events) else None
            ok = event.get("status") == "ok" if event is not None else True
            sig, verb, target = _group_sig(tc.name, tc.arguments)

            # 关键信息（拒发/task_plan/错误）始终独立展开：先冲刷挂起组
            if "Action rejected" in result_text:
                self._flush_group()
                self.console.print(self._tool_header(tc, ok=False))
                self.console.print(Text(f"  ⚠ {result_text}", style="yellow"))
                continue
            if tc.name == "task_plan":
                self._flush_group()
                self.console.print(self._tool_header(tc))
                self._render_plan(tc.arguments, result_text)
                continue
            if not ok:
                # 错误=关键信息：保留 ⎿ 多行展开
                self._flush_group()
                self.console.print(self._tool_header(tc, ok=False))
                self._render_result(result_text or (event or {}).get("detail", ""), ok=False)
                continue

            summary = _result_summary(result_text)
            # 与挂起组同族：折叠累计，不逐条打印（spinner 显示连发进度）
            if self._group is not None and self._group.sig == sig:
                self._group.suppressed += 1
                self._group.last_target = target
                self._group.last_summary = summary
                continue
            # 新的一族：冲刷旧组，立即打印本组首行（保留即时反馈）
            self._flush_group()
            header = self._tool_header(tc)
            multiline_exec = (
                tc.name == "exec" and len(result_text.strip().splitlines()) > 1
            ) or (
                tc.name == "python" and isinstance(result, dict) and (
                    result.get("status") in {"running", "cancelled"}
                    or any(result.get(key) for key in _PYTHON_NOTABLE)
                )
            )
            if summary and not multiline_exec:
                header.append("  · ", style="grey42")
                header.append(summary, style="dim")
            self.console.print(header)
            if multiline_exec:
                self._render_result(result_text, ok=True)
            self._group = _Group(sig=sig, verb=verb)

    def _render_plan(self, arguments: dict[str, Any] | None, result_text: str) -> None:
        steps = (arguments or {}).get("steps") or []
        if not steps:
            if result_text:
                self.console.print(Text(f"  {result_text}", style="dim"))
            return
        for item in steps:
            status = str(item.get("status", "pending")).lower()
            glyph, style = _PLAN_GLYPH.get(status, ("○", "dim"))
            line = Text("  ")
            line.append(glyph, style=style)
            text_style = "dim" if status == "pending" else "default"
            line.append(f" {item.get('step', '')}", style=text_style)
            self.console.print(line)
        note = (arguments or {}).get("note")
        if note:
            self.console.print(Text(f"  ⤷ {note}", style="dim italic"))

    def _render_result(self, result_text: str, ok: bool) -> None:
        text = (result_text or "").rstrip()
        if not text:
            return
        lines = text.splitlines()
        style = "grey58" if ok else "red"
        if len(lines) <= _RESULT_MAX_LINES:
            shown: list[str | None] = lines
            omitted = 0
        else:
            half = _RESULT_MAX_LINES // 2
            shown = [*lines[:half], None, *lines[-half:]]
            omitted = len(lines) - _RESULT_MAX_LINES
        output_index = 0
        for raw in shown:
            if raw is None:
                self.console.print(Text(
                    f"    … +{omitted} lines (full output in transcript)", style="dim"
                ))
                continue
            body = Text(
                "  ⎿ " if output_index == 0 else "    ",
                style="grey42" if ok else "red",
            )
            body.append(_truncate(raw, _RESULT_LINE_LEN), style=style)
            self.console.print(body)
            output_index += 1

    def _render_final(self, context: AgentHookContext) -> None:
        if context.final_content is None:
            return
        self.console.print(Rule(style="grey23"))
        self.console.print(Markdown(context.final_content))
        self.rendered_final_content = context.final_content
        usage = context.usage or {}
        footer = f"step {self._step}"
        if usage:
            footer += (
                f" · tokens {usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)}"
            )
        self.console.print(Text(footer, style="dim"))
