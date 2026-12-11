"""Working Memory 存储（Phase 0 契约，设计文档 3.1 / 4.2）。

语义：
- 完整覆盖更新：调用方传入完整的新 working memory/status，非空则整体覆盖。
- 空串/缺失不覆盖（保留旧值）。
- 内容变化时同步落盘 ``memory.md``：Current 区块置顶 + 按 step 记录快照历史；
  相同内容不产生重复快照。
- 恢复三级回退：history.jsonl 末行 → memory.md Current 区块 → 默认模板。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from sn_agent.runtime.trace import TraceRecorder, utc_now_iso
from sn_agent.utils.redaction import redact_secrets

DEFAULT_WORKING_MEMORY = """最终目标：
当前目标：
已知状态：
下一步策略：
根据环境最新反馈推进"""

_CURRENT_HEADER = "## Current"
_HISTORY_HEADER = "## History"
_STATUS_EVENTS_HEADER = "## Status Agent Events"
_HISTORY_ENTRY_RE = re.compile(r"^### Step (\d+)", re.MULTILINE)


class WorkingMemoryStore:
    """短期工作记忆：内存中的 current + memory.md 落盘。"""

    def __init__(self, run_dir: Path, current: str = DEFAULT_WORKING_MEMORY, *, max_history: int = 50):
        if max_history < 1:
            raise ValueError("max_history must be positive")
        self.max_history = max_history
        self._rebase_step: int | None = None
        self.run_dir = Path(run_dir)
        self.memory_path = self.run_dir / "memory.md"
        self.current = current

    def update(
        self,
        new_memory: str,
        step: int,
        status_event: dict[str, Any] | None = None,
    ) -> bool:
        """完整覆盖更新；空白或内容不变时零操作。返回是否发生覆盖。"""
        if not new_memory or not new_memory.strip():
            return False
        normalized = new_memory.strip()
        if normalized == self.current.strip():
            if status_event:
                self._persist(step, status_event=status_event, record_snapshot=False)
            return False
        self.current = normalized
        self._persist(step, status_event=status_event)
        return True

    def observational_view(self) -> str:
        """Return memory facts without competing goal or strategy control lines."""
        kept: list[str] = []
        for line in str(self.current or "").splitlines():
            if re.match(
                r"^\s*(?:[-*]\s*)?(?:"
                r"目标|最终目标|当前目标|终极目标|长期目标|当前焦点|焦点|"
                r"策略|当前策略|下一步策略|下一步|下一动作|下一实验|计划|"
                r"goal|current\s+goal|ultimate\s+goal|long[-_\s]*term\s+goal|"
                r"current\s+focus|focus(?:_id)?|strategy|next\s+(?:step|action|experiment)|plan"
                r")\s*[:：=]",
                line,
                re.IGNORECASE,
            ):
                continue
            kept.append(line)
        text = "\n".join(kept).strip()
        return text or DEFAULT_WORKING_MEMORY

    def rebase(self, task_memory: str, step: int) -> None:
        """Replace stale resumed state when the latest user turn changes task identity."""
        self._rebase_step = step
        self.current = task_memory.strip() or DEFAULT_WORKING_MEMORY
        self._persist(step)

    def _persist(
        self,
        step: int,
        status_event: dict[str, Any] | None = None,
        *,
        record_snapshot: bool = True,
    ) -> None:
        """写 memory.md：Current 置顶 + 每个更新 step 的快照倒序。

        落盘前脱敏（§536）：只对写入文件的副本脱敏，不改动内存中的 ``self.current``，
        实时 run 仍持有完整 working memory；从磁盘读回的历史已脱敏，再脱敏为幂等。
        """
        history = [
            (hist_step, content)
            for hist_step, content in self._load_history()
            if hist_step != step or not record_snapshot
        ]
        if self.current and record_snapshot:
            history.insert(0, (step, self.current))
        status_events = self._load_status_events()
        if status_event:
            status_events.insert(0, self._format_status_event(status_event))
        lines = [
            "# Working Memory",
            "",
            _CURRENT_HEADER,
            "",
            redact_secrets(self.current) or "",
            "",
            _HISTORY_HEADER,
            "",
        ]
        for hist_step, content in history[:self.max_history]:
            lines += [f"### Step {hist_step}", "", redact_secrets(content) or "", ""]
        if status_events:
            lines += [_STATUS_EVENTS_HEADER, ""]
            lines += [redact_secrets(event) for event in status_events[:self.max_history] if event.strip()]
            lines += [""]
        if self._rebase_step is not None:
            lines += [f"<!-- memory_rebase at step {self._rebase_step} -->"]
        lines += [f"<!-- updated {utc_now_iso()} at step {step} -->", ""]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        from sn_agent.utils.atomic_file import atomic_write_text
        atomic_write_text(self.memory_path, "\n".join(lines))

    def _load_history(self) -> list[tuple[int, str]]:
        """从现有 memory.md 解析历史区块（保持倒序）。"""
        if not self.memory_path.exists():
            return []
        text = self.memory_path.read_text(encoding="utf-8")
        hist_text = _section_text(text, _HISTORY_HEADER)
        # 去掉尾部时间戳注释
        hist_text = re.sub(r"<!--.*?-->", "", hist_text, flags=re.DOTALL)
        entries: list[tuple[int, str]] = []
        matches = list(_HISTORY_ENTRY_RE.finditer(hist_text))
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(hist_text)
            entries.append((int(m.group(1)), hist_text[start:end].strip()))
        return entries

    def _load_status_events(self) -> list[str]:
        """Load existing status-agent diagnostics without mixing them into status history."""
        if not self.memory_path.exists():
            return []
        text = self.memory_path.read_text(encoding="utf-8")
        events_text = _section_text(text, _STATUS_EVENTS_HEADER)
        events_text = re.sub(r"<!--.*?-->", "", events_text, flags=re.DOTALL)
        return [line.strip() for line in events_text.splitlines() if line.strip()]

    @staticmethod
    def _format_status_event(event: dict[str, Any]) -> str:
        step = str(event.get("step", "?"))
        fields: list[str] = []
        for key in (
            "status_agent",
            "reason",
            "input_step",
            "previous_status_reused",
            "detail",
            "finish_reason",
            "tool_calls_count",
            "reasoning_content_preview",
            "thinking_blocks_count",
            "usage",
            "model",
            "requested_max_tokens",
            "attempt_count",
            "requested_reasoning_effort",
            "error_kind",
            "error_type",
            "error_code",
            "error_status_code",
            "raw_content_preview",
        ):
            value = event.get(key)
            if value is None or value == "":
                continue
            if isinstance(value, bool):
                value_text = str(value).lower()
            else:
                value_text = str(value)
            value_text = re.sub(r"\s+", " ", value_text).strip()
            if len(value_text) > 500:
                value_text = value_text[:497] + "..."
            fields.append(f"{key}={value_text}")
        return f"- Step {step}: " + "; ".join(fields)

    @staticmethod
    def parse_current_block(text: str) -> str | None:
        """从 memory.md 文本中提取 Current 区块内容。"""
        cur_idx = text.find(_CURRENT_HEADER)
        if cur_idx < 0:
            return None
        rest = text[cur_idx + len(_CURRENT_HEADER):]
        hist_idx = rest.find(_HISTORY_HEADER)
        content = rest[:hist_idx] if hist_idx >= 0 else rest
        content = content.strip()
        return content or None

    @classmethod
    def recover(cls, run_dir: Path) -> tuple[str, int]:
        """三级回退恢复：history.jsonl 末行 → memory.md Current → 默认模板。

        返回 ``(working_memory, max_step)``；续跑时首步编号 = max_step + 1。
        """
        run_dir = Path(run_dir)
        recorder = TraceRecorder(run_dir)
        max_step = recorder.max_step_number()

        last = recorder.last_step()
        memory_path = run_dir / "memory.md"
        if memory_path.exists():
            text = memory_path.read_text(encoding="utf-8")
            rebase = re.search(r"<!-- memory_rebase at step (\d+) -->", text)
            current = cls.parse_current_block(text)
            if rebase and current and (last is None or last.step <= int(rebase.group(1))):
                return current, max_step
        if last and last.working_memory.strip():
            return last.working_memory.strip(), max_step

        memory_path = run_dir / "memory.md"
        if memory_path.exists():
            current = cls.parse_current_block(memory_path.read_text(encoding="utf-8"))
            if current:
                return current, max_step

        return DEFAULT_WORKING_MEMORY, max_step


def _section_text(text: str, header: str) -> str:
    idx = text.find(header)
    if idx < 0:
        return ""
    rest = text[idx + len(header):]
    next_header = re.search(r"\n## ", rest)
    return rest[: next_header.start()] if next_header else rest
