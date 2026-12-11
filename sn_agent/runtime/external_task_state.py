"""Generic lifecycle tracking for long-running work exposed by tools."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sn_agent.utils.redaction import redact_tree

# 一个 running 条目在多少个决策步内未被刷新就视为租约过期。长任务只要还在被
# 推进就会被工具反复回报，因此正常长跑不会过期；而进程已死、生命周期再也不会
# 回报 completed 的条目不应永久锁死会话（状态还会跨重启持久化加载）。
_DEFAULT_TTL_TICKS = 40


@dataclass(slots=True)
class ExternalTaskLifecycle:
    task_id: str
    status: str
    summary: str = ""
    resume_hint: str = ""
    # 最后一次被工具回报时的 tick；租约据此判定是否过期。
    last_seen_tick: int = 0

    @property
    def unfinished(self) -> bool:
        return self.status in {"running", "active", "pending"}


class ExternalTaskTracker:
    """Remember explicit lifecycle contracts returned by arbitrary tools."""

    def __init__(
        self,
        state_path: str | Path | None = None,
        *,
        ttl_ticks: int = _DEFAULT_TTL_TICKS,
    ) -> None:
        self._tasks: dict[str, ExternalTaskLifecycle] = {}
        self._state_path: Path | None = None
        self._tick = 0
        self._ttl_ticks = max(1, ttl_ticks)
        if state_path is not None:
            self.set_state_path(state_path, load=True)

    def set_state_path(self, path: str | Path | None, *, load: bool = False) -> None:
        self._state_path = Path(path) if path is not None else None
        if not load or self._state_path is None or not self._state_path.is_file():
            return
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            return
        for lifecycle in payload.get("tasks", []) if isinstance(payload, dict) else []:
            self.observe({"task_lifecycle": lifecycle}, persist=False)

    def observe(self, value: Any, *, persist: bool = True) -> None:
        payload = self._decode(value)
        if not isinstance(payload, dict):
            return
        lifecycle = payload.get("task_lifecycle")
        if not isinstance(lifecycle, dict):
            return
        task_id = str(lifecycle.get("id") or "").strip()
        status = str(lifecycle.get("status") or "").strip().lower()
        if not task_id or status not in {
            "running", "active", "pending", "completed", "failed", "cancelled"
        }:
            return
        self._tasks[task_id] = ExternalTaskLifecycle(
            task_id=task_id,
            status=status,
            summary=str(lifecycle.get("summary") or "").strip(),
            resume_hint=str(lifecycle.get("resume_hint") or "").strip(),
            last_seen_tick=self._tick,
        )
        if persist:
            self._persist()

    def snapshot(self) -> list[dict[str, str]]:
        return [
            {
                "id": task.task_id,
                "status": task.status,
                "summary": task.summary,
                "resume_hint": task.resume_hint,
            }
            for task in self._tasks.values()
        ]

    def tick(self) -> None:
        """推进租约时钟；由运行时每个决策步调用一次。"""
        self._tick += 1

    def reset(self) -> None:
        """新任务 epoch：上一个任务遗留的生命周期不应阻止新任务收尾。"""
        self._tasks.clear()
        self._persist()

    def _expired(self, task: ExternalTaskLifecycle) -> bool:
        return (self._tick - task.last_seen_tick) > self._ttl_ticks

    def unfinished(self) -> list[ExternalTaskLifecycle]:
        """仍在阻断收尾的未完成任务：租约过期的不计入。"""
        return [
            task for task in self._tasks.values()
            if task.unfinished and not self._expired(task)
        ]

    def expired(self) -> list[ExternalTaskLifecycle]:
        """租约过期的未完成任务：不再阻断收尾，但仍保留在状态里可供排查。"""
        return [
            task for task in self._tasks.values()
            if task.unfinished and self._expired(task)
        ]

    def completion_guard_message(self) -> str | None:
        tasks = self.unfinished()
        if not tasks:
            return None
        details = "\n".join(
            f"- {task.task_id}: {task.summary or task.status}"
            for task in tasks
        )
        hints = "\n".join(
            task.resume_hint for task in tasks if task.resume_hint
        )
        suffix = f"\n继续方式：\n{hints}" if hints else ""
        return (
            "外部长期任务仍明确报告为未完成，当前禁止输出最终答案。"
            "请立即继续执行推进工具；只有工具生命周期返回 completed、用户明确停止，"
            "或出现不可恢复错误时才能收尾。\n"
            f"未完成任务：\n{details}{suffix}"
        )

    def _persist(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(redact_tree({"tasks": self.snapshot()}), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self._state_path)

    @staticmethod
    def _decode(value: Any) -> Any:
        if isinstance(value, dict):
            return value
        if not isinstance(value, str):
            return None
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return None
