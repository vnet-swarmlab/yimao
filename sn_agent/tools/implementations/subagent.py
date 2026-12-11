"""spawn 子代理工具：并行 fan-out + 上下文隔离。

设计动机：大范围探索会污染主线上下文，长任务上下文质量随之衰减。spawn 把一批
子任务派发给独立子代理——每个子代理有自己的 session/run_dir/消息历史，工具调用与
中间产物全部留在子代理的轨迹里，**父代理只收到每个子代理的最终回答**（一条工具
结果），从而把探索噪声挡在主线之外。

安全边界（对齐 SubagentConfig）：
- 深度闸门：子代理默认拿不到 spawn 工具（``spawn_depth < max_depth`` 才注册），防
  fork 炸弹。
- 并发上限 ``max_parallel``；单次派发数上限 ``max_children_per_call``；每个子代理独立
  步数预算 ``child_max_steps``。
- explore 模式子代理只读（无 Write/Edit/Notebook/Exec），general 模式全能力。
- 单个子代理异常不拖垮整批（逐子代理捕获），其错误摘要照常回报父代理。
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sn_agent.tools.base import Tool, tool_parameters
from sn_agent.tools.schema import (
    ArraySchema,
    ObjectSchema,
    StringSchema,
    tool_parameters_schema,
)

_MODES = ("general", "explore")
_MAX_TASK_CHARS = 4000


@dataclass(slots=True)
class SubagentResult:
    """Machine-readable child outcome returned across the orchestration boundary."""

    task_id: str
    batch_id: str
    index: int
    mode: str
    session_id: str
    status: str
    conclusion: str | None
    evidence_refs: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    proposed_changes: list[str] = field(default_factory=list)
    verification: dict[str, Any] = field(default_factory=dict)
    unresolved_questions: list[str] = field(default_factory=list)
    error: str | None = None


@tool_parameters(
    tool_parameters_schema(
        tasks=ArraySchema(
            ObjectSchema(
                task=StringSchema(
                    "The self-contained instruction for one subagent. Include all context "
                    "it needs — the subagent starts fresh and cannot see this conversation.",
                    min_length=1,
                    max_length=_MAX_TASK_CHARS,
                ),
                mode=StringSchema(
                    "Subagent capability: 'general' (full tools, can write/execute) or "
                    "'explore' (read-only: read/list/glob/grep/web, no writes). Default 'general'.",
                    enum=_MODES,
                    nullable=True,
                ),
                required=["task"],
                additional_properties=False,
            ),
            description=(
                "The batch of subtasks to run as isolated subagents. They run concurrently; "
                "each subagent's tool calls stay in its own context and only its final answer "
                "returns to you. Use this to explore broadly or split independent work without "
                "polluting your own context."
            ),
            min_items=1,
        ),
        required=["tasks"],
    )
)
class SpawnTool(Tool):
    """派发一批子任务给隔离子代理并回收各自的最终回答。"""

    def __init__(
        self,
        *,
        config: Any,
        project_dir: Path,
        workspace: Path,
        data_root: Path,
        parent_session_id: str,
        spawn_depth: int,
    ) -> None:
        self._config = config
        self._project_dir = Path(project_dir)
        self._workspace = Path(workspace)
        self._data_root = Path(data_root)
        self._parent_session_id = parent_session_id
        self._spawn_depth = spawn_depth

    @property
    def name(self) -> str:
        return "spawn"

    @property
    def description(self) -> str:
        return (
            "Delegate a batch of independent subtasks to isolated subagents that run "
            "concurrently. Each subagent works in its own context and returns only its final "
            "answer, so broad exploration or parallel work does not pollute your context. Prefer "
            "'explore' mode for read-only research and 'general' for tasks that must change files. "
            "Subagents start their own processes: they cannot use your exec process_id or a live "
            "connection you hold, so keep work over such a connection yourself."
        )

    @property
    def exclusive(self) -> bool:
        # spawn 会驱动一批完整子会话，独占运行避免与其他工具交错
        return True

    async def execute(self, tasks: list[dict[str, Any]], **_: Any) -> str:
        cfg = self._config.tools.subagent
        if not tasks:
            return "Error: spawn requires at least one task."
        # 单次派发数上限：超出部分截断并提示
        capped = tasks[: cfg.max_children_per_call]
        dropped = len(tasks) - len(capped)
        batch_id = f"batch-{uuid.uuid4().hex[:12]}"

        # child_model 覆盖：仅当配置显式给出时深拷贝一份 config 改模型，否则继承父 config
        child_config = self._config
        if cfg.child_model:
            child_config = self._config.model_copy(deep=True)
            child_config.agents.defaults.model = cfg.child_model

        semaphore = asyncio.Semaphore(max(1, cfg.max_parallel))

        async def _run_one(index: int, spec: dict[str, Any]) -> SubagentResult:
            task_text = str(spec.get("task", "")).strip()
            mode = str(spec.get("mode") or "general").strip().lower()
            if mode not in _MODES:
                mode = "general"
            read_only = mode == "explore"
            child_id = (
                f"{self._parent_session_id}.sub{self._spawn_depth + 1}-"
                f"{batch_id.removeprefix('batch-')}-{index}"
            )
            task_id = f"{batch_id}:{index}"
            async with semaphore:
                # 延迟导入打破 agent ↔ tool 的循环依赖
                from sn_agent.runtime.agent import run_task

                try:
                    result = await run_task(
                        task_text,
                        config=child_config,
                        session_id=child_id,
                        data_dir=self._data_root,
                        workspace=self._workspace,
                        max_steps=cfg.child_max_steps,
                        spawn_depth=self._spawn_depth + 1,
                        read_only=read_only,
                        parent_id=self._parent_session_id,
                        hook=None,
                    )
                    return SubagentResult(
                        task_id=task_id,
                        batch_id=batch_id,
                        index=index,
                        mode=mode,
                        session_id=child_id,
                        status=result.stop_reason,
                        conclusion=result.final_content,
                        evidence_refs=[
                            f"run:{child_id}",
                            f"run:{child_id}/history.jsonl",
                        ],
                        artifacts=[f"runs/{child_id}"],
                        verification={
                            "steps": result.steps,
                            "stop_reason": result.stop_reason,
                        },
                        unresolved_questions=(
                            [result.error] if result.error else []
                        ),
                        error=result.error,
                    )
                except Exception as exc:  # 单子代理异常不拖垮整批
                    error = f"{type(exc).__name__}: {exc}"
                    return SubagentResult(
                        task_id=task_id,
                        batch_id=batch_id,
                        index=index,
                        mode=mode,
                        session_id=child_id,
                        status="error",
                        conclusion=None,
                        evidence_refs=[f"run:{child_id}"],
                        artifacts=[f"runs/{child_id}"],
                        verification={"steps": 0, "stop_reason": "error"},
                        unresolved_questions=[error],
                        error=error,
                    )

        results = await asyncio.gather(
            *(_run_one(i + 1, spec) for i, spec in enumerate(capped))
        )
        return self._format_report(results, dropped)

    def _format_report(self, results: list[SubagentResult], dropped: int) -> str:
        lines: list[str] = [f"Spawned {len(results)} subagent(s)."]
        if dropped > 0:
            lines.append(
                f"Note: {dropped} extra task(s) were dropped "
                f"(max {self._config.tools.subagent.max_children_per_call} per call)."
            )
        for r in results:
            lines.append("")
            steps = r.verification.get("steps", 0)
            header = (
                f"--- Subagent {r.index} [{r.mode}] "
                f"({r.status}, {steps} steps) ---"
            )
            lines.append(header)
            lines.append(
                "result_json: "
                + json.dumps(asdict(r), ensure_ascii=False, separators=(",", ":"))
            )
            if r.error:
                lines.append(f"error: {r.error}")
            body = (r.conclusion or "").strip()
            lines.append(body if body else "(no final answer)")
        return "\n".join(lines)
