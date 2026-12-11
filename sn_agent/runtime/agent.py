"""Phase 0 在线行动循环入口（设计文档 3.1 / 4.2 / 第12章）。

- ``WorkingMemoryHook``：把 decision block 协议接入 AgentRunner——
  剥离历史 WM、最新 WM 作为临时 ContextItem 每轮发布（system 区块为静态
  指引，保 prompt cache）、解析失败/unsafe action 拒发、按步落 AgentStep
  与 transcript。
- ``run_task``：组装 config → provider → tools → system prompt →
  AgentRunner，一次任务一个 session（data/runs/<session-id>/）。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from sn_agent.eval.taxonomy import classify as classify_task_type
from sn_agent.harnesses.manifest import HarnessManifest, load_harness
from sn_agent.runtime.context import ContextBuilder
from sn_agent.runtime.decision_postprocess import (
    ActionRejected,
    Decision,
    check_action_safety,
    parse_decision,
)
from sn_agent.runtime.hook import (
    AgentHook,
    AgentHookContext,
    CompositeHook,
)
from sn_agent.runtime.message_origin import human_message, runtime_notice_message
from sn_agent.runtime.native_channel import SessionHost
from sn_agent.runtime.objective_progress import ObjectiveProgressSignal
from sn_agent.runtime.progress_monitor import (
    named_metric_extractor,
    scoped_progress_source_filter,
    structured_progress_extractor,
    structured_reward_signal_extractor,
)
from sn_agent.runtime.prompt_context import (
    PROJECT_INSTRUCTIONS,
    SKILL_CATALOG,
    append_context_updates,
)
from sn_agent.runtime.resource import BindingRegistry, FileLock, ResourceScope
from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
from sn_agent.runtime.skills import BUILTIN_SKILLS_DIR
from sn_agent.runtime.trace import (
    AgentStep,
    SegmentTrace,
    TraceRecorder,
    TranscriptWriter,
    classify_failure_detail,
    utc_now_iso,
)
from sn_agent.runtime.working_memory import DEFAULT_WORKING_MEMORY, WorkingMemoryStore
from sn_agent.runtime.world_state_sections import WorldStateStore, response_text
from sn_agent.tools.registry import ToolRegistry
from sn_agent.utils.redaction import redact_secrets
from sn_agent.utils.runtime import (
    build_continuation_gate_message,
)

HARNESS_DIR = Path(__file__).parent.parent / "harnesses" / "root"

# 证据引用里的 step 号可以带附带说明；只要能定位到 step:N 就认。
_STEP_REF_RE = re.compile(r"step[:\s]*(\d+)", re.IGNORECASE)
_TRANSIENT_STARTUP_DATA_MARKERS = (
    PROJECT_INSTRUCTIONS,
    SKILL_CATALOG,
    "[RUNTIME RESUME DATA",
    "[CAPABILITY ASSET DATA",
)
_LEGACY_CONTEXT_CAP = 40_000


def _effective_context_cap(value: Any, *, budget_mode: str = "fixed") -> int | None:
    """Migrate the former fixed default while preserving explicit new caps.

    Older generated configs wrote ``40000`` into the file, so changing only the
    schema default would leave existing installations on the pathological
    three-step compaction cadence forever. Fixed mode keeps that migration.
    Window mode honors every explicit positive cap, including 40000.
    """
    if budget_mode != "window" and value == _LEGACY_CONTEXT_CAP:
        return None
    return value if isinstance(value, int) and value > 0 else None


def _is_transient_startup_data(message: dict[str, Any]) -> bool:
    """Return whether a restored message is regenerated for every startup."""
    if message.get("role") != "user":
        return False
    content = str(message.get("content") or "")
    return any(marker in content for marker in _TRANSIENT_STARTUP_DATA_MARKERS)


class WorkingMemoryHook(AgentHook):
    """Working memory 全套时序（Phase 0 契约）。

    时序：before_iteration 发布独立的运行时动作统计
    → transform_assistant_text 解析并剥离 decision block（历史无结构化块）
    → before_execute_tools 覆盖更新 WM + 安全检查（失败抛 ActionRejected）
    → after_iteration 记 AgentStep（一轮 tool call 即一步；终局也记一步）。
    """

    def __init__(
        self,
        store: WorkingMemoryStore,
        recorder: TraceRecorder,
        transcript: TranscriptWriter | None = None,
        start_step: int = 0,
        segment_id_fn: Callable[[], str | None] | None = None,
        progress_signal_fn: Callable[[int], ObjectiveProgressSignal] | None = None,
        on_step_recorded: Callable[[int], None] | None = None,
    ):
        super().__init__()
        self.store = store
        self.recorder = recorder
        self.transcript = transcript
        self._next_step = start_step + 1
        self._decision: Decision | None = None
        self.segment_id_fn = segment_id_fn
        self.progress_signal_fn = progress_signal_fn
        self.on_step_recorded = on_step_recorded
        self.release_rules: dict[str, str] = {}
        self.memory_transform: Callable[[str, AgentHookContext], str] | None = None
        self.allow_legacy_model_memory = True
        # v3: the per-step snapshot is the rendered focus card (R-50); ledger
        # listeners receive every recorded AgentStep.
        self.working_memory_fn: Callable[[], str] | None = None
        self.step_listeners: list[Callable[[AgentStep], None]] = []
        # Runtime statistics supplement Action's memory; they never replace it.
        self.world_state = WorldStateStore()

    # ------------------------------------------------------------------
    # 每轮开始只重置本轮决策。动作统计继续旁路采集，但暂不注入模型上下文。
    # ------------------------------------------------------------------
    async def before_iteration(self, context: AgentHookContext) -> None:
        self._decision = None

    def transform_assistant_text(self, context: AgentHookContext, text: str) -> str:
        """解析 decision block 并从入 history 的文本中剥离（tool-call 分支）。"""
        decision = parse_decision(text)
        self._decision = decision
        # 解析失败时保留原文（无法可靠剥离；拒发由 before_execute_tools 处理）
        return decision.stripped_text if decision.parse_ok else text

    async def before_execute_tools(self, context: AgentHookContext) -> None:
        decision = self._decision
        if decision is not None and not decision.parse_ok and decision.structured_like:
            raise ActionRejected(
                "decision block 形似结构化但解析失败——请重新输出合法的 fenced JSON "
                '（{"reasoning": "..."}），然后再发起工具调用'
            )
        self._apply_memory_update(decision)
        for tc in context.tool_calls:
            reason = check_action_safety(tc.name, tc.arguments or {})
            if reason:
                raise ActionRejected(reason)

    def finalize_content(self, context: AgentHookContext, content: str | None) -> str | None:
        """终局分支（无 tool calls）：解析、更新 WM，并剥离 decision block。"""
        if not content:
            return content
        decision = parse_decision(content)
        self._decision = decision
        if decision.parse_ok:
            self._apply_memory_update(decision)
            return decision.stripped_text
        return content

    async def after_iteration(self, context: AgentHookContext) -> None:
        # 记步守卫：只有真实决策轮（有 tool calls 或产出终局）才落 AgentStep，
        # 避免 empty-retry/length-recovery/injection 路径产生垃圾步
        if not context.tool_calls and context.final_content is None:
            return
        trace_step = context.step_number or self._next_step
        self.world_state.advance(trace_step)
        if context.tool_calls:
            action = json.dumps(
                [{"tool": tc.name, "arguments": tc.arguments} for tc in context.tool_calls],
                ensure_ascii=False,
            )
            environment_response = "\n\n".join(str(r) for r in context.tool_results)
            if not any(event.get("status") == "rejected" for event in context.tool_events):
                self._observe_world_state(context.tool_calls, context.tool_results, trace_step)
        else:
            action = "final_answer"
            environment_response = ""
        environment_state = state_delta = None
        action_status = failure_category = None
        objective_progress = terminal_outcome = None
        reward_signal_confidence = None
        objective_progress_source = None
        objective_event_ids: tuple[str, ...] = ()
        objective_evidence_refs: tuple[str, ...] = ()
        outcomes = list(context.action_outcomes or [])
        if outcomes:
            failed_outcome = next(
                (outcome for outcome in outcomes if getattr(outcome, "failed", False)),
                None,
            )
            running_outcome = next(
                (outcome for outcome in outcomes if getattr(outcome, "status", None) == "running"),
                None,
            )
            action_status = (
                "failed"
                if failed_outcome is not None
                else "running"
                if running_outcome is not None
                else "success"
            )
            if failed_outcome is not None:
                failure_category = getattr(failed_outcome, "failure_kind", None)
            for outcome in outcomes:
                if getattr(outcome, "state", None) is not None:
                    environment_state = outcome.state
                if getattr(outcome, "delta", None) is not None:
                    state_delta = outcome.delta
                if getattr(outcome, "progress", None) is not None:
                    objective_progress = outcome.progress
                    reward_signal_confidence = 1.0
                    objective_progress_source = "action_outcome"
                if getattr(outcome, "evidence_refs", None):
                    objective_evidence_refs = tuple(outcome.evidence_refs)
                if getattr(outcome, "terminal_outcome", None) is not None:
                    terminal_outcome = outcome.terminal_outcome
        for result in context.tool_results:
            if not isinstance(result, dict):
                continue
            if result.get("state") is not None:
                environment_state = result["state"]
            if result.get("delta") is not None:
                state_delta = result["delta"]
            if action_status is None and result.get("status") is not None:
                action_status = result["status"]
            if failure_category is None and result.get("failure_category") is not None:
                failure_category = result["failure_category"]
            signal = structured_reward_signal_extractor(result)
            if objective_progress is None and signal.progress is not None:
                objective_progress = signal.progress
                reward_signal_confidence = signal.confidence
                objective_progress_source = "tool_result"
            if terminal_outcome is None and signal.terminal_outcome is not None:
                terminal_outcome = signal.terminal_outcome
        if context.tool_calls and self.progress_signal_fn is not None:
            goal_signal = self.progress_signal_fn(trace_step)
            # A newly completed verified goal is stronger than a tool-local
            # monotonic state counter. Preserve its goal IDs/evidence so adding
            # generic verification progress cannot hide completion events.
            if goal_signal.goal_ids and goal_signal.value is not None:
                objective_progress = goal_signal.value
                reward_signal_confidence = goal_signal.confidence
                objective_progress_source = goal_signal.source
                objective_event_ids = goal_signal.goal_ids
                objective_evidence_refs = goal_signal.evidence_refs
            elif objective_progress is None and goal_signal.value is not None:
                objective_progress = goal_signal.value
                reward_signal_confidence = goal_signal.confidence
                objective_progress_source = goal_signal.source
                objective_event_ids = goal_signal.goal_ids
                objective_evidence_refs = goal_signal.evidence_refs
            if terminal_outcome is None and goal_signal.terminal_outcome is not None:
                terminal_outcome = goal_signal.terminal_outcome
        # 从 runner 已有的 tool_events 通道派生状态/失败类别（dict 结果显式提供的优先）
        events = list(context.tool_events or [])
        if len(context.tool_calls) > 1:
            # Preserve observation boundaries for mixed control/environment
            # batches. Single-call steps already retain their complete output.
            events = [dict(event) for event in events]
            for event, result in zip(events, context.tool_results):
                event["observation"] = str(result)
        if events and action_status is None:
            action_status = "error" if any(e.get("status") == "error" for e in events) else "ok"
        if failure_category is None and action_status == "error":
            detail = next(
                (str(e.get("detail", "")) for e in events if e.get("status") == "error"), ""
            )
            failure_category = classify_failure_detail(detail)
        decision = self._decision
        context.step_number = trace_step
        context.segment_id = self.segment_id_fn() if self.segment_id_fn else None
        context.objective_progress = objective_progress
        context.objective_progress_confidence = float(reward_signal_confidence or 0.0)
        context.objective_progress_source = objective_progress_source
        context.objective_event_ids = objective_event_ids
        context.objective_evidence_refs = objective_evidence_refs
        context.terminal_outcome = terminal_outcome
        step = AgentStep(
            step=trace_step,
            timestamp=utc_now_iso(),
            action=action,
            reasoning=(decision.reasoning if decision and decision.reasoning else ""),
            working_memory="",
            environment_response=environment_response,
            segment_id=context.segment_id,
            environment_state=environment_state,
            state_delta=state_delta,
            action_status=action_status,
            failure_category=failure_category,
            objective_progress=objective_progress,
            terminal_outcome=terminal_outcome,
            reward_signal_confidence=reward_signal_confidence,
            objective_progress_source=objective_progress_source,
            objective_event_ids=objective_event_ids,
            objective_evidence_refs=objective_evidence_refs,
            task_epoch=getattr(context, "task_epoch", None),
            decision_context=getattr(context, "decision_context", None),
            tool_events=events or None,
            model=context.model,
            duration_ms=context.llm_duration_ms,
            usage=dict(context.usage) if context.usage else None,
        )
        step.working_memory = self.store.current
        if self.working_memory_fn is not None:
            try:
                step.working_memory = self.working_memory_fn()
            except Exception:  # noqa: BLE001 - a trace snapshot must not stop the run
                logger.exception("Could not render focus snapshot for step {}", step.step)
        if self.memory_transform is not None:
            step.working_memory = self.memory_transform(step.working_memory, context)
        visible = "\n".join(
            str(message.get("content") or "") for message in context.decision_context or []
            if message.get("role") == "system" or str(message.get("content") or "").startswith("[TASK STATE]")
        )
        step.exposed_rule_ids = tuple(sorted(
            rid for rid, content in self.release_rules.items() if content and content in visible
        ))
        self.recorder.append_step(step)
        if self.on_step_recorded is not None:
            try:
                self.on_step_recorded(step.step)
            except Exception:
                logger.exception("Failed to update live session metadata at step {}", step.step)
        self.store.update(step.working_memory, step=step.step)
        for listener in self.step_listeners:
            listener(step)
        self._next_step = max(self._next_step, trace_step + 1)
        self._decision = None
        if self.transcript:
            self.transcript.write(
                "assistant",
                f"reasoning: {step.reasoning}\naction: {action}"
                + (f"\nfinal: {context.final_content}" if context.final_content else ""),
            )
            if environment_response:
                self.transcript.write("environment", environment_response)

    def _observe_world_state(self, tool_calls: Any, tool_results: Any, step: int) -> None:
        """更新独立动作统计，不写入 Action 的工作记忆或步骤记忆快照。

        失败一律吞掉：工作记忆是旁路，绝不能影响记步与执行。
        """

        try:
            # 回执要先去掉运行时现造的句柄，否则「同一个回应」永远测不出来。
            for call, result in zip(tool_calls or [], tool_results or []):
                arguments = getattr(call, "arguments", None)
                if not isinstance(arguments, dict):
                    continue
                command = str(
                    arguments.get("text")
                    or arguments.get("command")
                    or arguments.get("chars")
                    or ""
                ).strip()
                if command:
                    self.world_state.observe(
                        command=command, response=response_text(result), step=step
                    )
        except Exception:  # noqa: BLE001 - 旁路失败不得影响主流程
            logger.exception("更新运行时动作统计失败")

    def _apply_memory_update(self, decision: Decision | None) -> None:
        # Legacy compatibility: old prompts/models may still emit working_memory.
        if self.allow_legacy_model_memory and decision and decision.parse_ok and decision.working_memory:
            self.store.update(decision.working_memory, step=self._next_step)


@dataclass(slots=True)
class TaskResult:
    """一次任务执行的结果。"""

    final_content: str | None
    session_id: str
    run_dir: Path
    steps: int
    stop_reason: str = "completed"
    task_outcome: str = "unverified"
    error: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


def _load_harness() -> tuple[HarnessManifest, str]:
    """读取并校验 root harness 的 manifest 与 DECISION_SYSTEM_BASE。"""
    return load_harness(HARNESS_DIR)


def _summarize_failed_tools(tool_events: list[dict], top_n: int = 5) -> list[dict]:
    """聚合工具错误事件为 top-N 摘要 [{name, detail, count}]（观察链的细粒度错误签名）。"""
    groups: dict[tuple[str, str], int] = {}
    for ev in tool_events:
        if ev.get("status") != "error":
            continue
        key = (str(ev.get("name", "")), str(ev.get("detail", ""))[:120])
        groups[key] = groups.get(key, 0) + 1
    ranked = sorted(groups.items(), key=lambda kv: -kv[1])[:top_n]
    return [{"name": n, "detail": d, "count": c} for (n, d), c in ranked]


def _register_tools(
    registry: ToolRegistry,
    config: Any,
    project_dir: Path,
    workspace: Path,
    *,
    shared_workspace: Path | None = None,
    data_root: Path,
    session_id: str,
    spawn_depth: int = 0,
    read_only: bool = False,
    evaluation_mode: bool = False,
) -> None:
    """按配置注册内置工具（对应 harness manifest 的 tools 列表）。

    read_only：explore 子代理只读，跳过写盘/执行类工具（Write/Edit/Notebook/Exec）。
    spawn_depth：当前嵌套深度；仅当子代理配置开启且未达 max_depth 时注册 spawn 工具，
    防止 fork 炸弹（子代理默认拿不到 spawn，除非 max_depth 放宽）。
    """
    from sn_agent.tools.implementations.filesystem import (
        EditFileTool,
        ListDirTool,
        ReadFileTool,
        WriteFileTool,
    )
    from sn_agent.tools.implementations.notebook import NotebookEditTool
    from sn_agent.tools.implementations.search import GlobTool, GrepTool
    from sn_agent.tools.implementations.shell import ExecTool, WriteStdinTool
    from sn_agent.tools.implementations.task_plan import TaskPlanTool

    tools_cfg = config.tools
    exec_cfg = tools_cfg.exec
    allowed_dir = project_dir if (tools_cfg.restrict_to_workspace or exec_cfg.sandbox) else None
    # 配置级放行目录（tools.allowedDirs）：与 workspace 同级的目录锚点，
    # 读、写、exec 三类工具同步生效
    cfg_allowed = [Path(d).expanduser().resolve() for d in tools_cfg.allowed_dirs]
    # 共享沉淀区**只读**：历史脚本与技能仍可复用，但新产出一律落在本 run 的
    # 私有 workspace。写入家一旦是共享的，凭据这类活资源句柄就会被下一个实例
    # 直接取用——实证里的污染链正是这么形成的。
    shared = [shared_workspace] if shared_workspace and shared_workspace != workspace else []
    extra_read = (
        [BUILTIN_SKILLS_DIR, workspace, *shared, *cfg_allowed] if allowed_dir else None
    )

    # 写类工具只放行本 run 的私有 workspace；builtin skills 与共享区保持只读
    extra_write = [workspace, *cfg_allowed] if allowed_dir else None

    registry.register(
        ReadFileTool(workspace=project_dir, allowed_dir=allowed_dir, extra_allowed_dirs=extra_read)
    )
    # 只读类工具：explore 子代理也可用
    for cls in (ListDirTool, GlobTool, GrepTool):
        registry.register(
            cls(workspace=project_dir, allowed_dir=allowed_dir, extra_allowed_dirs=extra_read)
        )
    # web 检索/抓取：同为只读，explore（调研角色）子代理也可用。
    # 网络出口按显式配置开启（schema 默认 False），不随升级自动获得。
    # 停滞恢复提示会指示模型改用 web_search 换路（utils/runtime.py），
    # 关闭时那条建议指向一个不存在的出口——两者应保持一致。
    web_cfg = tools_cfg.web
    if web_cfg.enable:
        from sn_agent.tools.implementations.web import WebFetchTool, WebSearchTool

        registry.register(WebSearchTool(config=web_cfg.search, proxy=web_cfg.proxy))
        registry.register(WebFetchTool(proxy=web_cfg.proxy))
    # 写盘类工具：read_only（explore）子代理跳过
    if not read_only:
        for cls in (WriteFileTool, EditFileTool, NotebookEditTool):
            registry.register(
                cls(workspace=project_dir, allowed_dir=allowed_dir, extra_allowed_dirs=extra_write)
            )
    execution_kernel = None
    if not read_only and exec_cfg.enable:
        from sn_agent.runtime.execution_kernel import ExecutionKernel

        execution_kernel = ExecutionKernel(max_processes=exec_cfg.max_processes)
    if exec_cfg.enable and not read_only:
        exec_tool = ExecTool(
            working_dir=str(project_dir),
            timeout=exec_cfg.timeout,
            restrict_to_workspace=tools_cfg.restrict_to_workspace,
            sandbox=exec_cfg.sandbox,
            path_append=exec_cfg.path_append,
            allowed_env_keys=exec_cfg.allowed_env_keys,
            extra_allowed_dirs=[
                str(workspace), *(str(d) for d in shared),
                *(str(d) for d in cfg_allowed),
            ],
            kernel=execution_kernel,
            owns_kernel=True,
            watch_dir=str(workspace),
        )
        registry.register(exec_tool)
        registry.register(WriteStdinTool(execution_kernel))
        if tools_cfg.python.enable:
            from sn_agent.runtime.python_kernel import PythonKernel
            from sn_agent.tools.implementations.python_tool import PythonTool

            def python_env() -> dict[str, str]:
                env = exec_tool._build_env()
                # Helper scripts the task writes under workspace/scripts import like modules;
                # a PYTHONPATH the configuration passes through stays after them.
                env["PYTHONPATH"] = os.pathsep.join(
                    part for part in (str(workspace / "scripts"), str(workspace), env.get("PYTHONPATH", ""))
                    if part
                )
                if exec_cfg.path_append:
                    base = env.get("PATH") or os.environ.get("PATH", os.defpath)
                    env["PATH"] = base + os.pathsep + exec_cfg.path_append
                return env

            registry.register(PythonTool(PythonKernel(
                cwd=str(workspace), build_env=python_env, sandbox=exec_cfg.sandbox,
                tool_registry=registry,
            )))
    if not read_only:
        from sn_agent.runtime.capability_activation import (
            CapabilityInstallContext,
            available_runtime_capabilities,
        )

        capability_context = CapabilityInstallContext(
            config=config,
            registry=registry,
            project_dir=project_dir,
            run_dir=data_root / "runs" / session_id,
            assets_data_root=data_root,
        )
        for capability in available_runtime_capabilities():
            if capability.enabled(config):
                capability.install(capability_context)
    registry.register(TaskPlanTool())

    # spawn 子代理工具：opt-in + 深度闸门（子代理默认无 spawn，防 fork 炸弹）
    subagent_cfg = tools_cfg.subagent
    if not evaluation_mode and subagent_cfg.enable and spawn_depth < subagent_cfg.max_depth:
        from sn_agent.tools.implementations.subagent import SpawnTool

        registry.register(
            SpawnTool(
                config=config,
                project_dir=project_dir,
                workspace=workspace,
                data_root=data_root,
                parent_session_id=session_id,
                spawn_depth=spawn_depth,
            )
        )


class AgentSession:
    """可多轮复用的会话：一次 ``create``，多次 ``send``，最后 ``close``。

    进程内保留完整消息历史（``self.messages``），跨轮真对话；
    WM 区块每轮由 WorkingMemoryHook 原地重写，step 编号跨轮连续递增。
    """

    def __init__(self) -> None:
        # 实例只能经 create() 构造，这里仅声明属性
        self.config: Any = None
        self.session_id: str = ""
        self.run_dir: Path = Path()
        self._run_lock: FileLock | None = None
        # 有状态资源的对象作用域。没有适配器登记绑定时全链路静默，
        # 普通开发/检索任务不因此多出任何门槛。
        self.resource_scope: ResourceScope | None = None
        self.store: WorkingMemoryStore | None = None
        self.recorder: TraceRecorder | None = None
        self.transcript: TranscriptWriter | None = None
        self.io_recorder: Any = None  # LLMIORecorder | None（默认关 = None，零开销）
        self._usage_monitor: Any = None  # 不含正文的 LLM 用量台账（仅根会话）
        self.registry: ToolRegistry | None = None
        self.messages: list[dict[str, Any]] = []
        self._provider: Any = None
        self._mcp_stacks: dict = {}
        self._session_meta: dict[str, Any] = {}
        self._max_steps: int | None = None
        self._hook: AgentHook | None = None
        self._project_dir: Path = Path()
        self._turns: int = 0
        self._goal_context_enabled: bool = False
        self._base_hook: AgentHook | None = None
        self._goal_installed: bool = False
        self._goal_driver: Any = None
        self._goal_controlled: bool = False
        self.execution_mode: str = "goal_action"
        self._native_host = SessionHost()
        self._direct_send_lock = asyncio.Lock()
        self._action_review: Any = None
        self._goal_send_callbacks: dict[str, Any] = {}
        self._goal_token_remaining: int | None = None
        self._last_action_iterations: int = 0
        self._assets_data_root: Path = Path()
        self._release_stage: str = "stable"
        self._resume: bool = False
        self._resumed_terminal_status: str | None = None
        self._goal_runtime: Any = None
        self._goal_loop: Any = None
        self._active_segment: SegmentTrace | None = None
        self._plan_goal_ids: dict[str, str] = {}  # 已同步到 goal 树的计划步骤（文本→goal_id）
        self._plan_goal_bridge: Any | None = None
        self._wm_hook: WorkingMemoryHook | None = None
        self._experience_fn: Any | None = None
        self._ledger: Any | None = None
        self._world_memory: Any | None = None
        self._checkpoint_store: Any = None
        self._kernel: Any = None
        self._read_only: bool = False
        self._evaluation_mode: bool = False
        self._runtime_capabilities: set[str] = set()
        self._completion_contract: Any | None = None
        self._verification_queue: Any | None = None
        self._goal_dashboard: Any = None
        self.goal_dashboard_url: str = ""
        # 已验证目标完成的单调计数器，喂轨迹的 objective_progress。
        self._objective_progress: Any | None = None
        # Opt-in context-research sidecars.
        self._context_engine: Any | None = None
        self._context_builder: ContextBuilder | None = None

    @classmethod
    async def create(
        cls,
        *,
        config: Any | None = None,
        session_id: str | None = None,
        resume: bool = False,
        data_dir: str | Path | None = None,
        assets_data_dir: str | Path | None = None,
        release_stage: str = "stable",
        max_steps: int | None = None,
        hook: AgentHook | None = None,
        extra_system_rules: str | None = None,
        workspace: str | Path | None = None,
        spawn_depth: int = 0,
        read_only: bool = False,
        parent_id: str | None = None,
        enable_goal_dashboard: bool = False,
        evaluation_mode: bool = False,
        execution_mode: str | None = None,
    ) -> AgentSession:
        """组装 config → provider → tools → system prompt → hooks，写 session.json。

        resume 语义：只恢复 working memory 与 step 编号，不重放消息历史。
        Goal Context 只在 goal_action 模式启用。
        spawn_depth/read_only/parent_id：子代理血缘与能力边界（根 agent 用默认值，零回归）。
        """
        if config is None:
            from sn_agent.config.loader import load_config

            config = load_config()
        from sn_agent.runtime.build_identity import build_identity, native_host_digest

        # Fail a missing/incompatible installation before acquiring the run or resource leases.
        host_digest = await asyncio.to_thread(native_host_digest)
        defaults = config.agents.defaults
        data_root = Path(data_dir or defaults.data_dir).expanduser()
        assets_data_root = Path(assets_data_dir or data_root).expanduser()
        evolution_enabled = bool(getattr(getattr(config, "evolution", None), "enable", False))
        from sn_agent.evolver.deployer import RELEASE_STAGES, bundle_hash, channel_version

        requested_release_stage = release_stage
        if evolution_enabled:
            pinned_version = (
                channel_version(assets_data_root, release_stage)
                if release_stage in RELEASE_STAGES else release_stage
            )
            release_stage = pinned_version or "unreleased"
        else:
            pinned_version = None
            release_stage = "unreleased"
        if session_id is None:
            session_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        if evolution_enabled and not evaluation_mode and requested_release_stage == "canary":
            from sn_agent.evolver.canary import admit
            pinned_version = admit(assets_data_root, session_id)
            release_stage = pinned_version
        run_dir = data_root / "runs" / session_id
        # run 独占：必须在恢复记忆或写入轨迹之前取得，否则两个进程会各自读到一份
        # 旧快照再交替覆写同一份 history/checkpoints。只读会话不写轨迹，不参与竞争。
        # 锁随会话生命周期持有，在 close() 里回收完子进程之后才释放。
        run_lock: FileLock | None = None
        if not read_only:
            run_lock = FileLock(
                data_root / "runs" / ".locks" / f"{session_id}.lock",
                subject=f"run {session_id}",
            )
            run_lock.acquire()
        resource_scope = ResourceScope(
            BindingRegistry(run_dir / "runtime" / "bindings.json")
        )
        private_assets = run_dir / "workspace"
        private_tools = private_assets / "tools"
        private_skills = private_assets / "skills"
        restored_capabilities: set[str] = set()
        previous_meta: dict[str, Any] = {}
        if resume:
            try:
                previous_meta = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
                restored_capabilities = {
                    str(item) for item in previous_meta.get("runtime_capabilities", [])
                }
            except (OSError, json.JSONDecodeError, TypeError):
                restored_capabilities = set()
                previous_meta = {}

        persisted_mode = str(previous_meta.get("execution_mode") or "goal_action")
        resolved_mode = persisted_mode if resume and execution_mode is None else (execution_mode or "goal_action")
        if resolved_mode not in {"goal_action", "action_only"}:
            if run_lock is not None:
                run_lock.release()
            raise ValueError(f"unknown execution_mode: {resolved_mode}")
        if resume and resolved_mode != persisted_mode:
            if run_lock is not None:
                run_lock.release()
            raise ValueError(
                f"session execution_mode is {persisted_mode}; cannot resume as {resolved_mode}"
            )
        goal_context_enabled = resolved_mode == "goal_action"
        from sn_agent.runtime.ledger.store import LEDGER_SNAPSHOT

        if resume and not (run_dir / LEDGER_SNAPSHOT).exists() and any(
            (run_dir / name).exists() for name in ("history.jsonl", "memory.md")
        ):
            # R-52: v2 runs stay readable but cannot continue under v3.
            if run_lock is not None:
                run_lock.release()
            raise ValueError(
                "该 run 由上下文框架 v2 创建，v3 不支持续跑；可在看板中只读查看。"
            )

        if resume:
            current_wm, max_step = WorkingMemoryStore.recover(run_dir)
            if current_wm == DEFAULT_WORKING_MEMORY:
                from sn_agent.runtime.checkpoint import CheckpointStore

                checkpoint = CheckpointStore(run_dir).latest()
                if checkpoint and checkpoint.working_memory.strip():
                    current_wm = checkpoint.working_memory
        else:
            current_wm, max_step = DEFAULT_WORKING_MEMORY, 0
        store = WorkingMemoryStore(run_dir, current=current_wm)
        recorder = TraceRecorder(run_dir)
        transcript = TranscriptWriter(data_root / "transcripts", session_id)

        # LLM I/O 原始级日志（默认关，独立隔离存储）。单一开关：config.logging.llm_trace.enabled。
        # 任何初始化异常都被吞掉并降级为 None——绝不影响任务执行。
        io_recorder = None
        try:
            _lt = config.logging.llm_trace
            if _lt.enabled:
                from sn_agent.runtime.llm_io_recorder import LLMIORecorder

                io_recorder = LLMIORecorder(
                    session_id,
                    base_dir=data_root / "llm_io",
                    max_field_bytes=_lt.max_field_bytes,
                    record_tools=_lt.record_tools,
                )
        except Exception as exc:  # noqa: BLE001 - 遥测旁路，失败不影响主流程
            logger.debug("llm_io 记录器初始化失败(忽略): {}", exc)

        # 轨迹层 OTel 导出（默认关，可选依赖）。与上面同纪律：初始化失败即降级，
        # 绝不影响任务执行。启用后 TraceRecorder 落盘时旁挂一路 span。
        try:
            _otel_cfg = config.logging.otel
            if _otel_cfg.enabled:
                from sn_agent.runtime import otel as _otel

                _otel.configure(
                    enabled=True,
                    service_name=_otel_cfg.service_name,
                    endpoint=_otel_cfg.endpoint,
                )
        except Exception as exc:  # noqa: BLE001 - 遥测旁路，失败不影响主流程
            logger.debug("OTel 初始化失败(忽略): {}", exc)
            io_recorder = None

        from sn_agent.runtime.providers.factory import (
            apply_short_request_timeout,
            make_provider,
        )

        provider = make_provider(config)
        usage_monitor = None
        # 根会话总是记录用量；看板只是展示入口，不开看板的运行同样留有台账。
        # 记录器只做非阻塞入队，落盘与历史回填都在后台线程，不占主链路。
        if spawn_depth == 0 and not evaluation_mode:
            try:
                from sn_agent.runtime.llm_usage_monitor import LLMUsageRecorder

                usage_monitor = LLMUsageRecorder(run_dir)
                provider.usage_monitor = usage_monitor
            except Exception as exc:  # noqa: BLE001 - 遥测旁路不能阻断会话创建
                logger.debug("LLM 用量监控初始化失败(忽略): {}", exc)
        # 评测模式（gate 真跑）用短超时：这是进化旁路，一次上游挂起按 SDK 默认要等
        # 600s 才超时、再走 1/2/4s 重试，最坏一步耗掉半小时（实测卡住 7 分钟仍未
        # 触发超时）。正常任务执行仍用默认值——用户任务不该被腰斩。
        if evaluation_mode:
            apply_short_request_timeout(provider)

        # 共享沉淀区：历史产出仍然可读、可复用，但**不再是写入家**。实证里正是
        # 它把一个 run 的活凭据递给了并发实例——对方只是执行了「先看看工作区里有
        # 什么沉淀」这个完全合理的第一步。
        shared_workspace = Path(workspace or defaults.workspace).expanduser()
        shared_workspace.mkdir(parents=True, exist_ok=True)
        # 评测模式保持原语义：project_dir 即配置的 workspace，落盘位置不变。
        if evaluation_mode:
            workspace = shared_workspace
            project_dir = shared_workspace
        else:
            workspace = run_dir / "workspace"
            project_dir = Path.cwd()
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "scripts").mkdir(parents=True, exist_ok=True)  # 临时脚本固定家

        registry = ToolRegistry()
        registry.external_tasks.set_state_path(
            run_dir / "external_tasks.json",
            load=resume,
        )
        registry.runtime_facts.set_state_path(
            run_dir / "runtime_facts.json",
            load=resume,
        )
        _register_tools(
            registry,
            config,
            project_dir,
            workspace,
            shared_workspace=shared_workspace,
            data_root=data_root,
            session_id=session_id,
            spawn_depth=spawn_depth,
            read_only=read_only,
            evaluation_mode=evaluation_mode,
        )
        verification_queue = None
        if not read_only and not evaluation_mode:
            from sn_agent.runtime.evidence_verifier import verify_step_references
            from sn_agent.runtime.verification import VerificationQueue
            from sn_agent.tools.implementations.verification import VerificationTool

            verification_queue = VerificationQueue(run_dir / "verification_candidates.json")

            def verify_candidate_refs(
                values: list[str],
                *,
                allow_failed: bool = False,
                claim: str | None = None,
            ) -> tuple[str, ...]:
                # 从任意位置抽 step:N。严格要求整串等于 "step:N" 时，模型写的
                # "step:35 (grep ... 实战经验：0)" 会被静默丢弃——它其实指对了步。
                step_numbers = [
                    int(match.group(1))
                    for value in values
                    if (match := _STEP_REF_RE.search(str(value)))
                ]
                return verify_step_references(
                    recorder,
                    step_numbers,
                    before_step=recorder.max_step_number() + 1,
                    allow_failed=allow_failed,
                    claim=claim,
                ).references

            registry.register(
                VerificationTool(
                    verification_queue,
                    evidence_verifier=verify_candidate_refs,
                    evidence_horizon=recorder.max_step_number,
                    argument_normalizer=registry.normalized_arguments,
                    argument_preparer=registry.prepare_call,
                )
            )
        # MCP 连接栈：早建、共享——启动连接、运行时 mcp_connect、session 清理都用同一个
        # dict，运行时新连的服务器才能在 session 结束时一并关闭。
        mcp_stacks: dict = {}
        # 运行时自建 skill：落盘目录与 ContextBuilder 的 runtime skill 根一致（assets_data_root/skills）
        if not read_only and not evaluation_mode:
            from sn_agent.tools.implementations.define_tool import (
                DefineToolTool,
                load_custom_tools,
            )
            from sn_agent.tools.implementations.mcp import McpConnectTool
            from sn_agent.tools.implementations.skill import SkillTool

            # 本 run 自产的工具与技能落在私有目录：它们是 evolver 分级发布里的
            # unreleased 层，晋级仍走 release bundle，不新增第二套发布通道。
            # 共享池只读加载，避免一个 run 的半成品（含活资源句柄）被另一个 run
            # 直接取用——实证里正是共享目录把活凭据递给了并发实例。
            registry.register(
                SkillTool(
                    private_skills,
                    workspace=workspace,
                    project_dir=project_dir,
                )
            )
            # 新工具写入本 run 私有目录，同时保留上下文能力激活回调。
            from sn_agent.runtime.tool_visibility import visibility_state
            registry.register(DefineToolTool(
                registry, private_tools,
                activation_fn=lambda name, source: visibility_state(
                    run_dir / "capability_runtime_state.json",
                    epoch=1,
                    step=recorder.max_step_number() + 1,
                    ttl=32,
                    activate=[name], source=source,
                    persist=False),
            ))
            load_custom_tools(registry, private_tools)
            load_custom_tools(registry, assets_data_root / "tools")
            # 运行时动态连 MCP 服务器：连接栈并入共享 mcp_stacks，session 结束统一清理
            registry.register(McpConnectTool(registry, mcp_stacks))
        if restored_capabilities and not read_only:
            from sn_agent.runtime.capability_activation import (
                CapabilityInstallContext,
                resolve_runtime_capability,
            )

            capability_context = CapabilityInstallContext(
                config=config,
                registry=registry,
                project_dir=project_dir,
                run_dir=run_dir,
                assets_data_root=assets_data_root,
                resource_scope=resource_scope,
            )
            for capability_name in restored_capabilities:
                capability = resolve_runtime_capability(capability_name)
                if capability is not None:
                    capability.install(capability_context)
        if config.tools.mcp_servers:
            from sn_agent.tools.implementations.mcp import connect_mcp_servers

            # merge 而非重赋值：保持与 mcp_connect 工具持有的同一 dict 引用
            mcp_stacks.update(await connect_mcp_servers(config.tools.mcp_servers, registry))

        world_memory = None
        if not read_only and not evaluation_mode and spawn_depth == 0 and config.world_memory.enabled:
            # Long-term world memory replaces task memory: Action no longer writes memory.
            from sn_agent.runtime.world_memory.service import WorldMemory, WorldQueryTool

            world_memory = WorldMemory(
                project_dir / config.world_memory.root, run_dir.name,
                # The server comes from the user's words, registered as ledger anchors later.
                lambda: " ".join(a["text"] for a in session._ledger.state["anchor"])
                if getattr(session, "_ledger", None) is not None else "",
                scope=config.world_memory.scope,
            )
            world_memory.log_path = run_dir / "memory_retrievals.jsonl"
            registry.register(WorldQueryTool(world_memory))

        manifest, decision_base = _load_harness()
        if resolved_mode == "action_only":
            decision_base = decision_base.replace(
                "重要变化主动与 Goal 讨论。",
                "重要变化应结合真实回执自行调整执行方案。",

            )
        release_skills = None
        if evolution_enabled:
            from sn_agent.evolver.deployer import release_skills_path

            release_skills = release_skills_path(assets_data_root, release_stage)
        # agent 运行时自建 skill 的落盘目录，挂进 skill 根 → 下个 run 自动加载
        runtime_skills = assets_data_root / "skills"
        # 顺序即优先级（SkillsLoader 取首个命中）：本 run 自产 → 已发布 → 共享池。
        # 共享区的 skills 原本是 ContextBuilder 的 workspace_skills（一等技能源）。
        # 写入家转私有后它不再自动成为技能根，必须显式补回，否则「复用已有技能」
        # 这项能力会随私有化一起消失。
        shared_skills = shared_workspace / "skills"
        skill_roots = [
            r for r in (private_skills, release_skills, runtime_skills, shared_skills)
            if r and r != workspace / "skills"
        ]
        builder = ContextBuilder(
            workspace,
            timezone=defaults.timezone,
            disabled_skills=defaults.disabled_skills,
            project_dir=project_dir,
            additional_skill_roots=skill_roots or None,
            available_tools=set(registry.tool_names),
        )
        # 传 channel="cli"：本运行时的输出面向终端（CLI/REPL），模板据此给出
        # 「少用 markdown 标题与表格」的格式提示。此前不传 → channel 为空 →
        # 模板里所有 Format Hint 分支都不命中，这条提示从未真正到达模型。
        system_prompt = builder.build_system_prompt(channel="cli") + "\n\n---\n\n" + decision_base
        from sn_agent.runtime.capability_activation import available_runtime_capabilities

        for capability in available_runtime_capabilities():
            if registry.has(capability.name) and capability.prompt is not None:
                system_prompt += "\n\n---\n\n" + capability.prompt()
        if config.tools.python.mcp_code_mode and registry.has("python"):
            from sn_agent.runtime.python_mcp_bridge import format_mcp_code_mode_prompt

            registry.set_mcp_code_mode(True)
            mcp_code_prompt = format_mcp_code_mode_prompt(registry)
            if mcp_code_prompt:
                system_prompt += "\n\n---\n\n" + mcp_code_prompt
        startup_context_messages: list[dict[str, str]] = builder.build_session_context()

        # 续跑简报（纯附加，仅 resume）：resume 只恢复 WM 摘要、丢历史，导致累积发现全丢、
        # 从头重探。从 history 蒸馏"已完成/已做过"作为非特权数据注入，避免重复劳动。
        if resume:
            from sn_agent.runtime.resume_brief import build_resume_brief

            brief = build_resume_brief(recorder.read_steps())
            if brief:
                startup_context_messages.append({"role": "user", "content": brief})

        # 可复用资产简报（纯附加，每次 run）：workspace 沉淀脚本无索引会被反复
        # 重探/重写副本，开局以非特权数据注入有上限的脚本清单，引导复用/参数化。
        from sn_agent.runtime.asset_brief import build_script_inventory

        inventory = build_script_inventory(
            workspace,
            skills_root=runtime_skills,
            project_dir=project_dir,
            shared_workspace=shared_workspace,
        )
        if inventory:
            startup_context_messages.append({"role": "user", "content": inventory})

        # 部署规则由状态视图的“适用经验”栏按 Coord 注入（v3），避免
        # deployed_rules.md 同时进入 system prompt 造成重复和控制权分叉。
        _experiment_rules = (extra_system_rules or "").strip()
        if _experiment_rules and goal_context_enabled:
            system_prompt += (
                f"\n\n---\n\n[EXPERIMENT RULES]\n{_experiment_rules}\n[/EXPERIMENT RULES]"
            )

        # Explicit experiment rules are applied after mode-specific prompt
        # preparation so user-provided overrides are never silently removed.
        if _experiment_rules and not goal_context_enabled:
            system_prompt += (
                f"\n\n---\n\n[EXPERIMENT RULES]\n{_experiment_rules}\n[/EXPERIMENT RULES]"
            )

        # 已验证目标完成 → 轨迹 objective_progress。只在可变的根会话里累计：
        # 只读与子代理轨迹归父会话，不独立推进这个计数器。
        objective_progress = None
        if goal_context_enabled and not read_only and spawn_depth == 0:
            from sn_agent.runtime.objective_progress import ObjectiveProgressBridge

            objective_progress = ObjectiveProgressBridge()
        wm_hook = WorkingMemoryHook(
            store,
            recorder,
            transcript,
            start_step=max_step,
            progress_signal_fn=(
                objective_progress.signal_for_step if objective_progress is not None else None
            ),
        )
        hook_chain: list[AgentHook] = [wm_hook]
        if hook is not None:
            hook_chain.append(hook)
        combined: AgentHook = hook_chain[0] if len(hook_chain) == 1 else CompositeHook(hook_chain)

        session = cls()
        session._usage_monitor = usage_monitor
        session.config = config
        session.session_id = session_id
        session.run_dir = run_dir
        session._run_lock = run_lock
        session.resource_scope = resource_scope
        session.store = store
        session.recorder = recorder
        session.transcript = transcript
        session.io_recorder = io_recorder
        session.registry = registry
        session.messages = [
            {"role": "system", "content": system_prompt},
            *startup_context_messages,
        ]
        session._provider = provider
        session._mcp_stacks = mcp_stacks
        session._max_steps = max_steps
        session._hook = combined
        session._goal_context_enabled = goal_context_enabled
        session.execution_mode = resolved_mode
        session._base_hook = combined
        session._project_dir = project_dir
        session._assets_data_root = assets_data_root
        session._release_stage = release_stage
        if resolved_mode == "action_only":
            from sn_agent.runtime.action_only import DirectActionHook

            session._hook = CompositeHook([combined, DirectActionHook(session)])
            session._base_hook = session._hook
        session._resume = resume
        session._resumed_terminal_status = str(previous_meta.get("status") or "") if resume else None
        session._turns = int(previous_meta.get("turns", 0)) if resume else 0
        session._wm_hook = wm_hook
        if evolution_enabled:
            from sn_agent.evolver.deployer import recipes_store_path
            from sn_agent.runtime.fragment_store import FragmentStore

            wm_hook.release_rules = {
                recipe.chunk.chunk_id: recipe.chunk.fix_text
                for recipe in FragmentStore.load(recipes_store_path(assets_data_root, release_stage)).all_recipes()
                if recipe.chunk is not None
            }
        else:
            wm_hook.release_rules = {}
        session._world_memory = world_memory
        session._read_only = read_only
        session._evaluation_mode = evaluation_mode
        session._runtime_capabilities = set(restored_capabilities)
        from sn_agent.runtime.completion_contract import CompletionContract

        session._completion_contract = (
            CompletionContract.from_dict(previous_meta.get("completion_contract"))
            if resume
            else None
        )
        session._verification_queue = verification_queue
        session._objective_progress = objective_progress
        session._context_builder = builder
        for capability in available_runtime_capabilities():
            if registry.has(capability.name):
                session._runtime_capabilities.add(capability.name)
        from sn_agent.runtime.checkpoint import CheckpointStore
        from sn_agent.runtime.events import EventStore
        from sn_agent.runtime.kernel import AgentKernel

        session._checkpoint_store = CheckpointStore(run_dir)
        event_store = EventStore(
            run_dir / "events.jsonl",
            session_id,
            parent_run_id=parent_id,
        )
        session._kernel = AgentKernel(
            session_id,
            event_store=event_store,
            parent_run_id=parent_id,
        )
        # Context governance v3 (docs/context-governance-v3/prd.md): one task
        # state ledger per run, projected by the focus compiler on every request.
        from sn_agent.runtime.context_resource import ResourceStore
        from sn_agent.runtime.focus_context import FocusContextCompiler, FocusSources
        from sn_agent.runtime.ledger.hook import LedgerHook, build_ledger_stack, goal_view_for
        from sn_agent.tools.implementations.context_resource import ContextResourceReadTool

        resources = ResourceStore(run_dir)
        ledger_stack = build_ledger_stack(session, config=config, provider=provider,
                                          run_dir=run_dir, resources=resources)
        session._ledger = ledger_stack.store
        if world_memory is not None:
            world_memory.start_wire()  # a resumed run's anchors name its server (fresh runs: at bind)
        session._ledger_stack = ledger_stack
        ledger_hook = LedgerHook(session, ledger_stack)
        session._ledger_hook = ledger_hook
        wm_hook.step_listeners.append(ledger_hook.on_step)
        from sn_agent.runtime.ledger.render import render_focus_card

        wm_hook.working_memory_fn = lambda: render_focus_card(ledger_stack.store.state, goal_view_for(session))
        session._hook = CompositeHook([session._hook, ledger_hook])
        session._base_hook = session._hook
        session._context_engine = FocusContextCompiler(
            provider=provider,
            store=ledger_stack.store,
            config=config.context_governance,
            run_dir=run_dir,
            sources=FocusSources(
                goal_view=lambda: goal_view_for(session),
                experience=lambda goal: (
                    session._experience_fn(goal) if session._experience_fn is not None else ""
                ),
                world=lambda goal: world_memory.knowledge_for(goal) if world_memory is not None else "",
            ),
            scheduler=ledger_stack.scheduler,
            world_ratio=config.world_memory.state_view_ratio,
        )
        registry.register(ContextResourceReadTool(resources, history=ledger_stack.history))
        if resume:
            restored_messages = session._context_engine.restore_messages()
            if restored_messages:
                session.messages = [
                    session.messages[0],
                    *(dict(m) for m in restored_messages if not _is_transient_startup_data(m)),
                    *startup_context_messages,
                ]
        session._session_meta = {
            "build_identity": build_identity(config, registry.get_definitions(), host_digest=host_digest),
            "goal_handoff": (
                bool(previous_meta.get("goal_handoff")) if resume else True
            ) if resolved_mode == "goal_action" else False,
            "execution_mode": resolved_mode,
            "release_version": pinned_version,
            "release_hash": bundle_hash(assets_data_root, pinned_version),
            "session_id": session_id,
            "schema_version": 2,  # trace schema：2 = step 级遥测字段（与 RunTrace 对齐）
            "model": defaults.model,
            "harness_id": manifest.harness_id,
            "harness_version": manifest.version,
            "resumed": resume,
            "started_at": utc_now_iso(),
            "status": "running",
            "run_status": "running",
            # 子代理血缘（spawn fan-out：可追溯嵌套）
            "parent_id": parent_id,
            "spawn_depth": spawn_depth,
            "runtime_capabilities": sorted(session._runtime_capabilities),
            "context_governance": {"version": "v3", "compiler": "focus-context-v3"},
        }
        for key in (
            "task",
            "task_type",
            "task_contract",
            "completion_contract",
            "goal_entry_pending",
            "completed_goal_history",
            "task_controller",
        ):
            if previous_meta.get(key):
                session._session_meta[key] = previous_meta[key]
        recorder.write_session_meta(session._session_meta)

        def update_live_session_meta(step: int) -> None:
            session._session_meta.update(
                {
                    "status": "running",
                    "run_status": "running",
                    "steps": step,
                    "turns": session._turns,
                    "updated_at": utc_now_iso(),
                }
            )
            recorder.write_session_meta(session._session_meta)

        wm_hook.on_step_recorded = update_live_session_meta
        if enable_goal_dashboard and goal_context_enabled:
            from sn_agent.runtime.goal_dashboard import GoalDashboard

            session._goal_dashboard = GoalDashboard(run_dir, port=0)
            session.goal_dashboard_url = session._goal_dashboard.start()
            print(f"\n[目标监控] {session.goal_dashboard_url}", flush=True)
            print(f"[Token监控] {session.goal_dashboard_url.rstrip('/')}/usage", flush=True)
            print(f"[上下文监控] {session.goal_dashboard_url.rstrip('/')}/context", flush=True)
        return session

    @property
    def working_memory(self) -> str:
        """当前 working memory 全文（供 REPL /memory 命令）。"""
        assert self.store is not None
        return self.store.current

    def find_tool(self, name: str) -> Any:
        """按名取已注册工具实例（供 REPL /plan 读 TaskPlanTool 状态）。"""
        assert self.registry is not None
        return self.registry.get(name)

    def _build_continuation_gate(self) -> Any | None:
        """有状态成长任务的收尾闸闭包；其它任务类型返回 None（零影响）。

        策略：迭代预算用量低于 ``agents.budget.continuation_gate_ratio`` 的 final
        被拦截并注入任务级自检提示；达到比例放行。防死锁约束（触发上限、坚持
        即放行）在 runner 侧。
        """
        task_type = self._session_meta.get("task_type", "")
        if task_type not in self.config.evolution.stateful_task_types:
            return None
        ratio = self.config.agents.budget.continuation_gate_ratio

        def gate(used: int, total: int | None) -> str | None:
            if total is None or total <= 0 or used / total >= ratio:
                return None
            return build_continuation_gate_message(used, total)["content"]

        return gate

    async def send(self, user_text: str, *, force_task: bool = False, **callbacks) -> TaskResult:
        """Record usage, then run the turn in the session's persisted control mode."""
        monitor = self._usage_monitor
        if monitor is None:
            return await self._send_routed(user_text, force_task=force_task, **callbacks)
        from sn_agent.runtime.llm_usage_monitor import usage_recording

        # 本轮内新建、未显式挂 monitor 的 provider（Goal 观察器、子代理等）回退到本会话台账；
        # 本轮结束后才启动的自动进化、评测调用不在作用域内，不会计入。
        # 执行时段含记忆路由；起止事件与请求记录同走非阻塞队列，异常不外抛。
        segment_id = uuid.uuid4().hex
        started = time.monotonic()
        monitor.record_task_timing("start", segment_id)
        try:
            with usage_recording(monitor):
                return await self._send_routed(user_text, force_task=force_task, **callbacks)
        finally:
            monitor.record_task_timing(
                "end", segment_id,
                duration_ms=max(0, round((time.monotonic() - started) * 1000)),
            )

    async def _send_routed(
        self, user_text: str, *, force_task: bool = False, **callbacks,
    ) -> TaskResult:
        async with self._direct_send_lock:
            with self._native_host.bind():
                if self.execution_mode == "action_only":
                    return await self._send_action(user_text, force_task=force_task, **callbacks)
                if self._goal_driver is None:
                    from sn_agent.runtime.goal.session import GoalSessionDriver

                    self._goal_driver = GoalSessionDriver(self)
                return await self._goal_driver.send(user_text, force_task=force_task, **callbacks)

    async def _send_action(
        self,
        user_text: str,
        *,
        force_task: bool = False,
        injection_callback: Any | None = None,
        steering_callback: Any | None = None,
        model_input_callback: Callable[[list[dict[str, Any]], int], None] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> TaskResult:
        """执行一轮对话；异常/取消时回滚消息历史，保证下一轮序列合法。

        ``steering_callback`` 与 ``injection_callback`` 的差别只在取用时机：
        转向在每个回合边界、模型调用之前取（中途纠偏当轮生效），注入在模型调用
        之后/工具批次后/错误路径/收尾时取；它不是整项任务结束后的 follow-up。
        ``model_input_callback`` 只通知实际请求包含的消息，不改变执行策略。
        """
        assert self.recorder is not None and self.transcript is not None
        defaults = self.config.agents.defaults
        self._turns += 1
        from sn_agent.runtime.completion_contract import CompletionContract
        from sn_agent.runtime.task_transition import TaskTransitionClassifier

        if (
            self.execution_mode == "action_only"
            and (
                self._session_meta.get("status") in {"completed", "objective_completed"}
                or self._resumed_terminal_status in {"completed", "objective_completed"}
            )
            and self._session_meta.get("task")
            and user_text.strip() != str(self._session_meta["task"]).strip()
        ):
            self._start_task_epoch(
                user_text,
                memory_rebase=(
                    "上一项 Action 任务已结束。旧任务的计划和完成状态仅作为历史。\n"
                    f"当前任务：{redact_secrets(user_text) or user_text}"
                ),
                reason="action_completed_new_task",
            )
        self._resumed_terminal_status = None
        previous_task = str(self._session_meta.get("task") or "")
        transition = TaskTransitionClassifier().classify(
            previous_task=previous_task,
            incoming_text=user_text,
            previous_task_type=str(self._session_meta.get("task_type") or "general"),
            incoming_task_type=classify_task_type(user_text),
        )
        # 明确的换任务信号（「改为做 X」/ 任务类型变更且语义无重叠）与资源冲突
        # 同样是新 epoch，走同一套完整重置——此前这里只清完成契约和验证队列，
        # 目标树根与 task_type 会永久停留在第一个任务上。
        if transition.starts_new_epoch and previous_task and not self._goal_controlled:
            self._start_task_epoch(
                user_text,
                memory_rebase=(
                    "用户已切换到新任务，旧任务的状态、目标与计划均不再适用。\n"
                    f"当前任务：{redact_secrets(user_text) or user_text}"
                ),
                reason=f"task_transition:{transition.kind}",
            )

        if CompletionContract.release_requested(user_text):
            self._completion_contract = None
            if self._verification_queue is not None:
                self._verification_queue.reset()
        elif self._completion_contract is None:
            self._completion_contract = self._relax_unsatisfiable_contract(
                CompletionContract.from_task_text(user_text)
            )
        if self._completion_contract is not None:
            self._session_meta["completion_contract"] = self._completion_contract.to_dict()
        else:
            self._session_meta.pop("completion_contract", None)
        capability_intent = "\n".join(
            part for part in (str(self._session_meta.get("task") or ""), user_text) if part
        )
        self._activate_runtime_capabilities(capability_intent)
        self._reconcile_runtime_task(user_text)
        if "task" not in self._session_meta:
            self._session_meta["task"] = user_text
            # run 级 task_type（S0.2 taxonomy）：judge 分层度量的依据，取首个任务
            self._session_meta["task_type"] = classify_task_type(user_text)
        # 顶目标要等首个 user 文本才知道：首轮据此构造 goal_hook 并挂进 composite
        if self.execution_mode == "goal_action" and not self._goal_installed:
            self._install_goal_hook(user_text)
        self._seed_objective_plan()
        self._session_meta["turn_start_step"] = self.recorder.max_step_number()
        self._session_meta["task_epoch"] = 1
        # Persist the authoritative task/contract before model or tool work so
        # an interrupted first iteration cannot resurrect older resume metadata.
        # A resumed turn is a new active lifecycle segment. Do not publish
        # terminal fields retained from the preceding segment alongside
        # ``run_status=running``; consumers otherwise see an impossible state
        # (running + finished_at + failed) until this turn ends.
        for stale_key in (
            "finished_at",
            "task_outcome",
            "error",
            "final_content",
            "usage",
            "failed_tools",
            "progress_recoveries",
            "judge_verdict",
            "judge_version",
            "judge_scope",
            "progress_score",
            "progress_verdict",
            "progress_version",
        ):
            self._session_meta.pop(stale_key, None)
        self._session_meta.update(
            {
                "status": "running",
                "run_status": "running",
                "steps": self.recorder.max_step_number(),
                "turns": self._turns,
            }
        )
        self.recorder.write_session_meta(self._session_meta)
        self._start_segment()
        self.transcript.write("user", user_text)

        snapshot = list(self.messages)
        if self._context_builder is not None and self.messages:
            self._context_builder.available_tools = set(self.registry.tool_names)
            append_context_updates(self.messages, [
                *self._context_builder.build_session_context(),
                self._context_builder.build_turn_context(user_text),
            ])
        self.messages.append(
            runtime_notice_message(user_text, "goal_dispatch")
            if self._goal_controlled else human_message(user_text)
        )
        async def persist_checkpoint(payload: dict[str, Any]) -> None:
            assert self.store is not None and self._checkpoint_store is not None
            self._checkpoint_store.append(
                payload,
                working_memory=self.store.current,
                goal_state=self._goal_loop.to_dict() if self._goal_loop else None,
                segment_id=self._active_segment.segment_id if self._active_segment else None,
            )

        def build_handoff(reason: str) -> str:
            """预算耗尽时的结构化交接：已完成/阻塞/未完成 + 当前状态 + 续跑命令。"""
            from sn_agent.runtime.resume_brief import build_handoff_brief

            plan_tool = self.registry.get("task_plan") if self.registry else None
            return build_handoff_brief(
                self.recorder.read_steps(),
                reason=reason,
                session_id=self.session_id,
                working_memory=self.store.current if self.store else "",
                plan=list(plan_tool.steps) if plan_tool is not None else None,
            )

        spec = AgentRunSpec(
            initial_messages=self.messages,
            tools=self.registry,
            model=defaults.model,
            max_iterations=self._max_steps or defaults.max_tool_iterations,
            max_tool_result_chars=defaults.max_tool_result_chars,
            temperature=defaults.temperature,
            max_tokens=defaults.max_tokens,
            reasoning_effort=defaults.reasoning_effort,
            tool_choice=tool_choice,
            hook=self._hook,
            workspace=self._project_dir,
            session_key=self.session_id,
            context_window_tokens=defaults.context_window_tokens,
            context_block_limit=_effective_context_cap(defaults.context_block_limit),
            provider_retry_mode=defaults.provider_retry_mode,
            checkpoint_callback=persist_checkpoint,
            injection_callback=injection_callback,
            steering_callback=steering_callback,
            model_input_callback=model_input_callback,
            # 按 run 级 task_type 注入客观进度提取器（通用任务解析为 None，不启用里程碑熔断）
            progress_extractor=_build_progress_extractor(defaults),
            progress_source_filter=_build_progress_source_filter(defaults),
            require_objective_gain=bool(
                getattr(defaults, "progress_metric_names", None)
                and getattr(defaults, "progress_metric_sources", None)
            ),
            # 持续成长型任务的收尾闸：预算用量低于配置比例时拦截过早 final，
            # 注入任务级自检提示继续推进；其它任务类型 gate=None，行为零变化。
            continuation_gate=self._build_continuation_gate(),
            completion_guard=self.registry.external_tasks.completion_guard_message,
            evaluation_completion_probe=(
                self.registry.get("task_plan").verified_completion_summary
                if self._evaluation_mode and self.registry.get("task_plan") is not None
                else None
            ),
            completion_contract=self._completion_contract,
            objective_update_callback=self._sync_objective_plan,
            verification_queue=self._verification_queue,
            # 预算策略（agents.budget 配置化）
            budget_checkpoint_fractions=tuple(self.config.agents.budget.checkpoint_fractions),
            budget_checkpoint_min_iters=self.config.agents.budget.checkpoint_min_budget,
            max_continuation_gates=self.config.agents.budget.max_continuation_gates,
            max_total_tokens=(
                self._goal_token_remaining
                if self._goal_controlled
                else self.config.agents.budget.max_total_tokens
            ),
            handoff_callback=build_handoff,
            context_engine=self._context_engine,
            kernel=self._kernel,
            trace_step_offset=self.recorder.max_step_number(),
            trace_step_fn=lambda: self.recorder.max_step_number() + 1,
            action_handoff=self._action_review.stop if self._action_review else None,
            action_boundary_handoff=self._action_review.boundary_stop if self._action_review else None,
            action_review_guard=self._action_review.final_guard if self._action_review else None,
            action_dispatch_guard=self._action_review.dispatch_guard if self._action_review else None,
        )
        runner = AgentRunner(self._provider, io_recorder=self.io_recorder)
        try:
            result = await runner.run(spec)
            self._last_action_iterations = result.run_state.iteration + 1 if result.run_state else 1
        except BaseException as exc:
            if isinstance(exc, asyncio.CancelledError) and self.registry is not None:
                # A stop must also end loops that kept running after their tool call returned.
                await self.registry.stop_running_work()
            self.messages = snapshot
            self._finish_segment("interrupted")
            if self._goal_loop is not None:
                self._goal_loop.save(self.run_dir / "goal_state.json")
            self._session_meta.update(
                {
                    "finished_at": utc_now_iso(),
                    "status": "interrupted",
                    "run_status": "interrupted",
                    "task_outcome": "incomplete" if isinstance(exc, asyncio.CancelledError) else "failed",
                    "steps": self.recorder.max_step_number(),
                    "turns": self._turns,
                    "error": f"{type(exc).__name__}: {exc}"[:500],
                    "completion_contract": (
                        self._completion_contract.to_dict()
                        if self._completion_contract is not None
                        else None
                    ),
                    "verification_candidates": (
                        self._verification_queue.snapshot()
                        if self._verification_queue is not None
                        else []
                    ),
                }
            )
            self.recorder.write_session_meta(self._session_meta)
            raise
        self.messages = result.messages
        if self._context_engine is not None:
            try:
                self._context_engine.sync_history(
                    self.messages,
                    step=self.recorder.max_step_number(),
                )
            except Exception:
                logger.exception(
                    "Failed to persist final bounded-context history for {}",
                    self.session_id,
                )
        self._finish_segment(result.stop_reason)
        if self._goal_loop is not None:
            self._goal_loop.save(self.run_dir / "goal_state.json")

        if result.final_content:
            self.transcript.write("final", result.final_content)
        self._session_meta = {
            **self._session_meta,
            "finished_at": utc_now_iso(),
            # ``status`` remains the legacy stop reason for readers that rely on it.
            # ``run_status`` is the lifecycle dimension; ``task_outcome`` is the
            # independently verified objective dimension.
            "status": result.stop_reason,
            "run_status": "finished",
            "task_outcome": result.task_outcome,
            "steps": self.recorder.max_step_number(),
            "turns": self._turns,
            "usage": result.usage,
            # 闭环信号（方案A）：观察链的错误分辨率 + judge 判分的候选文本
            "error": result.error,
            "final_content": redact_secrets((result.final_content or "")[:2000]) or None,
            "failed_tools": _summarize_failed_tools(result.tool_events),
            "progress_recoveries": [
                event for event in result.tool_events if event.get("status") == "recovery"
            ],
            "completion_contract": (
                self._completion_contract.to_dict()
                if self._completion_contract is not None
                else None
            ),
            "verification_candidates": (
                self._verification_queue.snapshot() if self._verification_queue is not None else []
            ),
        }
        self.recorder.write_session_meta(self._session_meta)

        return TaskResult(
            final_content=result.final_content,
            session_id=self.session_id,
            run_dir=self.run_dir,
            steps=self.recorder.max_step_number(),
            stop_reason=result.stop_reason,
            task_outcome=result.task_outcome,
            error=result.error,
            usage=result.usage,
        )

    def _reconcile_runtime_task(self, user_text: str) -> list[dict[str, str]]:
        """Reconcile latest resource claims without knowing adapter domains."""
        if self.registry is None:
            return []
        from sn_agent.runtime.task_contract import TaskContract

        contracts = []
        for name in self.registry.tool_names:
            tool = self.registry.get(name)
            extractor = getattr(tool, "extract_task_contract", None)
            if callable(extractor) and (contract := extractor(user_text)) is not None:
                contracts.append(contract)
        if not contracts:
            return []
        explicit_contract = TaskContract.merge(contracts)
        previous_contract = TaskContract.from_dict(self._session_meta.get("task_contract"))
        conflicts = list(explicit_contract.conflicts(previous_contract))
        contract = TaskContract.merge(
            item for item in (previous_contract, explicit_contract) if item is not None
        )
        for name in self.registry.tool_names:
            tool = self.registry.get(name)
            binder = getattr(tool, "bind_task_contract", None)
            if callable(binder):
                outcome = binder(contract) or {}
                conflicts.extend(outcome.get("conflicts") or [])
        conflicts = list(
            {
                (
                    item.get("namespace"),
                    item.get("key"),
                    item.get("previous"),
                    item.get("current"),
                ): item
                for item in conflicts
            }.values()
        )
        self._session_meta["task_contract"] = contract.to_dict()
        if not conflicts:
            return []

        assert self.store is not None and self.recorder is not None
        summary = "; ".join(
            f"{item['namespace']}.{item['key']}: {item['previous']} -> {item['current']}"
            for item in conflicts
        )
        self._start_task_epoch(
            user_text,
            memory_rebase=(
                "当前用户输入声明了新的权威资源约束，旧任务状态不得复用。\n"
                f"冲突约束：{summary}\n"
                f"当前任务：{redact_secrets(user_text) or user_text}"
            ),
            reason="resource_rebase",
        )
        self._session_meta["task_rebase_conflicts"] = conflicts
        return conflicts

    def _start_task_epoch(
        self,
        user_text: str,
        *,
        memory_rebase: str,
        reason: str,
        preserve_controlled_goal: bool = True,
    ) -> None:
        """新任务 epoch：把全部**派生**状态原子重置到新任务。

        只重置派生状态，不动 recorder/events——轨迹是追加式的持久记录，
        续跑简报仍能从中捞回此前做过什么。

        此前只有资源冲突这一条路径会走完整重置，而
        ``TaskTransitionClassifier`` 判定的新 epoch（明确的「改为做 X」）
        只清了完成契约和验证队列。于是 session task、task_type 与目标树根
        被两个一次性守卫（``if "task" not in ...`` / ``_goal_installed``）
        永久钉在**第一个**任务上，第二个无关任务从一开始就挂在错误的根上。
        """
        assert self.store is not None and self.recorder is not None
        logger.info(
            "任务 epoch 重置（{}），session={}",
            reason,
            self.session_id,
        )
        controlled_state = (
            (self._goal_runtime, self._goal_loop, self._hook, self._plan_goal_bridge)
            if self._goal_controlled and preserve_controlled_goal
            else None
        )
        self.store.rebase(memory_rebase, self.recorder.max_step_number())
        self._resume = False
        self._session_meta["task"] = user_text
        self._session_meta["task_type"] = classify_task_type(user_text)
        self._session_meta["task_epoch_reason"] = reason
        self._completion_contract = None
        self._session_meta.pop("completion_contract", None)
        if self._verification_queue is not None:
            self._verification_queue.reset()
        # 目标树连同 hook 一起重建：_install_goal_hook 会按新任务文本建新根。
        self._goal_installed = False
        self._goal_runtime = None
        self._goal_loop = None
        self._plan_goal_bridge = None
        self._hook = self._base_hook
        if self.registry is not None:
            plan_tool = self.registry.get("task_plan")
            if plan_tool is not None:
                plan_tool.reset()
            # 上一个任务遗留的 running 条目不应阻止新任务收尾。
            external_tasks = getattr(self.registry, "external_tasks", None)
            if external_tasks is not None and hasattr(external_tasks, "reset"):
                external_tasks.reset()
        if controlled_state is not None:
            # Resource rebasing keeps its existing validation and memory reset;
            # the Goal-reviewed tree remains the sole goal-state authority.
            (self._goal_runtime, self._goal_loop, self._hook, self._plan_goal_bridge) = (
                controlled_state
            )
            self._goal_installed = True

    def _relax_unsatisfiable_contract(self, contract: Any) -> Any:
        """把数学上不可满足的严格契约降级为软契约。

        严格契约要求适配器报告的终局证据，而 ``terminal_outcome`` 只能来自
        ``trusted_observer`` 工具的观测。既没有可解析验收条件、又没有注册任何
        适配器时，终局永远产生不了：「请执行现有测试」这类普通任务会被判成
        永远不可完成，只能空转到耗尽迭代预算。
        """
        if contract is None or contract.criteria or not contract.requires_terminal_evidence:
            return contract
        if self.registry is not None and self.registry.has_trusted_observer():
            return contract
        logger.info(
            "完成契约降级为软契约（无验收条件且无可信适配器），session={}",
            self.session_id,
        )
        return contract.relaxed("no_objective_criteria_and_no_trusted_adapter")

    def _activate_runtime_capabilities(self, task_text: str) -> None:
        """Install optional environment adapters after operational intent is known.

        Tool registration used to happen only during ``create()``, before the first
        user task existed. Activation is generic and idempotent so integrations can
        add stateful tools without adding domain branches to the agent loop.
        """
        if self._read_only or self._evaluation_mode or self.registry is None:
            return
        from sn_agent.runtime.capability_activation import (
            CapabilityInstallContext,
            detect_runtime_capabilities,
            resolve_runtime_capability,
        )

        requested = detect_runtime_capabilities(task_text) - self._runtime_capabilities
        context = CapabilityInstallContext(
            config=self.config,
            registry=self.registry,
            project_dir=self._project_dir,
            run_dir=self.run_dir,
            assets_data_root=self._assets_data_root,
            resource_scope=self.resource_scope,
        )
        for capability_name in requested:
            capability = resolve_runtime_capability(capability_name)
            if capability is None or self.registry.has(capability.name):
                continue
            capability.install(context)
            if capability.prompt is not None:
                self.messages[0]["content"] += "\n\n---\n\n" + capability.prompt()
            self._runtime_capabilities.add(capability.name)
        self._session_meta["runtime_capabilities"] = sorted(self._runtime_capabilities)

    def _install_goal_hook(self, task_text: str) -> None:
        """Install the authoritative online goal stack and its experience source."""
        from sn_agent.evolver.deployer import deployed_rules_path, recipes_store_path
        from sn_agent.runtime.fragment_store import Chunk, FragmentStore
        from sn_agent.runtime.goal_decomposition_loop import GoalDecompositionLoop
        from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree
        from sn_agent.runtime.goal_runtime import GoalRuntime

        goal_path = self.run_dir / "goal_state.json"
        event_store = self._kernel.event_store if self._kernel is not None else None
        runtime = GoalRuntime.load(goal_path, event_store=event_store) if self._resume else None
        if runtime is None and self._resume and self._checkpoint_store is not None:
            goal_state = self._checkpoint_store.latest_goal_state()
            if goal_state:
                try:
                    runtime = GoalRuntime.from_dict(
                        goal_state,
                        event_store=event_store,
                    )
                except (KeyError, TypeError, ValueError):
                    runtime = None
        if runtime is None:
            runtime = GoalRuntime.from_loop(
                GoalDecompositionLoop(GoalEvolutionTree(task_text)),
                event_store=event_store,
            )
        runtime.save(goal_path)
        runtime.world_memory = self._world_memory
        self._goal_runtime = runtime
        # Compatibility alias for integrations that still consume the loop API.
        self._goal_loop = runtime
        if self._objective_progress is not None:
            verified_goal_ids = {
                node.goal_id
                for node in runtime.tree.all_goals()
                if node.goal_id != runtime.tree.root_id
                and node.status == "completed"
                and node.verification_status == "verified"
                and node.evidence
                and not any(
                    marker in " ".join(str(item) for item in node.evidence)
                    for marker in ("未提供证据", "未验证宣称")
                )
            }
            self._objective_progress.seed(verified_goal_ids)
        # Keep execution-plan bindings for context; Goal alone changes tree state.
        self._plan_goal_bridge = runtime.plan_bridge
        # 保留旧属性供现有调试/测试读取；权威映射由 bridge 持有。
        self._plan_goal_ids = self._plan_goal_bridge.goal_ids
        plan_tool = self.registry.get("task_plan") if self.registry else None
        if plan_tool is not None:
            plan_tool.set_state_path(self.run_dir / "task_plan.json")
            plan_tool.on_update = None  # Execution progress is evidence for Goal, not tree authority.
            from sn_agent.runtime.evidence_verifier import (
                find_step_references,
                verify_step_references,
            )

            plan_tool.evidence_resolver = lambda claim: find_step_references(self.recorder, claim)

            plan_tool.evidence_verifier = lambda refs, claim=None: (
                verify_step_references(
                    self.recorder,
                    refs,
                    before_step=self.recorder.max_step_number() + 1,
                    claim=claim,
                ).verified
            )
        evolution_enabled = bool(getattr(getattr(self.config, "evolution", None), "enable", False))
        if evolution_enabled:
            fragment_store = FragmentStore.load(
                recipes_store_path(self._assets_data_root, self._release_stage)
            )
            if not fragment_store.all_recipes():
                legacy_rules_path = deployed_rules_path(
                    self._assets_data_root,
                    self._release_stage,
                )
                legacy_rules = (
                    legacy_rules_path.read_text(encoding="utf-8").strip()
                    if legacy_rules_path.exists()
                    else ""
                )
                if legacy_rules:
                    recipe = fragment_store.add_chunk(
                        ("*", "default"),
                        Chunk(
                            chunk_id="legacy-deployed-rules",
                            text="Legacy deployed_rules.md compatibility",
                            fix_text=legacy_rules,
                        ),
                    )
                    recipe.state = "validated"
        else:
            fragment_store = FragmentStore()
        task_type = classify_task_type(task_text)
        self._wm_hook.segment_id_fn = lambda: (
            self._active_segment.segment_id if self._active_segment else None
        )
        # Coord rules enter the state view's "适用经验" section (R-41); the
        # coord is the task type's default, as before.
        self._experience_fn = (
            (lambda goal: fragment_store.build_system_section((task_type, "default")))
            if evolution_enabled
            else (lambda goal: "")
        )
        self._goal_installed = True

    def _start_segment(self) -> None:
        if self._active_segment is not None or self._goal_loop is None:
            return
        focus = self._goal_loop.tree.focus()
        focus_id = focus.goal_id if focus else "none"
        start_step = self.recorder.max_step_number() + 1
        self._active_segment = SegmentTrace(
            segment_id=f"seg-{focus_id}-{start_step}",
            segment_type="goal_focus",
            start_step=start_step,
            status="active",
            summary=focus.description if focus else "no active goal",
            timestamp=utc_now_iso(),
        )
        self.recorder.upsert_segment(self._active_segment)

    def _cut_segment_at_completion(self, completed_steps: list[str]) -> None:
        """完成事件切段：当前段以完成步骤归因收尾，随即开新段（P2⑦）。"""
        seg = self._active_segment
        if seg is None or self.recorder.max_step_number() < seg.start_step:
            return  # 段内还没有已记录的步骤，不切（避免产生空段）
        seg.end_step = self.recorder.max_step_number()
        seg.status = "completed"
        seg.summary = f"{seg.summary} | 完成步骤: {'; '.join(completed_steps)}"
        self.recorder.upsert_segment(seg)
        self._active_segment = None
        self._start_segment()

    def _finish_segment(self, stop_reason: str) -> None:
        if self._active_segment is None:
            return
        self._active_segment.end_step = self.recorder.max_step_number()
        self._active_segment.status = "completed" if stop_reason == "completed" else "blocked"
        self._active_segment.summary = f"{self._active_segment.summary} | stop_reason={stop_reason}"
        self.recorder.upsert_segment(self._active_segment)
        self._active_segment = None

    def contract_status_line(self) -> str:
        """一行判据状态，给终端底栏用。无结构化判据时返回空串。

        这些数此前只存在于 transitions.jsonl 里：一次 885 步、5 小时的 run 跑完
        才发现 ``exp`` 的 observation_count 全程为 0——而那是任务能否完成的唯一
        前提。屏幕上一直挂着它，就不会跑到第 885 步才知道。
        """
        contract = self._completion_contract
        if contract is None or not contract.criteria:
            return ""
        parts: list[str] = []
        for item in contract.criteria:
            if item.satisfied:
                parts.append(f"{item.key} ✓")
            elif item.observation_count == 0:
                parts.append(f"{item.key} 未测")
            elif item.stagnant_observations:
                parts.append(
                    f"{item.key} {item.observed_value!r}(×{item.stagnant_observations + 1}未变)"
                )
            else:
                parts.append(f"{item.key} {item.observed_value!r}")
        return " · ".join(parts[:4])

    def _acceptance_criteria_snapshot(self) -> list[dict[str, Any]]:
        """当前完成契约的判据快照，供状态视图与焦点卡逐步展示键名与观测值。

        取的是实时契约而非安装 hook 时的那一份：契约在任务重定基时会重建。
        """
        contract = self._completion_contract
        if contract is None or not contract.criteria:
            return []
        return [item.to_dict() for item in contract.criteria]

    def _seed_objective_plan(self) -> None:
        """Expose parsed completion criteria before the model can drift from them.

        Goal 接管时不再预置：目标树才是权威进度，而判据解析只覆盖任务里可量化的
        那部分。实证一次 51 子任务的 run 只解析出「账号已创建」一条，于是
        ``task_plan.json`` 显示「一步、已完成」，与实际 12/51 的进度直接矛盾，
        误导操作者面板与离线分析。评测模式例外：那里靠预置步骤产出确定性摘要。
        """

        contract = self._completion_contract
        plan_tool = self.registry.get("task_plan") if self.registry else None
        if contract is None or not contract.criteria or plan_tool is None:
            return
        if self._action_review is not None and not self._evaluation_mode:
            return
        criteria = [item.to_dict() for item in contract.criteria]
        plan_tool.seed_objective_steps(criteria)
        plan_tool.sync_objective_steps(criteria)

    def _sync_objective_plan(self, contract: Any) -> None:
        """Refresh the visible plan from evidence observed by the runner."""

        plan_tool = self.registry.get("task_plan") if self.registry else None
        criteria = getattr(contract, "criteria", ())
        if plan_tool is None or not criteria:
            return
        plan_tool.sync_objective_steps([item.to_dict() for item in criteria])

    async def close(self) -> None:
        """清理有状态工具与 MCP 连接（幂等）。"""
        ledger_hook = getattr(self, "_ledger_hook", None)
        if ledger_hook is not None:
            # 先于 provider 关闭：最后几个子目标的流程经验与事实在这里写进长期记忆。
            await ledger_hook.finish()
        if self._goal_driver is not None and self._goal_driver.orchestrator is not None:
            observer = self._goal_driver.orchestrator.action._observer
            if observer is not None:  # 后台观察器可由 goal_observer_enabled 关闭
                await observer.close()
        if self._goal_driver is not None:
            try:
                await self._goal_driver.aclose()
            except Exception:
                logger.debug("Goal LLM provider cleanup error (can be ignored)")
        io_recorder, self.io_recorder = self.io_recorder, None
        if io_recorder is not None:
            try:
                io_recorder.close()  # flush 队列 + join 后台线程（带超时）
            except Exception:  # noqa: BLE001 - 遥测旁路
                logger.debug("llm_io 记录器关闭异常(忽略)")
        dashboard, self._goal_dashboard = self._goal_dashboard, None
        if dashboard is not None:
            dashboard.stop()
        registry, self.registry = self.registry, None
        if registry is not None:
            await registry.aclose()
        provider, self._provider = self._provider, None
        if provider is not None:
            try:
                close = getattr(provider, "aclose", None)
                if callable(close):
                    result = close()
                    if inspect.isawaitable(result):
                        await result
            except Exception:
                logger.debug("LLM provider cleanup error (can be ignored)")
        stacks, self._mcp_stacks = self._mcp_stacks, {}
        for name, stack in stacks.items():
            try:
                await stack.aclose()
            except Exception:
                logger.debug("MCP server '{}' cleanup error (can be ignored)", name)
        usage_monitor, self._usage_monitor = self._usage_monitor, None
        if usage_monitor is not None:
            try:
                # 冲刷队列可能等待磁盘，放到线程里，绝不阻塞事件循环。
                if not await asyncio.to_thread(usage_monitor.close):
                    logger.debug("LLM 用量台账冲刷超时(忽略)")
            except Exception:  # noqa: BLE001 - 监控不能阻断清理
                logger.debug("LLM 用量台账关闭异常(忽略)")
        await self._native_host.close()
        # run 锁最后释放：必须排在 registry.aclose()（回收受管子进程）之后，
        # 否则下一个进程会在本 run 的进程还活着时拿到锁。
        run_lock, self._run_lock = self._run_lock, None
        if run_lock is not None:
            run_lock.release()


def _build_progress_extractor(defaults: Any) -> Callable[[Any], float | None]:
    """客观进度提取器：结构化契约优先，回落到文本里的命名数值指标。

    有状态远程环境或交互式会话的回执是纯文本，只认 ``{"progress": ...}`` 时
    里程碑停滞熔断拿不到信号、永不武装。指标名由配置给出，核心不预设领域词汇；
    未配置时行为与此前完全一致。
    """
    names = tuple(getattr(defaults, "progress_metric_names", None) or ())
    if not names:
        return structured_progress_extractor
    text_extractor = named_metric_extractor(names)

    def extract(result: Any) -> float | None:
        value = structured_progress_extractor(result)
        return value if value is not None else text_extractor(result)

    return extract


def _build_progress_source_filter(defaults: Any) -> Callable[[Any, Any], bool] | None:
    """Build the trust boundary for configured plain-text progress metrics."""
    names = tuple(getattr(defaults, "progress_metric_names", None) or ())
    if not names:
        return None
    patterns = tuple(getattr(defaults, "progress_metric_sources", None) or ())
    return scoped_progress_source_filter(patterns)


async def run_task(
    task: str,
    *,
    config: Any | None = None,
    session_id: str | None = None,
    resume: bool = False,
    data_dir: str | Path | None = None,
    assets_data_dir: str | Path | None = None,
    release_stage: str = "stable",
    max_steps: int | None = None,
    hook: AgentHook | None = None,
    extra_system_rules: str | None = None,
    workspace: str | Path | None = None,
    spawn_depth: int = 0,
    read_only: bool = False,
    parent_id: str | None = None,
    enable_goal_dashboard: bool = False,
    evaluation_mode: bool = False,
    execution_mode: str | None = None,
) -> TaskResult:
    """执行一次任务（Phase 0 在线行动循环）：create → send → close 薄封装。"""
    session = await AgentSession.create(
        config=config,
        session_id=session_id,
        resume=resume,
        data_dir=data_dir,
        assets_data_dir=assets_data_dir,
        release_stage=release_stage,
        max_steps=max_steps,
        hook=hook,
        extra_system_rules=extra_system_rules,
        workspace=workspace,
        spawn_depth=spawn_depth,
        read_only=read_only,
        parent_id=parent_id,
        enable_goal_dashboard=enable_goal_dashboard,
        evaluation_mode=evaluation_mode,
        execution_mode=execution_mode,
    )
    try:
        return await session.send(task, force_task=True)
    finally:
        await session.close()
