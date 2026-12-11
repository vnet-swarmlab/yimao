"""Task planning tool for explicit multi-step execution state."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from loguru import logger

from sn_agent.tools.base import Tool, tool_parameters
from sn_agent.tools.schema import (
    ArraySchema,
    ObjectSchema,
    StringSchema,
    tool_parameters_schema,
)

_PLAN_STATUSES = ("pending", "in_progress", "completed", "blocked")
_MAX_STEPS = 12
_MAX_STEP_CHARS = 160
_MAX_NOTE_CHARS = 240
_MAX_EVIDENCE_CHARS = 160
_MAX_RETRY_WHEN_CHARS = 120


def _objective_text(value: Any) -> str:
    """Normalize plan/criterion prose for conservative cross-wording matching."""
    text = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", str(value or "").casefold())
    # Completion-state boilerplate does not identify an objective. Numbers are
    # targets, but models often switch between 10000/1万; the remaining domain
    # phrase is a more stable identity signal.
    text = re.sub(r"(?:已|成功|完成|达到|确认|验证|实现)", "", text)
    return re.sub(r"[0-9一二三四五六七八九十百千万亿]+", "", text)


def _criterion_for_step(
    step_text: Any,
    criteria: list[dict[str, Any]],
) -> dict[str, Any]:
    """Find one unambiguous criterion despite harmless plan rewording."""
    raw = str(step_text or "").strip()
    exact = [
        item for item in criteria
        if raw in {
            str(item.get("label") or "").strip(),
            str(item.get("key") or "").strip(),
        }
    ]
    if len(exact) == 1:
        return exact[0]

    needle = _objective_text(raw)
    if len(needle) < 2:
        return {}
    ranked: list[tuple[float, dict[str, Any]]] = []
    for item in criteria:
        label = _objective_text(item.get("label") or item.get("key"))
        if len(label) < 2:
            continue
        shared = len(set(needle) & set(label)) / max(1, len(set(label)))
        sequence = SequenceMatcher(None, needle, label).ratio()
        containment = 1.0 if label in needle or needle in label else 0.0
        ranked.append((max(containment, sequence, shared * 0.8), item))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    if not ranked or ranked[0][0] < 0.60:
        return {}
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.15:
        return {}
    return ranked[0][1]


def _step_numbers(refs: list[str]) -> list[int]:
    """把 ``step:388`` 这类轨迹引用换算成步号整数（与模型侧计划同一格式）。"""
    numbers: set[int] = set()
    for ref in refs:
        match = re.fullmatch(r"step:(\d+)", str(ref).strip())
        if match:
            value = int(match.group(1))
            if value > 0:
                numbers.add(value)
    return sorted(numbers)[:8]


@tool_parameters(
    tool_parameters_schema(
        steps=ArraySchema(
            ObjectSchema(
                step=StringSchema(
                    "A concise, user-visible task step.",
                    min_length=1,
                    max_length=_MAX_STEP_CHARS,
                ),
                status=StringSchema(
                    "Step status.",
                    enum=_PLAN_STATUSES,
                ),
                evidence=StringSchema(
                    "Optional observed result excerpt. Omit for an unverified completion report.",
                    max_length=_MAX_EVIDENCE_CHARS,
                    nullable=True,
                ),
                evidence_refs=ArraySchema(
                    StringSchema(
                        description=(
                            "Prior immutable trace reference in the same step:N format used "
                            "by verification (for example step:137)."
                        ),
                        max_length=32,
                    ),
                    description=(
                        "Optional prior trace references. The runtime can resolve an exact excerpt automatically."
                    ),
                    max_items=8,
                    nullable=True,
                ),
                retry_when=StringSchema(
                    "For blocked steps: the condition under which to retry "
                    "(e.g. 'hp restored above 80%').",
                    max_length=_MAX_RETRY_WHEN_CHARS,
                    nullable=True,
                ),
                required=["step", "status"],
                additional_properties=False,
            ),
            description="The complete current plan. Send the full list each time you update it.",
            min_items=1,
            max_items=_MAX_STEPS,
        ),
        note=StringSchema(
            "Optional short note about why the plan changed.",
            max_length=_MAX_NOTE_CHARS,
            nullable=True,
        ),
        required=["steps"],
    )
)
class TaskPlanTool(Tool):
    """Maintain a visible execution plan for multi-step tasks."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self.note: str | None = None
        # 计划更新回调：AgentSession 借此把完整状态同步到 goal 树并按完成事件切 segment
        self.on_update: Callable[[list[dict[str, Any]]], None] | None = None
        # Production sessions bind immutable-trace verification. Direct tool
        # users retain structural reference validation for compatibility.
        self.evidence_verifier: Callable[..., bool] | None = None
        self.evidence_resolver: Callable[[str], list[int]] | None = None
        self._focus_id: str | None = None
        self._focus_label: str = ""
        self._focus_reason: str = ""
        self._strategy_id: str | None = None
        self._strategy_label: str = ""
        self._strategy_status: str = ""
        self.require_goal_binding = False
        self._state_path: Path | None = None

    def set_state_path(self, path: str | Path | None) -> None:
        """Persist the live plan beside the run so dashboards and resumes can inspect it."""
        self._state_path = Path(path) if path else None
        if self._state_path is not None and self._state_path.exists():
            try:
                saved = json.loads(self._state_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    self._focus_id = str(saved.get("focus_id") or "").strip() or None
                    self._focus_label = str(saved.get("focus_label") or "").strip()
                    self._focus_reason = str(saved.get("focus_reason") or "").strip()
                    self._strategy_id = str(saved.get("strategy_id") or "").strip() or None
                    self._strategy_label = str(saved.get("strategy_label") or "").strip()
                    self._strategy_status = str(saved.get("strategy_status") or "").strip()
                    self.note = str(saved.get("note") or "").strip() or None
                    steps = saved.get("steps", [])
                    self.steps = [dict(item) for item in steps if isinstance(item, dict)]
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                logger.warning("无法恢复 task_plan 状态：{}", self._state_path)
        self._persist()

    def bind_goal(
        self, goal_id: str | None, label: str = "", reason: str = "",
        *, strategy_id: str | None = None, strategy: str = "",
        strategy_status: str = "",
    ) -> None:
        """Bind the plan to the active focus and strategy."""
        goal_id = str(goal_id or "").strip() or None
        strategy_id = str(strategy_id or "").strip() or None
        if goal_id != self._focus_id or strategy_id != self._strategy_id:
            self.reset()
        self._focus_id = goal_id
        self._focus_label = str(label or "").strip()
        self._focus_reason = str(reason or "").strip()
        self._strategy_id = strategy_id
        self._strategy_label = str(strategy or "").strip()
        self._strategy_status = str(strategy_status or "").strip()
        self._persist()

    def reset(self) -> None:
        """新任务开始时清空计划。"""
        self.steps = []
        self.note = None
        self._persist()

    def seed_objective_steps(self, criteria: list[dict[str, Any]]) -> bool:
        """Initialize a plan from immutable parsed objective criteria.

        This runs before the first model action, so long tasks cannot postpone planning
        until most of the budget is already spent. Existing/resumed plans always win.
        """

        if self.steps:
            return False
        labels = [
            str(item.get("label") or item.get("key") or "").strip()
            for item in criteria if isinstance(item, dict)
        ]
        labels = [label for label in labels if label]
        if not labels:
            return False
        self.steps = [
            {"step": label, "status": "in_progress" if index == 0 else "pending"}
            for index, label in enumerate(labels)
        ]
        self.note = "由结构化完成契约自动初始化；状态只接受客观工具证据回填。"
        self._prev_texts = set(labels)
        self._persist()
        if self.on_update is not None:
            self.on_update([dict(item) for item in self.steps])
        return True

    def sync_objective_steps(self, criteria: list[dict[str, Any]]) -> None:
        """Project verified criterion state into the visible plan.

        自动初始化的计划由本方法全权管理状态；模型自己写的计划只做「把已验证的
        判据步骤升级为 completed」，不改动它的其余步骤。

        守卫此前要求整份计划仍是自动初始化的那份（note 前缀），后果是模型一旦
        按提示写下自己的计划，判据投影就永久停用——越听话失效越早。实证：一次
        run 里 step 43 模型改写计划后，``账号已创建`` 再没能标成 completed，
        目标节点只落到 superseded。
        """

        if not self.steps or not criteria:
            return
        valid_criteria = [item for item in criteria if isinstance(item, dict)]
        auto_seeded = str(self.note or "").startswith("由结构化完成契约")
        pending_seen = False
        changed = False
        updated: list[dict[str, Any]] = []
        for step in self.steps:
            item = dict(step)
            criterion = _criterion_for_step(item.get("step"), valid_criteria)
            refs = [str(ref) for ref in criterion.get("evidence_refs", []) if str(ref)]
            verified = bool(criterion.get("satisfied")) and bool(refs)
            if not auto_seeded and not verified:
                # 模型自管的计划：不认识的步骤、以及尚未验证的判据步骤，原样保留。
                updated.append(item)
                continue
            if verified:
                status = "completed"
                item["evidence"] = (
                    f"观测值 {criterion.get('observed_value')!r}；证据 {', '.join(refs)}"
                )[:_MAX_EVIDENCE_CHARS]
                # 判据的证据是 "step:388" 这样的字符串，而计划步骤与目标桥用的是
                # 步号整数。不换算就等于没有引用：PlanGoalBridge 会把这一步当成
                # 「未验证声明」，目标保持 open。
                step_refs = _step_numbers(refs)
                if step_refs:
                    item["evidence_refs"] = step_refs
                    # 标记来源：这行证据是运行时依据已回填的判据合成的，不是模型
                    # 写的完成声明。逐字摘录检查是用来防模型编造的，拿它审运行时
                    # 自己的措辞只会把这条通路堵死；引用本身仍照常校验。
                    item["evidence_source"] = "objective_criterion"
                    item["verification_status"] = "verified"
            elif not pending_seen:
                status = "in_progress"
                pending_seen = True
                item.pop("evidence", None)
                item.pop("evidence_refs", None)
            else:
                status = "pending"
                item.pop("evidence", None)
                item.pop("evidence_refs", None)
            changed = changed or item.get("status") != status or item != step
            item["status"] = status
            updated.append(item)
        if changed:
            self.steps = updated
            self._persist()
            # 必须与 seed_objective_steps / update() 一样通知。只落盘不通知，
            # 客观证据驱动的推进就永远到不了 goal 树——实证：一次 run 里
            # task_plan.json 记「账号已创建=completed，证据 step:388」，而
            # goal_state.json 的同名节点 501 步一直是 open，段一直 blocked。
            if self.on_update is not None:
                self.on_update([dict(item) for item in self.steps])

    def verified_completion_summary(self) -> str | None:
        """Return a deterministic summary when every declared step has evidence.

        This is used only by isolated evaluation runs. Normal interactive runs
        still let the model compose the user-facing final answer.
        """
        if not self.steps:
            return None
        completed: list[str] = []
        for item in self.steps:
            if item.get("status") != "completed":
                return None
            evidence = str(item.get("evidence") or "").strip()
            if not evidence or item.get("verification_status") != "verified":
                return None
            completed.append(f"- {item.get('step')}: {evidence}")
        return "Declared evaluation plan completed with evidence:\n" + "\n".join(completed)

    def _persist(self) -> None:
        if self._state_path is None:
            return
        payload = {
            "focus_id": self._focus_id,
            "focus_label": self._focus_label,
            "focus_reason": self._focus_reason,
            "strategy_id": self._strategy_id,
            "strategy_label": self._strategy_label,
            "strategy_status": self._strategy_status,
            "note": self.note,
            "steps": self.steps,
        }
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self._state_path)

    @property
    def name(self) -> str:
        return "task_plan"

    @property
    def description(self) -> str:
        return (
            "Update the task checklist with the full step list and an optional note. "
            "Keep at most one step in_progress. Completed reports are not verified outcomes; "
            "the runtime tracks evidence separately."
        )

    @property
    def exclusive(self) -> bool:
        return True

    def cast_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Normalize legacy integer refs before JSON-schema validation."""

        params = dict(params)
        steps = params.get("steps")
        if isinstance(steps, list):
            normalized_steps: list[Any] = []
            for raw in steps:
                if not isinstance(raw, dict):
                    normalized_steps.append(raw)
                    continue
                item = dict(raw)
                refs = item.get("evidence_refs")
                if isinstance(refs, list):
                    item["evidence_refs"] = [
                        f"step:{value}" if isinstance(value, int) and not isinstance(value, bool)
                        else value
                        for value in refs
                    ]
                normalized_steps.append(item)
            params["steps"] = normalized_steps
        return super().cast_params(params)

    async def execute(
        self,
        steps: list[dict[str, Any]],
        note: str | None = None,
        focus_id: str | None = None,
        strategy_id: str | None = None,
    ) -> str:
        # Legacy focus/strategy parameters remain accepted for resumed calls;
        # current bindings are runtime-owned, not a model-maintained protocol.
        # dict 值含 evidence_refs(list[int]) 等非 str，注解用 Any
        normalized: list[dict[str, Any]] = []
        in_progress = 0
        for raw in steps:
            if not isinstance(raw, dict):
                return "Error: each plan step must be an object with step and status."
            step = str(raw.get("step", "")).strip()
            status = str(raw.get("status", "")).strip().lower()
            if not step:
                return "Error: plan step text cannot be empty."
            if status not in _PLAN_STATUSES:
                return f"Error: invalid plan status '{status}'. Use one of: {', '.join(_PLAN_STATUSES)}."
            if status == "in_progress":
                in_progress += 1
            evidence = raw.get("evidence")
            item = {"step": step[:_MAX_STEP_CHARS], "status": status}
            if isinstance(evidence, str) and evidence.strip():
                item["evidence"] = evidence.strip()[:_MAX_EVIDENCE_CHARS]
            evidence_refs = raw.get("evidence_refs")
            if isinstance(evidence_refs, list):
                refs = _step_numbers([
                    f"step:{value}" if isinstance(value, int) and not isinstance(value, bool)
                    else str(value)
                    for value in evidence_refs
                ])
                if refs:
                    item["evidence_refs"] = refs
            if status == "completed":
                if not item.get("evidence_refs") and item.get("evidence"):
                    embedded = re.findall(r"step:\d+", item["evidence"], re.IGNORECASE)
                    if embedded:
                        item["evidence_refs"] = _step_numbers([ref.lower() for ref in embedded])
                        item["evidence"] = re.sub(
                            r"[\[（(]?\s*step:\d+\s*[\]）)]?", "", item["evidence"],
                            flags=re.IGNORECASE,
                        ).strip()
                if not item.get("evidence_refs") and item.get("evidence") and self.evidence_resolver:
                    item["evidence_refs"] = self.evidence_resolver(item["evidence"])
                verified = bool(
                    item.get("evidence") and item.get("evidence_refs")
                    and self.evidence_verifier
                    and self.evidence_verifier(item["evidence_refs"], item["evidence"])
                )
                item["verification_status"] = "verified" if verified else "unverified"
            retry_when = raw.get("retry_when")
            if isinstance(retry_when, str) and retry_when.strip():
                item["retry_when"] = retry_when.strip()[:_MAX_RETRY_WHEN_CHARS]
            normalized.append(item)

        if in_progress > 1:
            return "Error: keep at most one plan step in_progress."

        self.steps = normalized
        self.note = note.strip()[:_MAX_NOTE_CHARS] if isinstance(note, str) and note.strip() else None
        self._persist()
        if self.on_update is not None:
            try:
                self.on_update([dict(item) for item in self.steps])
            except Exception as exc:
                # 回填目标树是旁路增强，失败绝不能污染计划工具本身的结果
                logger.warning("task_plan 更新回调失败：{}", exc)
        output = self._format_plan()
        return output


    def _format_plan(self) -> str:
        lines = ["Current task plan:"]
        if self._focus_id:
            lines.append(f"Goal: [{self._focus_id}] {self._focus_label}")
        if self._focus_reason:
            lines.append(f"Goal reason: {self._focus_reason}")
        if self._strategy_id:
            suffix = f" · {self._strategy_status}" if self._strategy_status else ""
            lines.append(f"Strategy: [{self._strategy_id}] {self._strategy_label}{suffix}")
        if self.note:
            lines.append(f"Note: {self.note}")
        for index, item in enumerate(self.steps, 1):
            line = f"{index}. [{item['status']}] {item['step']}"
            if item["status"] == "completed":
                line += f" ({item.get('verification_status', 'unverified')})"
            if item["status"] == "completed" and item.get("evidence"):
                line += f" ⟨证据: {item['evidence']}⟩"
            if item["status"] == "completed" and item.get("evidence_refs"):
                refs = ", ".join(str(value) for value in item["evidence_refs"])
                line += f" ⟨引用步骤: {refs}⟩"
            if item["status"] == "blocked" and item.get("retry_when"):
                line += f" ⟨重试条件: {item['retry_when']}⟩"
            lines.append(line)
        return "\n".join(lines)
