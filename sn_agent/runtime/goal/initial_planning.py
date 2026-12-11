"""Initial planning for the authoritative Goal control plane."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sn_agent.runtime.goal.gameplay_policy import GAMEPLAY_SOURCE_POLICY
from sn_agent.runtime.goal.goal_agent import (
    GoalExpansion,
    InitialGoalPlan,
    validate_expansions,
)
from sn_agent.runtime.goal.memory_policy import effective_task_text
from sn_agent.runtime.goal.planning import (
    EXPLORATION_ACTION_RULES,
    GOAL_GRANULARITY_RULES,
    GoalExpansionPayload,
)
from sn_agent.runtime.goal.startup_memory_context import with_goal_startup_memory
from sn_agent.runtime.goal.structured_output import request_structured_json


class _InitialGoalPlanPayload(BaseModel):
    planning_summary: str = ""
    subgoals: list[str] = Field(default_factory=list)
    new_subgoals: list[GoalExpansionPayload] = Field(default_factory=list)


async def plan_initial_subgoals(
    session: Any, text: str, *,
    conversation: list[dict[str, Any]] | None = None,
    internal_task_policy: str = "",
    memory_reference: dict[str, Any] | None = None,
) -> InitialGoalPlan:
    prompt = (
        "你是 Goal Agent。先形成一段简洁、可审计的初始规划摘要，再根据用户目标生成"
        "必要的阶段父目标、一个当前可验证子目标，以及已有依据的后续待执行阶段。planning_summary 是自由形式的决策摘要，"
        "应说明你如何理解终极目标、当前关键未知，以及为什么此刻选择该子目标；它不是隐藏思维链。"
        "不要预先猜测尚未观察到的机制；已经明确的阶段可列为待执行，未知后续等真实 Observation 后再生长。"
        "只输出 JSON，包含 planning_summary 和 new_subgoals 数组（旧 subgoals 留空）。"
        "new_subgoals 每项包含 description、parent_id、relation、local_id、goal_type。"
        "任务根目标的 ID 为 g0；最外层节点 parent_id=g0，嵌套节点引用数组前面节点的 local_id。"
        "local_id 使用临时名称，不能猜测正式 gN ID。goal_type 为 phase、current 或 pending，"
        "必须且只能有一个 current；current/pending 是具体叶子，phase 保留任务完整完成标准。"
        "relation 使用 requires、explores、verifies、follows 等合法关系，通常子阶段 requires 父任务。"
        "description 只写可验证的世界结果，不写命令、代码或操作教程。"
        "不要执行任务，不要使用固定模板，不要加入无关工作区操作。"
        "用户明确列出的全部编号要求与顺序必须保留在阶段规划中；"
        "可先派发一个当前目标，但不能把尚未派发的要求当作不存在。"
        "任务机制未知时探索前置条件，不能自行改写用户的完成标准。"
    )
    prompt += GOAL_GRANULARITY_RULES + EXPLORATION_ACTION_RULES + GAMEPLAY_SOURCE_POLICY
    # Goal-side requests must use the same streaming transport as normal
    # Action conversation.  Some configured Anthropic-compatible gateways
    # accept the streaming Messages endpoint but fail on the non-streaming one.
    def _validate(payload: _InitialGoalPlanPayload) -> InitialGoalPlan:
        planning_summary = payload.planning_summary.strip()
        if not planning_summary:
            raise ValueError("Goal Agent did not return an initial planning summary")
        if payload.new_subgoals:
            expansions = tuple(GoalExpansion(
                item.description.strip(), item.parent_id.strip(), item.relation.strip(),
                local_id=item.local_id.strip(), is_current=item.goal_type == "current",
                resume_goal_id=(item.resume_goal_id or "").strip() or None,
                is_pending=item.goal_type == "pending",
            ) for item in payload.new_subgoals)
            validate_expansions(expansions, {"g0"})
            if any(item.resume_goal_id for item in expansions):
                raise ValueError("initial planning has no Current Goal to resume")
            return InitialGoalPlan(planning_summary, (), expansions=expansions)
        subgoals = tuple(item.strip() for item in payload.subgoals if item.strip())[:1]
        if not subgoals:
            raise ValueError("Goal Agent did not return initial subgoals")
        return InitialGoalPlan(planning_summary, subgoals)

    run_dir = getattr(session, "run_dir", None)
    messages = [
        {"role": "system", "content": prompt},
        *(conversation or []),
        {"role": "user", "content": (
            "[USER TASK — DISPLAY TEXT]\n" + text
            + "\n\n[INTERNAL EFFECTIVE TASK — APPLY ONLY WHEN mode=task]\n"
            + effective_task_text(text, internal_task_policy)
        )},
    ]
    result = await request_structured_json(
        session._provider,
        with_goal_startup_memory(messages, memory_reference),
        schema=_InitialGoalPlanPayload,
        schema_name="goal_initial_plan",
        validator=_validate,
        call_kwargs={
            "tools": [],
            "model": session.config.agents.defaults.model,
            "temperature": 0,
            "retry_mode": session.config.agents.defaults.provider_retry_mode,
            "caller": "goal_initial_planner",
            "max_tokens": int(getattr(session.config.agents.defaults, "goal_reflection_max_tokens", 32_768)),
        },
        audit_path=(Path(run_dir) / "goal_model_attempts.jsonl") if run_dir else None,
        audit_context={"phase": "initial_planning"},
    )
    plan = result.value
    return InitialGoalPlan(
        planning_summary=plan.planning_summary,
        subgoals=plan.subgoals,
        raw_model_response=result.raw_response,
        expansions=plan.expansions,
    )
