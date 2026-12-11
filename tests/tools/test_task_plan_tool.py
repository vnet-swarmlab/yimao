import pytest

from sn_agent.tools.implementations.task_plan import TaskPlanTool


@pytest.mark.asyncio
async def test_task_plan_formats_current_plan() -> None:
    tool = TaskPlanTool()

    result = await tool.execute(
        steps=[
            {"step": "Inspect current CLI flow", "status": "completed", "evidence": "CLI flow was read"},
            {"step": "Add execution planning", "status": "in_progress"},
            {"step": "Run focused tests", "status": "pending"},
        ],
        note="Implement Codex-style execution state.",
    )

    assert "Current task plan:" in result
    assert "Note: Implement Codex-style execution state." in result
    assert "1. [completed] Inspect current CLI flow" in result
    assert "2. [in_progress] Add execution planning" in result
    assert tool.steps[1]["status"] == "in_progress"


@pytest.mark.asyncio
async def test_task_plan_rejects_multiple_in_progress_steps() -> None:
    tool = TaskPlanTool()

    result = await tool.execute(
        steps=[
            {"step": "One", "status": "in_progress"},
            {"step": "Two", "status": "in_progress"},
        ]
    )

    assert result == "Error: keep at most one plan step in_progress."
    assert tool.steps == []


def test_task_plan_schema_requires_steps() -> None:
    tool = TaskPlanTool()

    errors = tool.validate_params({})

    assert "missing required steps" in errors


def test_task_plan_normalizes_legacy_integer_refs_to_shared_step_tokens() -> None:
    tool = TaskPlanTool()
    params = tool.cast_params({
        "steps": [{
            "step": "verified",
            "status": "completed",
            "evidence": "done",
            "evidence_refs": [7, "step:8"],
        }],
    })

    assert params["steps"][0]["evidence_refs"] == ["step:7", "step:8"]
    assert tool.validate_params(params) == []


def test_objective_contract_seeds_plan_and_preserves_existing_plan() -> None:
    tool = TaskPlanTool()
    updates: list[list[dict]] = []
    tool.on_update = lambda steps: updates.append(steps)

    created = tool.seed_objective_steps([
        {"key": "account_created", "label": "账号已创建"},
        {"key": "exp", "label": "经验达到20000"},
    ])

    assert created is True
    assert tool.steps == [
        {"step": "账号已创建", "status": "in_progress"},
        {"step": "经验达到20000", "status": "pending"},
    ]
    assert updates == [tool.steps]
    assert tool.seed_objective_steps([{"label": "替换目标"}]) is False
    assert tool.steps[0]["step"] == "账号已创建"


def test_objective_contract_syncs_only_verified_criteria() -> None:
    tool = TaskPlanTool()
    tool.seed_objective_steps([
        {"key": "account_created", "label": "账号已创建"},
        {"key": "exp", "label": "经验达到20000"},
    ])

    tool.sync_objective_steps([
        {
            "key": "account_created",
            "label": "账号已创建",
            "satisfied": True,
            "observed_value": True,
            "evidence_refs": ["step:23"],
        },
        {
            "key": "exp",
            "label": "经验达到20000",
            "satisfied": False,
            "observed_value": 0,
            "evidence_refs": [],
        },
    ])

    assert tool.steps[0] == {
        "step": "账号已创建",
        "status": "completed",
        "evidence": "观测值 True；证据 step:23",
        # 步号整数是目标桥唯一认得的引用格式；缺了它这一步会被当成未验证声明。
        "evidence_refs": [23],
        # 证据文本由运行时合成，不适用「模型声明须逐字摘录」的检查。
        "evidence_source": "objective_criterion",
        "verification_status": "verified",
    }
    assert tool.steps[1] == {"step": "经验达到20000", "status": "in_progress"}


def test_objective_contract_does_not_complete_without_evidence_reference() -> None:
    tool = TaskPlanTool()
    tool.seed_objective_steps([{"key": "exp", "label": "经验达到20000"}])

    tool.sync_objective_steps([{
        "key": "exp",
        "label": "经验达到20000",
        "satisfied": True,
        "observed_value": 20_000,
        "evidence_refs": [],
    }])

    assert tool.steps == [{"step": "经验达到20000", "status": "in_progress"}]


@pytest.mark.asyncio
async def test_completed_report_without_evidence_remains_unverified() -> None:
    tool = TaskPlanTool()
    result = await tool.execute(steps=[{"step": "登录游戏", "status": "completed"}])
    assert "(unverified)" in result
    assert tool.steps[0]["verification_status"] == "unverified"
    assert tool.verified_completion_summary() is None


@pytest.mark.asyncio
async def test_verified_completion_summary_requires_all_steps_complete() -> None:
    tool = TaskPlanTool()
    await tool.execute(steps=[
        {"step": "执行", "status": "completed", "evidence": "命令返回成功"},
        {"step": "汇总", "status": "in_progress"},
    ])
    assert tool.verified_completion_summary() is None

    await tool.execute(steps=[
        {"step": "执行", "status": "completed", "evidence": "命令返回成功"},
        {"step": "汇总", "status": "completed", "evidence": "报告已生成"},
    ])
    assert tool.verified_completion_summary() is None
    tool.evidence_resolver = lambda quote: [1]
    tool.evidence_verifier = lambda refs, quote: refs == [1]
    await tool.execute(steps=[{"step": "汇总", "status": "completed", "evidence": "报告已生成"}])
    assert "报告已生成" in tool.verified_completion_summary()


@pytest.mark.asyncio
async def test_evidence_and_retry_when_rendered() -> None:
    tool = TaskPlanTool()

    result = await tool.execute(steps=[
        {
            "step": "登录游戏",
            "status": "completed",
            "evidence": "看到「欢迎回来」提示",
            "evidence_refs": [3, 3, 2],
        },
        {"step": "打铁", "status": "blocked", "retry_when": "气血恢复到 80% 以上"},
        {"step": "练剑", "status": "in_progress"},
    ])

    assert "1. [completed] 登录游戏 (unverified) ⟨证据: 看到「欢迎回来」提示⟩" in result
    assert "⟨引用步骤: 2, 3⟩" in result
    assert "2. [blocked] 打铁 ⟨重试条件: 气血恢复到 80% 以上⟩" in result
    assert tool.steps[0]["evidence"] == "看到「欢迎回来」提示"
    assert tool.steps[0]["evidence_refs"] == [2, 3]
    assert tool.steps[1]["retry_when"] == "气血恢复到 80% 以上"
    # 非 completed/blocked 的步骤不带附注
    assert "3. [in_progress] 练剑" in result and "⟨" not in result.splitlines()[-1]


@pytest.mark.asyncio
async def test_replanning_keeps_latest_user_visible_checklist() -> None:
    tool = TaskPlanTool()

    first = await tool.execute(steps=[{"step": "方案A", "status": "in_progress"}])
    assert "警告" not in first
    second = await tool.execute(steps=[{"step": "方案B", "status": "in_progress"}])
    assert "警告" not in second
    third = await tool.execute(steps=[{"step": "方案C", "status": "in_progress"}])
    assert "Plan update deferred" not in third
    assert "Current task plan:" in third
    assert tool.steps == [{"step": "方案C", "status": "in_progress"}]


@pytest.mark.asyncio
async def test_new_concrete_blocker_allows_plan_recovery() -> None:
    tool = TaskPlanTool()
    await tool.execute(steps=[{"step": "方案A", "status": "in_progress"}])
    await tool.execute(steps=[{"step": "方案B", "status": "in_progress"}])

    result = await tool.execute(steps=[
        {"step": "方案B", "status": "blocked", "retry_when": "服务恢复后"},
        {"step": "方案C", "status": "in_progress"},
    ])

    assert "Plan update deferred" not in result
    assert tool.steps[0]["status"] == "blocked"


@pytest.mark.asyncio
async def test_idle_rewrite_does_not_reset_for_unverified_references() -> None:
    tool = TaskPlanTool()
    tool.evidence_verifier = lambda refs, claim=None: False
    await tool.execute(steps=[{"step": "方案A", "status": "in_progress"}])
    await tool.execute(steps=[{"step": "方案B", "status": "in_progress"}])

    rejected = await tool.execute(steps=[
        {"step": "伪完成", "status": "completed", "evidence": "声称完成", "evidence_refs": [999]},
        {"step": "方案C", "status": "in_progress"},
    ])

    assert "Plan update deferred" not in rejected
    assert tool.steps[0]["verification_status"] == "unverified"
    assert tool.steps[1]["step"] == "方案C"


@pytest.mark.asyncio
async def test_rewrite_streak_resets_on_completion_and_reset() -> None:
    tool = TaskPlanTool()

    await tool.execute(steps=[{"step": "方案A", "status": "in_progress"}])
    await tool.execute(steps=[{"step": "方案B", "status": "in_progress"}])
    # 有步骤新完成 → 计数归零
    done = await tool.execute(steps=[
        {"step": "方案B", "status": "completed", "evidence": "输出验证", "evidence_refs": [1]},
    ])
    assert "警告" not in done
    again = await tool.execute(steps=[
        {"step": "方案B", "status": "completed", "evidence": "输出验证", "evidence_refs": [1]},
        {"step": "方案D", "status": "in_progress"},
    ])
    assert "警告" not in again
    # reset 清空限流状态
    tool.reset()
    assert tool.steps == []


@pytest.mark.asyncio
async def test_status_only_update_is_not_a_rewrite() -> None:
    tool = TaskPlanTool()

    await tool.execute(steps=[{"step": "探路", "status": "pending"}])
    # 仅状态推进（文本不变）不计为重写
    await tool.execute(steps=[{"step": "探路", "status": "in_progress"}])
    result = await tool.execute(steps=[{"step": "探路", "status": "in_progress"}])
    assert "警告" not in result


@pytest.mark.asyncio
async def test_runtime_binding_does_not_require_model_to_copy_ids() -> None:
    tool = TaskPlanTool()
    tool.require_goal_binding = True
    tool.bind_goal("g_1", "完成目标", strategy_id="s_1", strategy="验证路线")

    missing = await tool.execute(
        steps=[{"step": "执行路线", "status": "in_progress"}],
        focus_id="g_1",
    )
    wrong = await tool.execute(
        steps=[{"step": "执行路线", "status": "in_progress"}],
        focus_id="g_1",
        strategy_id="s_old",
    )
    accepted = await tool.execute(
        steps=[{"step": "执行路线", "status": "in_progress"}],
        focus_id="g_1",
        strategy_id="s_1",
    )

    assert "Strategy: [s_1] 验证路线" in missing
    assert "Strategy: [s_1] 验证路线" in wrong
    assert "Strategy: [s_1] 验证路线" in accepted


@pytest.mark.asyncio
async def test_strategy_change_discards_old_plan_for_same_focus() -> None:
    tool = TaskPlanTool()
    tool.bind_goal("g_1", "完成目标", strategy_id="s_1", strategy="旧策略")
    await tool.execute(
        steps=[{"step": "旧策略步骤", "status": "in_progress"}],
        focus_id="g_1",
        strategy_id="s_1",
    )

    tool.bind_goal("g_1", "完成目标", strategy_id="s_2", strategy="新策略")

    assert tool.steps == []
    assert tool._focus_id == "g_1"
    assert tool._strategy_id == "s_2"


def test_goal_agent_mode_does_not_seed_misleading_plan():
    """Goal 接管时不预置判据计划：判据只覆盖任务里可量化的一小部分，
    预置出来的「一步、已完成」会与目标树的真实进度矛盾。"""
    from types import SimpleNamespace

    from sn_agent.runtime.agent import AgentSession

    session = AgentSession()
    plan = TaskPlanTool()
    session.registry = SimpleNamespace(get=lambda name: plan if name == "task_plan" else None)
    session._completion_contract = SimpleNamespace(
        criteria=[SimpleNamespace(to_dict=lambda: {"key": "account", "label": "账号已创建"})]
    )

    # Goal 未接管（_action_review 为 None）：保持原行为，预置可见计划
    session._action_review = None
    session._evaluation_mode = False
    session._seed_objective_plan()
    assert [item["step"] for item in plan.steps] == ["账号已创建"]

    # Goal 接管：不再预置
    plan.reset()
    session._action_review = object()
    session._seed_objective_plan()
    assert plan.steps == []

    # 评测模式例外：确定性摘要依赖预置步骤
    session._evaluation_mode = True
    session._seed_objective_plan()
    assert [item["step"] for item in plan.steps] == ["账号已创建"]
