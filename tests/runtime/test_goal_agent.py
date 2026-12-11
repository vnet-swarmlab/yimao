import pytest

from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.decision_conflict import GoalDecisionConflict
from sn_agent.runtime.goal.goal_agent import GoalAgent, GoalDecision, GoalExpansion
from sn_agent.runtime.goal.observation_store import StoredEvidence, StoredObservation


def _stored(authorization_id: str, *, verified: bool) -> StoredObservation:
    return StoredObservation(
        report_id="obs-1",
        authorization_id=authorization_id,
        summary="已进入扬州",
        extras={},
        evidence=(StoredEvidence("step:3", verified, "trace references verified"),),
    )


def test_goal_agent_completes_current_goal_only_with_verified_observation_evidence(tmp_path):
    """If verified evidence is removed, a Goal Agent must not close the root goal."""
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task(
        "进入扬州",
        run_dir=tmp_path,
        handoff=handoff,
        decide=lambda _observation: GoalDecision.completed("扬州已确认"),
    )
    authorization = goal.dispatch("进入扬州", "连接并确认扬州", {"exec"})
    handoff.submit_report(authorization.authorization_id, "已进入扬州", ("step:3",))

    review = goal.receive_observation(_stored(authorization.authorization_id, verified=True))

    assert review.kind == "completed"
    root = goal.runtime.tree.get(goal.runtime.tree.root_id)
    assert root.status == "completed"
    assert root.verification_status == "verified"
    assert "step:3" in " ".join(root.evidence)


def test_unverified_completion_raises_conflict_before_changing_tree(tmp_path):
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task(
        "进入扬州",
        run_dir=tmp_path,
        handoff=handoff,
        decide=lambda _observation: GoalDecision.completed("扬州已确认"),
    )
    authorization = goal.dispatch("进入扬州", "确认地点", {"exec"})
    handoff.submit_report(authorization.authorization_id, "似乎进入扬州", ("step:3",))

    before = goal.runtime.tree.to_dict()
    with pytest.raises(GoalDecisionConflict) as error:
        goal.receive_observation(_stored(authorization.authorization_id, verified=False))
    assert error.value.conflicts[0]["code"] == "missing_completion_evidence"
    assert goal.runtime.tree.to_dict() == before
    assert goal.runtime.tree.focus().status == "open"


def test_repeating_unsupported_completion_never_implicitly_overrides_conflict(tmp_path):
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task(
        "进入扬州",
        run_dir=tmp_path,
        handoff=handoff,
        decide=lambda _observation: GoalDecision.completed("Goal 再次确认已经完成"),
    )

    first_authorization = goal.dispatch("进入扬州", "确认地点", {"exec"})
    handoff.submit_report(first_authorization.authorization_id, "文字交接，没有登记证据", ())
    for _ in range(2):
        with pytest.raises(GoalDecisionConflict):
            goal.receive_observation(_stored(first_authorization.authorization_id, verified=False))
    root = goal.runtime.tree.get(goal.runtime.tree.root_id)
    assert root.status == "open"
    assert root.verification_status == "unverified"


def test_conflicting_completion_does_not_persist_partial_goal_changes(tmp_path):
    from sn_agent.runtime.goal_runtime import GoalRuntime

    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("进入扬州", run_dir=tmp_path, handoff=handoff)
    authorization = goal.dispatch("进入扬州", "确认地点", {"exec"})
    handoff.submit_report(authorization.authorization_id, "文字交接，没有登记证据", ())
    with pytest.raises(GoalDecisionConflict):
        goal.receive_observation(
            _stored(authorization.authorization_id, verified=False),
            decision=GoalDecision.completed("第一次完成判断"),
        )

    restored = GoalRuntime.load(tmp_path / "goal_state.json")

    assert restored is not None
    assert restored.tree.get("g0").status == "open"
    assert not restored.completion_evidence_guard_notices


def test_initial_analysis_creates_a_subgoal_before_any_action_is_authorized(tmp_path):
    goal = GoalAgent.for_task("用户的最终目标", run_dir=tmp_path, handoff=HandoffCoordinator())
    generated = "由 Goal Agent 针对该目标生成的首个子目标"
    focus = goal.prepare_initial_goal([generated])
    root = goal.runtime.tree.get(goal.runtime.tree.root_id)

    assert focus.parent_id == root.goal_id
    assert focus.description == generated
    assert root.description == "用户的最终目标"

    current = goal.dispatch(focus.goal_id, focus.description)
    assert current.root_goal == "用户的最终目标"
    assert current.instruction == generated
    assert [item.description for item in current.active_goal_branch] == [
        "用户的最终目标", generated,
    ]


def test_action_context_contains_only_root_to_current_branch(tmp_path):
    goal = GoalAgent.for_task("终极目标", run_dir=tmp_path, handoff=HandoffCoordinator())
    root_id = goal.runtime.tree.root_id
    parent_id = goal.runtime.tree.add_goal("当前阶段", root_id, "follows")
    current_id = goal.runtime.tree.add_goal("当前前置目标", parent_id, "requires")
    goal.runtime.tree.add_goal("兄弟分支不能暴露", parent_id, "alternative")
    goal.runtime.tree.add_goal("根节点的其他分支不能暴露", root_id, "explores")

    current = goal.dispatch(current_id, "当前前置目标")

    assert [item.goal_id for item in current.active_goal_branch] == [
        root_id, parent_id, current_id,
    ]
    descriptions = [item.description for item in current.active_goal_branch]
    assert descriptions == ["终极目标", "当前阶段", "当前前置目标"]
    assert all("不能暴露" not in description for description in descriptions)


def test_satisfied_current_goal_cannot_remain_open_under_a_continue_decision(tmp_path):
    """The state machine, not the model's outcome label, owns verified transitions."""
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("成为高手", run_dir=tmp_path, handoff=handoff)
    focus = goal.prepare_initial_goal(["连接服务并出现登录提示"])
    authorization = goal.dispatch(focus.goal_id, focus.description, {"exec"})
    handoff.submit_report(
        authorization.authorization_id,
        "连接成功并出现登录提示",
        ("step:3",),
    )
    contradictory = GoalDecision(
        kind="continue",
        reflection="当前连接目标已经满足，应进入登录阶段",
        next_goal_id="g2",
        next_instruction="使用当前连接读取登录提示并推进登录",
        expansions=(GoalExpansion("完成角色登录", goal.runtime.tree.root_id, "follows"),),
        current_goal_satisfied=True,
        completion_evidence_refs=("step:3",),
    )

    review = goal.receive_observation(
        _stored(authorization.authorization_id, verified=True),
        decision=contradictory,
    )

    assert review.kind == "completed"
    assert goal.runtime.tree.get(focus.goal_id).status == "completed"
    assert goal.runtime.tree.get(focus.goal_id).verification_status == "verified"
    assert "step:3" in " ".join(goal.runtime.tree.get(focus.goal_id).evidence)
    assert review.next_goal_id not in {None, focus.goal_id, goal.runtime.tree.root_id}
    assert goal.runtime.tree.get(review.next_goal_id).description == "完成角色登录"
    assert review.next_instruction == "完成角色登录"


def test_relation_alias_is_normalized_without_losing_the_new_goal(tmp_path):
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("成为高手", run_dir=tmp_path, handoff=handoff)
    focus = goal.prepare_initial_goal(["确认连接"])
    authorization = goal.dispatch(focus.goal_id, focus.description, {"exec"})
    handoff.submit_report(authorization.authorization_id, "连接成功", ("step:3",))
    decision = GoalDecision.completed(
        "连接已确认",
        next_goal_id="g2",
        next_instruction="根据真实登录提示继续交互",
        expansions=(GoalExpansion(
            "完成角色登录并进入可交互场景",
            goal.runtime.tree.root_id,
            "continues",
        ),),
        completion_evidence_refs=("step:3",),
    )

    review = goal.receive_observation(
        _stored(authorization.authorization_id, verified=True), decision=decision,
    )

    created = goal.runtime.tree.get(review.next_goal_id)
    assert created.description == "完成角色登录并进入可交互场景"
    assert created.relation == "follows"
    assert created.description == review.next_instruction


def test_invalid_next_goal_never_promotes_action_instruction_into_goal_tree(tmp_path):
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("成为高手", run_dir=tmp_path, handoff=handoff)
    focus = goal.prepare_initial_goal(["确认连接"])
    authorization = goal.dispatch(focus.goal_id, focus.description, {"exec"})
    handoff.submit_report(authorization.authorization_id, "连接成功", ("step:3",))
    operational_instruction = "使用 python3 recv 循环并处理协议控制码后继续登录"
    decision = GoalDecision.completed(
        "连接已确认",
        next_goal_id="g99",
        next_instruction=operational_instruction,
        completion_evidence_refs=("step:3",),
    )

    review = goal.receive_observation(
        _stored(authorization.authorization_id, verified=True), decision=decision,
    )

    assert review.kind == "ask"
    assert review.next_goal_id is None
    assert all(
        node.description != operational_instruction
        for node in goal.runtime.tree.all_goals()
    )


def test_unsatisfied_continue_records_verified_progress_without_changing_goal(tmp_path):
    """Continue may gather evidence, but cannot silently advance to another goal."""
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("完成两阶段任务", run_dir=tmp_path, handoff=handoff)
    first = goal.prepare_initial_goal(["确认连接", "完成登录"])
    authorization = goal.dispatch(first.goal_id, first.description, {"exec"})
    handoff.submit_report(authorization.authorization_id, "只收到部分横幅", ("step:3",))
    decision = GoalDecision.continue_goal(
        "已取得横幅，但尚未出现登录提示",
        next_goal_id="g2",
        next_instruction="继续读取直到出现登录提示",
        completion_evidence_refs=("step:3",),
    )

    review = goal.receive_observation(
        _stored(authorization.authorization_id, verified=True),
        decision=decision,
    )

    assert review.kind == "continue"
    assert review.next_goal_id == first.goal_id
    assert goal.runtime.tree.focused_goal_id == first.goal_id
    assert goal.runtime.tree.get(first.goal_id).status == "open"
    assert "step:3" in " ".join(goal.runtime.tree.get(first.goal_id).evidence)


def test_new_evidence_refines_open_phase_into_current_leaf(tmp_path):
    """A discovered condition grows downward without completing its broad parent."""
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("完成长期任务", run_dir=tmp_path, handoff=handoff)
    phase = goal.prepare_initial_goal(["完成当前阶段"])
    authorization = goal.dispatch(phase.goal_id, phase.description)
    handoff.submit_report(
        authorization.authorization_id,
        "发现了一个明确、可执行且可验证的阶段条件",
        ("step:3",),
    )
    decision = GoalDecision.continue_goal(
        "当前阶段尚未完成，但新证据给出了一个应先完成的具体条件",
        next_instruction="完成新发现的具体条件并确认结果",
        expansions=(GoalExpansion(
            "完成新发现的具体条件并确认结果",
            phase.goal_id,
            "requires",
            local_id="current_condition",
            is_current=True,
        ),),
        completion_evidence_refs=("step:3",),
    )

    review = goal.receive_observation(
        _stored(authorization.authorization_id, verified=True),
        decision=decision,
    )

    assert goal.runtime.tree.get(phase.goal_id).status == "open"
    assert review.kind == "continue"
    assert review.next_goal_id != phase.goal_id
    child = goal.runtime.tree.get(review.next_goal_id)
    assert child.parent_id == phase.goal_id
    assert child.description == "完成新发现的具体条件并确认结果"
    assert goal.runtime.tree.focused_goal_id == child.goal_id


def test_one_reflection_can_create_phase_and_select_nested_current_leaf(tmp_path):
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("完成长期任务", run_dir=tmp_path, handoff=handoff)
    first = goal.prepare_initial_goal(["验证初始条件"])
    authorization = goal.dispatch(first.goal_id, first.description)
    handoff.submit_report(authorization.authorization_id, "初始条件已满足", ("step:3",))
    decision = GoalDecision.completed(
        "初始条件已经验证，进入下一阶段",
        next_instruction="确认下一阶段的第一个可验证结果",
        expansions=(
            GoalExpansion(
                "完成包含若干结果的下一阶段",
                goal.runtime.tree.root_id,
                "follows",
                local_id="phase_next",
            ),
            GoalExpansion(
                "确认下一阶段的第一个可验证结果",
                "phase_next",
                "requires",
                local_id="current_next",
                is_current=True,
            ),
        ),
        completion_evidence_refs=("step:3",),
    )

    review = goal.receive_observation(
        _stored(authorization.authorization_id, verified=True),
        decision=decision,
    )

    current = goal.runtime.tree.get(review.next_goal_id)
    parent = goal.runtime.tree.get(current.parent_id)
    assert current.description == "确认下一阶段的第一个可验证结果"
    assert parent.description == "完成包含若干结果的下一阶段"
    assert parent.parent_id == goal.runtime.tree.root_id
    assert goal.runtime.tree.focused_goal_id == current.goal_id


def test_verified_action_evidence_survives_malformed_model_reference_list(tmp_path):
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("进入扬州", run_dir=tmp_path, handoff=handoff)
    authorization = goal.dispatch("进入扬州", "确认地点", {"exec"})
    handoff.submit_report(authorization.authorization_id, "观察到一些输出", ("step:3",))
    decision = GoalDecision.completed(
        "声称目标满足但没有指出完成证据",
        next_instruction="继续下一阶段",
        completion_evidence_refs=(),
        raw_model_response='{"current_goal_status":"satisfied"}',
    )

    review = goal.receive_observation(
        _stored(authorization.authorization_id, verified=True),
        decision=decision,
    )

    assert review.kind == "completed"
    root = goal.runtime.tree.get(goal.runtime.tree.root_id)
    assert root.status == "completed"
    assert root.verification_status == "verified"


def _stalled(authorization_id: str) -> StoredObservation:
    return StoredObservation(
        report_id="obs-1",
        authorization_id=authorization_id,
        summary="长时间没有新线索",
        extras={"background_review": {"reason": "stalled", "evidence_refs": ["step:3"]}},
        evidence=(StoredEvidence("step:3", True, "trace references verified"),),
    )


def _two_leaves(tmp_path):
    handoff = HandoffCoordinator()
    goal = GoalAgent.for_task("查明两件事", run_dir=tmp_path, handoff=handoff)
    first = goal.prepare_initial_goal(["查明甲", "查明乙"])
    sibling = next(
        item for item in goal.runtime.tree.children(goal.runtime.tree.root_id)
        if item.goal_id != first.goal_id
    )
    authorization = goal.dispatch(first.goal_id, first.description, {"exec"})
    handoff.submit_report(authorization.authorization_id, "没有新线索", ("step:3",))
    return goal, first, sibling, authorization


def test_stalled_continue_moves_focus_to_a_sibling_without_completing_the_stuck_goal(tmp_path):
    goal, first, sibling, authorization = _two_leaves(tmp_path)
    decision = GoalDecision.continue_goal(
        "同一路线连续停滞且无新线索，改查并列目标",
        next_goal_id=sibling.goal_id,
        next_instruction=sibling.description,
        completion_evidence_refs=("step:3",),
    )

    review = goal.receive_observation(_stalled(authorization.authorization_id), decision=decision)

    assert review.kind == "continue"
    assert review.next_goal_id == sibling.goal_id
    assert review.next_instruction == sibling.description
    assert goal.runtime.tree.focused_goal_id == sibling.goal_id
    assert goal.runtime.tree.get(first.goal_id).status == "open"


def test_ordinary_continue_still_ignores_next_goal_id(tmp_path):
    goal, first, sibling, authorization = _two_leaves(tmp_path)
    decision = GoalDecision.continue_goal(
        "继续", next_goal_id=sibling.goal_id, next_instruction="继续", completion_evidence_refs=("step:3",),
    )

    review = goal.receive_observation(_stored(authorization.authorization_id, verified=True), decision=decision)

    assert review.next_goal_id == first.goal_id
    assert goal.runtime.tree.focused_goal_id == first.goal_id


def test_stalled_switch_rejects_phase_root_and_unknown_targets(tmp_path):
    goal, first, sibling, authorization = _two_leaves(tmp_path)
    observation = _stalled(authorization.authorization_id)
    goal.runtime.tree.get(sibling.goal_id).goal_type = "phase"
    for target in (sibling.goal_id, goal.runtime.tree.root_id, "g99"):
        decision = GoalDecision.continue_goal("换", next_goal_id=target, next_instruction="换")
        with pytest.raises(ValueError):
            goal.stalled_switch_target(decision, observation, first.goal_id)
        # Direct callers fall back to the stuck goal instead of switching.
        review = goal.receive_observation(observation, decision=decision)
        assert review.next_goal_id == first.goal_id


def test_stalled_switch_rejects_a_finished_target(tmp_path):
    goal, first, sibling, authorization = _two_leaves(tmp_path)
    goal.runtime.tree.complete(sibling.goal_id, "已完成")
    decision = GoalDecision.continue_goal("换", next_goal_id=sibling.goal_id, next_instruction="换")
    with pytest.raises(ValueError, match="open"):
        goal.stalled_switch_target(decision, _stalled(authorization.authorization_id), first.goal_id)
