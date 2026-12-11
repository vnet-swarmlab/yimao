import json

from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.goal_agent import GoalAgent
from sn_agent.runtime.goal.model_context import build_goal_context
from sn_agent.runtime.goal.observation_store import StoredObservation
from sn_agent.runtime.goal.observer_context import build_observer_context


def test_observer_keeps_acceptance_and_recovery_without_full_tree_or_evidence(tmp_path):
    root = "按顺序完成任务；始终保留备用资源"
    goal = GoalAgent.for_task(root, run_dir=tmp_path, handoff=HandoffCoordinator())
    tree = goal.runtime.tree
    parent = tree.add_goal("验证交付结果", parent_id=tree.root_id)
    description = "恢复访问条件" * 1000 + "验收必须有服务端确认"
    current = tree.add_goal(description, parent_id=parent)
    tree.get(current).resume_goal_id = parent
    instruction = description + "，确认后再继续原任务"
    goal.dispatch(current, instruction, user_guidance="禁止删除远端数据")
    memory = "当前会话失效；尚未恢复"
    observation = StoredObservation("r1", goal.handoff.active_authorization.task_id,
                                    "检查近期轨迹", {"working_memory": memory}, ())
    before_growth = build_observer_context(goal)
    for index in range(40):
        sibling = tree.add_goal(f"unrelated-{index}", parent_id=tree.root_id)
        tree.get(sibling).evidence.append("archived-evidence" * 1000)
        if index % 2:
            tree.complete(sibling, "已验证")
    before = json.dumps(goal.runtime.to_dict(), ensure_ascii=False)
    formal_before = build_goal_context(goal, observation)
    payload = build_observer_context(goal)
    assert payload == before_growth  # More siblings/history cannot bloat observer input.
    assert payload["current_goal"]["description"] == description
    assert payload["current_instruction"] == instruction
    assert payload["current_goal"]["resume_goal_id"] == parent
    assert payload["ancestor_goals"][0]["description"] == "用户根任务（完整任务清单由程序维护，未在此展开）"
    assert root not in json.dumps(payload, ensure_ascii=False)
    assert payload["user_guidance"] == "禁止删除远端数据"
    assert "archived-evidence" not in json.dumps(payload)
    assert "goal_tree" not in payload
    assert json.dumps(goal.runtime.to_dict(), ensure_ascii=False) == before
    assert build_goal_context(goal, observation) == formal_before
    assert "archived-evidence" in formal_before  # Formal review still has its full view.


def test_observer_keeps_relevant_requirement_text_and_order(tmp_path):
    goal = GoalAgent.for_task(
        "依次完成：\nP3-01 发布测试结果，必须有接收回执\nP3-010 清理临时缓存",
        run_dir=tmp_path, handoff=HandoffCoordinator(),
    )
    current = goal.runtime.tree.add_goal("完成P3-01的交付", parent_id="g0")
    goal.dispatch(current, "完成P3-01的交付")
    payload = build_observer_context(goal)
    requirements = payload["task_requirements"]
    assert requirements["omitted_items"] == 1
    assert [row["requirement_id"] for row in requirements["current_branch_items"]] == ["P3-01"]
    assert "必须有接收回执" in requirements["current_branch_items"][0]["description"]


def test_observer_bounds_recent_discussion_without_working_memory(tmp_path):
    goal = GoalAgent.for_task("验证流程", run_dir=tmp_path, handoff=HandoffCoordinator())
    node = goal.prepare_initial_goal(["确认一次有效回执"])
    goal.dispatch(node.goal_id, node.description)
    rows = [{
        "report_id": f"r{i}", "goal_id": node.goal_id, "report_kind": "consultation",
        "outcome": "continue", "action_message": f"反馈{i}:" + "详细过程" * 1000,
        "action_advisory": f"建议{i}:" + "完整建议" * 1000,
        "discussion_summary": "此前失败，当前改用新方法" + "历史" * 2000 + "等待验证回执",
        "reflection": "redundant-reflection" * 1000,
    } for i in range(8)]
    journal = tmp_path / "goal_reflections.jsonl"
    journal.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows))
    original = journal.read_bytes()
    legacy_memory = json.dumps({
        "ultimate_goal": "duplicate-root", "active_goal": "duplicate-current",
        "completed_goal_ids": ["g-old"], "last_applied_event_id": "event-bookkeeping",
        "status": "访问失败", "constraints": ["保留备用资源"],
        "active_resources": ["proc-live"], "open_questions": ["入口尚未验证"],
    }, ensure_ascii=False)
    payload = build_observer_context(goal, legacy_memory)
    assert "working_memory_excerpt" not in payload
    strategy = payload["strategy_history"]
    assert strategy["latest_action_feedback"].startswith("反馈7:")
    assert len(strategy["latest_action_feedback"]) <= 400
    assert strategy["latest_goal_advisory"].startswith("建议7:")
    assert len(strategy["latest_goal_advisory"]) <= 500
    assert strategy["recent_issue_fingerprints"] == []
    assert "discussion_history" not in payload
    assert "internal_task_policy" not in payload
    assert "redundant-reflection" not in json.dumps(payload)
    assert journal.read_bytes() == original

    legacy = "当前会话失效" + "长篇旧状态" * 2000 + "仍未恢复，等待确认"
    assert "working_memory_excerpt" not in build_observer_context(goal, legacy)


def test_observer_context_carries_no_ledger_facts(tmp_path):
    """The observer judges from raw receipts and its own notepad, not from the curated ledger."""
    goal = GoalAgent.for_task("种出一次花", run_dir=tmp_path, handoff=HandoffCoordinator())
    tree = goal.runtime.tree
    current = tree.add_goal("刷经验到五千后下种", parent_id=tree.root_id)
    goal.dispatch(current, "刷经验到五千后下种")
    facts = [{"id": "F1", "text": "help work：种花要求经验五千", "scope": "global", "status": "verified",
              "confirmed_step": 1, "evidence_refs": ["step:1"]}]
    (tmp_path / "ledger.json").write_text(json.dumps({"facts": facts}, ensure_ascii=False), encoding="utf-8")
    payload = build_observer_context(goal, mentioned="见 F1")
    assert "ledger_facts" not in payload and "ledger_note" not in payload
    assert "F1" not in json.dumps(payload, ensure_ascii=False)