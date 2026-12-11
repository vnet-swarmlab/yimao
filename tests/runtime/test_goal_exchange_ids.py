"""Exchange identity follows real control boundaries, independently of wording."""

import json

import pytest

from sn_agent.runtime.goal.action_handoff import ActionAuthorityError, HandoffCoordinator


@pytest.mark.parametrize("kind", ["consultation", "handoff"])
def test_exchange_survives_report_retry_reply_and_next_dispatch(kind):
    c = HandoffCoordinator()
    task = c.authorize("g1", "核实结果")
    exchange = c.begin_action_exchange(kind)
    assert exchange["exchange_id"] == c.begin_action_exchange(kind)["exchange_id"] == 1
    report = c.submit_report(task.task_id, "报告", ("step:1",), extras={"report_kind": kind, "exchange_id": 999})
    assert report.extras["exchange_id"] == 1  # A supplied ID never overrides the framework.
    c.communications.reviewed(report.report_id, "reflection_retryable")
    restored = HandoffCoordinator.from_dict(json.loads(json.dumps(c.to_dict())))
    assert restored.communications.get(1)["status"] == "review_failed"
    restored.communications.reviewed(
        report.report_id, "continue", reply="继续核实", reply_kind="suggestion",
    )
    assert restored.communications.get(1)["status"] == "decision_ready"
    next_task = restored.authorize("g1", "继续核实", goal_advisory="继续核实")
    assert restored.latest_report is None
    assert restored.communications.reply_for_task(next_task.task_id)["exchange_id"] == 1
    assert restored.communications.get(1)["status"] == "redispatched"
    assert restored.communications.get(1)["reply_required"] is False
    assert restored.begin_action_exchange(kind)["exchange_id"] == 2
    with pytest.raises(ActionAuthorityError):
        restored.submit_report(task.task_id, "晚到的旧报告", ())
    assert restored.communications.sequence == 2


def test_proactive_request_report_and_formal_goal_switch_share_identity():
    c = HandoffCoordinator()
    task = c.authorize("g1", "核实当前阶段")
    payload = {"reply": {"mode": "consult", "message": "需要正式复盘"}, "record": {"report_id": "notice-a"}}
    row = c.communications.notice(task, notice_id="notice-a", requires_reply=True, payload=payload)
    assert c.communications.notice(task, notice_id="notice-a", requires_reply=True, payload=payload) is row
    c = HandoffCoordinator.from_dict(c.to_dict())
    assert c.communications.pending_notice(task.task_id)["exchange_id"] == 1
    assert c.begin_action_exchange("handoff")["exchange_id"] == 1
    report = c.submit_report(task.task_id, "交接验收", ("step:1",), extras={"report_kind": "handoff"})
    c.communications.reviewed(report.report_id, "completed", next_goal_id="g2")
    next_task = c.authorize("g2", "下一阶段")
    row = c.communications.reply_for_task(next_task.task_id)
    assert row["exchange_id"] == 1 and row["review_kind"] == "completed"
    assert row["goal_changed"] is True
    assert c.communications.pending_notice(task.task_id) is None


def test_waiting_for_user_is_not_a_completed_exchange_and_preserves_id():
    c = HandoffCoordinator()
    task = c.authorize("g1", "核实")
    report = c.submit_report(task.task_id, "需要选择", (), extras={"report_kind": "handoff"})
    c.wait_for_user(goal_id="g1", report_id=report.report_id, explanation="需要用户选择", question="选择什么？")
    c = HandoffCoordinator.from_dict(c.to_dict())
    assert c.communications.get(1)["status"] == "awaiting_user"
    with pytest.raises(ActionAuthorityError):
        c.authorize("g1", "不能绕过用户")
    c.record_user_reply("继续")
    c.resume_goal_review()
    assert c.communications.get(1)["status"] == "awaiting_goal"
    c.communications.reviewed(report.report_id, "continue", reply="继续核实")
    c.authorize("g1", "继续核实")
    assert c.communications.sequence == 1
    assert c.communications.get(1)["status"] == "redispatched"


def test_recovery_and_terminal_outcomes_do_not_pretend_to_be_goal_approval():
    c = HandoffCoordinator()
    task = c.authorize("g1", "核实")
    report = c.submit_report(task.task_id, "汇报", ())
    next_task = c.authorize("g1", "故障恢复")
    c.communications.dispatched(report.report_id, next_task, recovery=True)
    c.communications.reviewed(report.report_id, "handoff_recovery", reply="故障恢复说明")
    assert c.communications.get(1)["status"] == "framework_resumed"
    assert "不是 Goal" in c.communications.describe(c.communications.get(1))
    report2 = c.submit_report(next_task.task_id, "已完成", ("step:2",))
    c.communications.reviewed(report2.report_id, "completed_root", reply="验收通过")
    c.complete()
    assert c.communications.get(2)["status"] == "goal_completed"
    assert c.active_task is None
    new_root = c.authorize("new-root", "新的根目标")
    assert c.communications.get(2)["status"] == "goal_completed"
    assert c.communications.reply_for_task(new_root.task_id) is None


def test_new_lease_supersedes_old_pending_notice_without_inventing_goal_reply():
    c = HandoffCoordinator()
    task = c.authorize("g1", "核实")
    c.communications.notice(task, notice_id="pending", requires_reply=True, payload={"message": "待讨论"})
    next_task = c.authorize("g2", "用户调整后的目标")
    assert c.communications.get(1)["status"] == "superseded"
    assert c.communications.reply_for_task(next_task.task_id) is None
    assert c.communications.for_report(None) is None


def test_advisory_does_not_bind_unrelated_action_report_or_replay_reply_instructions():
    c = HandoffCoordinator()
    task = c.authorize("g1", "核实")
    c.communications.notice(task, notice_id="advice", requires_reply=False, payload={"message": "一个建议"})
    report = c.submit_report(task.task_id, "主动咨询另一个问题", (), extras={"report_kind": "consultation"})
    assert report.extras["exchange_id"] == 2
    c.communications.reviewed(report.report_id, "continue", reply="历史一次性回复正文")
    c.authorize("g1", "继续核实")
    view = c.communications.snapshot()
    assert view["status_ranges"][0]["status"] == "notified"
    assert "历史一次性回复正文" not in json.dumps(view, ensure_ascii=False)
    assert c.communications.get(2)["reply_excerpt"] == "历史一次性回复正文"


def test_legacy_pending_report_gets_one_stable_id_without_rewriting_history():
    c = HandoffCoordinator()
    task = c.authorize("g1", "核实")
    c.submit_report(task.task_id, "旧报告", (), extras={"report_kind": "handoff"})
    raw = c.to_dict()
    raw.pop("communications")
    raw["latest_report"]["extras"].pop("exchange_id")
    restored = HandoffCoordinator.from_dict(raw)
    assert restored.latest_report.summary == "旧报告"
    assert restored.latest_report.extras["exchange_id"] == 1
    again = HandoffCoordinator.from_dict(restored.to_dict())
    assert again.communications.sequence == 1
    assert again.latest_report.extras["exchange_id"] == 1
