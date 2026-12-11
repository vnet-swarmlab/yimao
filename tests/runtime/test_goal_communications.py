from sn_agent.runtime.goal.action_handoff import HandoffCoordinator
from sn_agent.runtime.goal.dashboard import PAGE, build_dashboard_data


def test_dashboard_exposes_waiting_action_agent_and_latest_observation(tmp_path):
    """Without this projection, a frozen executor is invisible to the operator."""
    (tmp_path / "goal_state.json").write_text(
        '{"tree":{"root_id":"g0","focused_goal_id":"g0","nodes":[{"goal_id":"g0","description":"任务","status":"open"}]}}',
        encoding="utf-8",
    )
    handoff = HandoffCoordinator()
    authorization = handoff.authorize("g0", "Ask the smith", allowed_tools={"exec"})
    handoff.submit_report(authorization.authorization_id, "Asked the smith", ("step:4",))
    (tmp_path / "action_handoff.json").write_text(
        __import__("json").dumps(handoff.to_dict()), encoding="utf-8"
    )
    (tmp_path / "observations.jsonl").write_text(
        '{"report_id":"' + handoff.latest_report.report_id + '","authorization_id":"' + authorization.authorization_id + '","summary":"Asked the smith","extras":{},"evidence":[{"reference":"step:4","verified":true}]}\n',
        encoding="utf-8",
    )

    payload = build_dashboard_data(tmp_path)

    assert payload["action_agent"]["state"] == "waiting_for_goal"
    assert payload["action_agent"]["current_goal"]["instruction"] == "Ask the smith"
    assert payload["latest_observation"]["summary"] == "Asked the smith"
    assert 'id="action-agent"' in PAGE
    assert 'id="latest-observation"' in PAGE


def test_goal_tree_is_collapsible_and_preserves_open_details_across_refreshes():
    """Goal hierarchy and inspector state survive live data refreshes."""
    assert 'class="goal-tree"' in PAGE
    assert 'class="branch-toggle"' in PAGE
    assert "collapsedGoalBranches" in PAGE
    assert "expandedGoalDetails" in PAGE
    assert "renderGoalTree" in PAGE
    assert 'class="goal-reflections"' in PAGE
    assert "目标反思" in PAGE
    assert "addEventListener('toggle'" in PAGE


def test_dashboard_refreshes_panels_without_flash_or_overlapping_requests():
    assert "panelHTML" in PAGE
    assert "goalSignature" in PAGE
    assert "requestInFlight" in PAGE
    assert "setInterval(tick" not in PAGE
    assert "classList.add('flash')" not in PAGE


def test_communications_pair_action_reports_with_goal_replies_and_pending_report(tmp_path):
    import json

    reports = [
        {"report_id": "r1", "authorization_id": "a1", "summary": "需要先攒经验，我打算打铁。",
         "extras": {"report_kind": "consultation"}, "evidence": [{"reference": "step:12"}]},
        {"report_id": "r2", "authorization_id": "a2", "summary": "已完成二十件。",
         "extras": {"report_kind": "handoff"}, "evidence": [{"reference": "step:30"}]},
    ]
    replies = [
        {"report_id": "r1", "goal_id": "g1", "report_kind": "consultation",
         "outcome": "reflection_retryable", "reflection": "第一次返回失败"},
        {"report_id": "r1", "goal_id": "g1", "report_kind": "consultation", "outcome": "continue",
         "action_advisory": "可以，补齐经验后验证。", "reflection": "前置条件合理",
         "timestamp": "2026-09-08T06:02:00Z"},
    ]
    (tmp_path / "observations.jsonl").write_text("\n".join(map(json.dumps, reports)))
    (tmp_path / "goal_reflections.jsonl").write_text("\n".join(map(json.dumps, replies)))
    (tmp_path / "history.jsonl").write_text('\n'.join(json.dumps(row) for row in [
        {"step": 12, "timestamp": "2026-09-08T06:01:00Z"},
        {"step": 30, "timestamp": "2026-09-08T06:03:00Z"},
    ]))
    (tmp_path / "action_handoff.json").write_text(json.dumps({
        "current_goal_task": {"task_id": "a2", "goal_id": "g2"}, "state": "waiting_for_goal",
    }))
    data = build_dashboard_data(tmp_path)["communications"]
    first, pending = data["exchanges"]
    assert first["kind"] == "consultation"
    assert first["action_message"] == reports[0]["summary"]
    assert first["goal_message"] == "可以，补齐经验后验证。"
    assert first["timestamp"] == "2026-09-08T06:01:00Z"
    assert first["reply_timestamp"] == "2026-09-08T06:02:00Z"
    assert pending["kind"] == "handoff" and pending["goal_id"] == "g2"
    assert pending["status"] == "waiting_for_goal" and pending["goal_message"] == ""


def test_background_checks_are_not_fake_action_messages_and_undelivered_checks_are_not_dialogue(tmp_path):
    import json

    rows = [{"report_kind": "proactive", "report_id": f"p{i}", "goal_id": "g1",
             "step": i + 20, "window_start": i + 1, "window_end": i + 20,
             "outcome": outcome, "action_message": "观察器轨迹摘要，不是 Action 发言",
             "action_advisory": "请讨论新的前置条件" if outcome == "message" else "",
             "consultation_requested": outcome == "message", "delivered_step": 31,
             "timestamp": "2026-09-08T06:00:00Z", "delivered_at": "2026-09-08T06:01:00Z"}
            for i, outcome in enumerate(["silent", "progress_error", "stale", "cancelled", "message"])]
    (tmp_path / "goal_reflections.jsonl").write_text("\n".join(map(json.dumps, rows)))
    data = build_dashboard_data(tmp_path)["communications"]
    assert len(data["exchanges"]) == 1
    entry = data["exchanges"][0]
    assert entry["kind"] == "discussion_request"
    assert entry["action_message"] == ""
    assert entry["step"] == 31 and entry["window_start"] == 5 and entry["window_end"] == 24
    assert entry["timestamp"] == "2026-09-08T06:01:00Z"
    assert data["checks"]["progress_error"] == 1


def test_structured_review_is_displayed_as_control_request_not_advisory(tmp_path):
    import json

    signal = {"reason": "completion", "evidence_refs": ["step:485"]}
    (tmp_path / "goal_reflections.jsonl").write_text(json.dumps({
        "report_kind": "proactive", "report_id": "review-1", "goal_id": "g7",
        "outcome": "message", "action_advisory": "step:485 已有达标证据，请正式验收。",
        "consultation_requested": True, "review_request": signal,
    }))
    communications = build_dashboard_data(tmp_path)["communications"]
    entry, = communications["exchanges"]
    assert entry["kind"] == "review_request"
    assert entry["review_request"] == signal
    assert entry["action_message"] == ""
    assert communications["latest_check"]["review_request"] == signal


def test_communication_tail_handles_partial_json_and_redacts_credentials(tmp_path):
    import json

    rows = [{"report_id": f"p{i}", "report_kind": "proactive", "goal_id": "g1",
             "outcome": "message", "timestamp": f"2026-09-08T06:{i // 60:02}:{i % 60:02}Z",
             "action_advisory": "password=SuperSecret123"} for i in range(90)]
    (tmp_path / "goal_reflections.jsonl").write_text(
        '\n'.join(map(json.dumps, rows)) + '\nnull\n[]\n{"partial":',
    )
    data = build_dashboard_data(tmp_path)["communications"]
    assert len(data["exchanges"]) == 80
    assert data["exchanges"][0]["id"] == "p10"
    assert data["exchanges"][-1]["id"] == "p89"
    assert "SuperSecret123" not in json.dumps(data)


def test_legacy_consultation_without_observation_remains_visible(tmp_path):
    import json

    (tmp_path / "goal_reflections.jsonl").write_text(json.dumps({
        "report_id": "old", "goal_id": "g1", "report_kind": "consultation", "outcome": "continue",
        "action_message": "换路线？", "action_advisory": "先核对入口", "consultation_escalated": True,
    }))
    entries = build_dashboard_data(tmp_path)["communications"]["exchanges"]
    assert len(entries) == 1 and entries[0]["action_message"] == "换路线？"
    assert entries[0]["escalated"]
