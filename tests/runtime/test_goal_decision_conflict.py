"""Program/Goal disagreements require one scoped Goal decision before dispatch."""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from sn_agent.runtime.evidence_verifier import verify_step_references
from sn_agent.runtime.goal.action_handoff import ActionHandoffState
from sn_agent.runtime.goal.goal_agent import GoalDecision
from sn_agent.runtime.goal.handoff_coordinator import CONFLICT_ADJUDICATION_ATTEMPTS, GoalActionOrchestrator
from sn_agent.runtime.goal.model_goal_reviewer import review_goal_with_model
from sn_agent.runtime.trace import AgentStep, TraceRecorder


async def scenario(tmp_path, *, failed=True, resolution="uphold", mode="stage", error=False):
    calls = []
    actions = []
    packet = None

    class Provider:
        async def chat_stream_with_retry(self, messages, **kwargs):
            calls.append(messages)
            if packet is None:
                payload = dict(outcome="root_completed" if mode == "root" else "completed",
                               current_goal_status="satisfied", reflection="结果已满足",
                               completion_evidence_refs=["step:1"])
                if mode != "root":
                    payload.update(next_goal_id="g2", next_instruction="处理下一项结果")
            else:
                assert orchestrator.goal.runtime.tree.get("g1").status == "open"
                assert "程序与Goal的决定冲突复核" in str(messages)
                assert "你最后一次是被毒蛇杀死了" in str(messages)
                if error:
                    raise TimeoutError("review unavailable")
                payload = dict(conflict_id=packet["conflict_id"],
                               conflict_resolution="uphold" if resolution == "flaky" else resolution,
                               conflict_reason="历史状态与当前任务达成无关，当前经验已达 5020")
                if resolution in {"revise", "need_evidence"}:
                    payload.update(outcome="continue", current_goal_status="needs_more_evidence",
                                   reflection="应重新核实经验", next_instruction="确认经验",
                                   action_advisory="只核实当前经验")
                if resolution == "malformed" or (resolution == "flaky" and len(calls) == 2):
                    return SimpleNamespace(content="invalid", finish_reason="stop")
            return SimpleNamespace(content=json.dumps(payload, ensure_ascii=False), finish_reason="stop")

    session = SimpleNamespace(_provider=Provider(), config=SimpleNamespace(agents=SimpleNamespace(
        defaults=SimpleNamespace(model="test-model", provider_retry_mode="never"))))

    async def decide(goal, observation):
        nonlocal packet
        packet = observation.extras.get("decision_conflict")
        return await review_goal_with_model(session, goal, observation)

    def action(authorization):
        actions.append(authorization.goal_id)
        return "经验达到 5020", ("step:1",), {"trajectory_archive": {"last_step": 1}, "report_kind": "handoff"}

    orchestrator = GoalActionOrchestrator.for_task("完成验收", run_dir=tmp_path,
        action_executor=action, async_decide=decide)
    await orchestrator.start("开始", initial_subgoals=["经验至少 5000"] + ([] if mode == "root" else ["处理下一项结果"]))
    orchestrator.recorder.append_step(AgentStep(
        step=1, timestamp="now", task_epoch=1, action='[{"tool":"write_stdin"}]', reasoning="", working_memory="",
        environment_response=repr({"status": "running", "output": "经验：5020\n你最后一次是被毒蛇杀死了"}),
        action_status="failed" if failed else "success", failure_category="fatal" if failed else None,
        tool_events=[{"name": "write_stdin", "status": "error" if failed else "ok", "detail": "历史死亡记录" if failed else ""}],
    ))
    if mode == "root":
        orchestrator.goal.root_completion_guard = lambda: "外部长任务状态仍标为 running"
    await orchestrator.run_action_turn()
    return orchestrator, calls, actions, packet


@pytest.mark.parametrize("failed", [False, True])
async def test_model_upholds_completion_and_dispatches_only_after_review(tmp_path, failed):
    orchestrator, calls, actions, packet = await scenario(tmp_path, failed=failed)
    assert len(calls) == (2 if failed else 1)
    assert actions == ["g1"]
    assert orchestrator.latest_review.kind == "dispatch"
    assert orchestrator.handoff.active_task.goal_id == "g2"
    assert orchestrator.goal.runtime.tree.get("g1").status == "completed"
    assert orchestrator.goal.runtime.tree.get("g1").verification_status == "verified"
    # An adjudication never rewrites the shared raw observation or verifier.
    assert verify_step_references(orchestrator.recorder, [1]).verified is (not failed)
    if failed:
        saved = json.loads((tmp_path / "goal_decision_conflict.json").read_text())
        assert saved["status"] == "applied"
        assert saved["resolution"] == "uphold"
        assert saved["conflicts"][0]["code"] == "evidence_status"
        assert saved["evidence"][0]["program_reasons"] == ["历史死亡记录"]
        assert len((tmp_path / "goal_decision_conflicts.jsonl").read_text().splitlines()) == 2
    else:
        assert packet is None
        assert not (tmp_path / "goal_decision_conflict.json").exists()


@pytest.mark.parametrize("resolution", ["revise", "need_evidence"])
async def test_goal_can_reject_original_completion_and_send_consistent_advice(tmp_path, resolution):
    orchestrator, calls, _, _ = await scenario(tmp_path, resolution=resolution)
    assert len(calls) == 2
    assert orchestrator.handoff.active_task.goal_id == "g1"
    assert orchestrator.goal.runtime.tree.get("g1").status == "open"
    assert orchestrator.latest_review.action_advisory == "只核实当前经验"


async def test_non_text_completion_guard_is_also_adjudicated(tmp_path):
    orchestrator, calls, _, packet = await scenario(tmp_path, failed=False, mode="root")
    assert len(calls) == 2
    assert [item["code"] for item in packet["conflicts"]] == ["root_completion_guard"]
    assert orchestrator.latest_review.kind == "completed_root"
    assert orchestrator.goal.runtime.tree.get("g0").status == "completed"
    assert orchestrator.handoff.active_task is None


@pytest.mark.parametrize("error", [False, True])
async def test_failed_review_waits_and_reload_retries_same_conflict_without_action(tmp_path, error):
    orchestrator, calls, actions, packet = await scenario(tmp_path, resolution="malformed", error=error)
    # The adjudication is asked again a bounded number of times; it never falls back to Action.
    assert len(calls) == 1 + CONFLICT_ADJUDICATION_ATTEMPTS
    assert orchestrator.latest_review.kind == "reflection_retryable"
    assert orchestrator.handoff.state is ActionHandoffState.WAITING_FOR_GOAL
    assert orchestrator.goal.runtime.tree.get("g1").status == "open"
    saved = json.loads((tmp_path / "goal_decision_conflict.json").read_text())
    assert saved["status"] == "failed"

    async def decide(goal, observation):
        pending = observation.extras["decision_conflict"]
        assert pending["conflict_id"] == packet["conflict_id"]
        return replace(GoalDecision.completed("已复核"), conflict_id=pending["conflict_id"],
                       conflict_resolution="uphold", conflict_reason="已核对历史记录和当前经验")

    restored = GoalActionOrchestrator.load(tmp_path,
        action_executor=lambda _: pytest.fail("must not replay Action"), async_decide=decide)
    review = await restored.retry_review()
    assert review.kind == "dispatch"
    assert restored.handoff.active_task.goal_id == "g2"
    assert actions == ["g1"]


@pytest.mark.parametrize("change", ["tree", "receipt", "guard", "wrong_id", "need_evidence_completed", "invalid_expansion"])
async def test_stale_or_invalid_adjudication_does_not_commit_a_transition(tmp_path, monkeypatch, change):
    orchestrator, _, _, packet = await scenario(tmp_path, resolution="malformed")
    before = orchestrator.goal.runtime.tree.to_dict()

    async def decide(goal, observation):
        if change == "tree":
            goal.runtime.tree.get("g2").description = "用户已更改的下一目标"
        if change == "receipt":
            read_step = TraceRecorder.read_step
            monkeypatch.setattr(TraceRecorder, "read_step", lambda recorder, step:
                replace(read_step(recorder, step), environment_response="经验：1") if step == 1 else read_step(recorder, step))
        result = replace(GoalDecision.completed("复核完成"), conflict_id=packet["conflict_id"],
                         conflict_resolution="uphold", conflict_reason="复核理由")
        if change == "wrong_id":
            result = replace(result, conflict_id="another-report")
        if change == "need_evidence_completed":
            result = replace(result, kind="continue", conflict_resolution="need_evidence", current_goal_satisfied=True)
        if change == "guard":
            # A new program objection is not covered by the old approval.
            original = goal.decision_conflicts
            goal.decision_conflicts = lambda *args, **kw: original(*args, **kw) + [
                {"code": "new_guard", "reason": "new reason", "overridable": True}]
        if change == "invalid_expansion":
            from sn_agent.runtime.goal.goal_agent import GoalExpansion
            result = replace(result, kind="continue", current_goal_satisfied=False, conflict_resolution="revise",
                             expansions=(GoalExpansion("valid", "g0"), GoalExpansion("invalid", "unknown")))
        return result

    orchestrator.async_decide = decide
    review = await orchestrator.retry_review()
    assert review.kind == "reflection_retryable"
    assert orchestrator.handoff.active_task.goal_id == "g1"
    assert orchestrator.goal.runtime.tree.get("g1").status == "open"
    if change != "tree":
        assert orchestrator.goal.runtime.tree.to_dict() == before


@pytest.mark.parametrize("bad_ref", ["step:999", "step:2", "step:3", "step:4", "step:5"])
async def test_cannot_override_missing_future_old_epoch_control_or_rejected_sources(tmp_path, bad_ref):
    orchestrator, _, _, _ = await scenario(tmp_path, resolution="malformed")
    for step, epoch, tool, status in [(2, 1, "exec", "success"), (3, 0, "exec", "success"),
                                      (4, 1, "handoff_to_goal", "failed"), (5, 1, "exec", "rejected")]:
        orchestrator.recorder.append_step(AgentStep(step=step, timestamp="now", task_epoch=epoch,
            action=tool, reasoning="", working_memory="", environment_response="claim", action_status=status))
    observation = orchestrator.observation_store.get(orchestrator.handoff.latest_report.report_id)
    observation = replace(observation, extras={"trajectory_archive": {"last_step": 5 if bad_ref != "step:2" else 1}})
    result = GoalDecision.completed("claim", completion_evidence_refs=(bad_ref,), next_goal_id="g2")
    conflicts = orchestrator.goal.decision_conflicts(result, observation)
    assert any(item["code"] == "missing_completion_evidence" and not item["overridable"] for item in conflicts)


async def test_ordinary_continue_does_not_adjudicate_a_failed_receipt(tmp_path):
    orchestrator, _, _, _ = await scenario(tmp_path, resolution="malformed")
    observation = orchestrator.observation_store.get(orchestrator.handoff.latest_report.report_id)
    result = replace(GoalDecision.continue_goal("继续当前目标", next_instruction="核实"), completion_evidence_refs=("step:1",))
    assert orchestrator.goal.decision_conflicts(result, observation) == []


async def test_expired_conflict_gets_fresh_goal_decision_on_explicit_retry(tmp_path):
    orchestrator, _, _, _ = await scenario(tmp_path, resolution="malformed")
    orchestrator.goal.runtime.tree.get("g2").description = "更新后的下一目标"
    calls = []

    async def decide(goal, observation):
        assert "decision_conflict" not in observation.extras
        calls.append(observation.report_id)
        return GoalDecision.continue_goal("重新检查当前目标", next_instruction="核实当前状态")

    orchestrator.async_decide = decide
    review = await orchestrator.retry_review()
    assert len(calls) == 1
    assert review.kind == "dispatch" and review.authorization.goal_id == "g1"
    assert json.loads((tmp_path / "goal_decision_conflict.json").read_text())["status"] == "expired"


async def test_one_bad_adjudication_reply_is_asked_again_instead_of_ending_the_run(tmp_path):
    """Runs ae8a0a and 09273a ended when one adjudication reply was cut off or mistyped."""
    orchestrator, calls, actions, _ = await scenario(tmp_path, resolution="flaky")
    assert len(calls) == 3  # original decision, one bad adjudication, one good one
    assert orchestrator.latest_review.kind == "dispatch"
    assert orchestrator.handoff.active_task.goal_id == "g2"
    assert actions == ["g1"]


async def test_retry_review_retries_flaky_conflict_adjudication_with_clean_packet(tmp_path):
    orchestrator, _, _, packet = await scenario(tmp_path, resolution="malformed")
    seen_packets = []

    async def flaky_decide(goal, observation):
        pending = observation.extras["decision_conflict"]
        seen_packets.append(dict(pending))
        if len(seen_packets) == 1:
            raise TimeoutError("transient model timeout")
        return replace(
            GoalDecision.completed("复核通过"),
            conflict_id=pending["conflict_id"],
            conflict_resolution="uphold",
            conflict_reason="已核对回执",
        )

    orchestrator.async_decide = flaky_decide
    review = await orchestrator.retry_review()
    assert review.kind == "dispatch"
    assert len(seen_packets) == 2
    assert all(item["status"] == "pending" and "error" not in item for item in seen_packets)
    assert seen_packets[0]["conflict_id"] == packet["conflict_id"]
