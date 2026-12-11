import json

import pytest

from sn_agent.runtime.goal.action_handoff import AskUserContext, HandoffCoordinator
from sn_agent.runtime.goal.evidence_lookup import search_run_evidence
from sn_agent.runtime.goal.goal_agent import GoalAgent
from sn_agent.runtime.goal.model_context import build_goal_context
from sn_agent.runtime.goal.observation_store import StoredEvidence, StoredObservation


def _observation(**changes):
    return StoredObservation(**{
        "report_id": "obs-1", "authorization_id": "task-1", "summary": "阶段完成，仍需实际成长",
        "extras": {}, "evidence": (StoredEvidence("step:1", True),), **changes,
    })


@pytest.mark.parametrize("compact", [True])
def test_historical_growth_does_not_replay_evidence_or_hide_live_goals(tmp_path, compact):
    goal = GoalAgent.for_task("成为高手", run_dir=tmp_path, handoff=HandoffCoordinator())
    tree = goal.runtime.tree
    # More pending goals than the old recovery path's 12-node limit.
    live = [tree.add_goal(f"必要阶段{i}", parent_id="g0") for i in range(20)]
    blocked = tree.add_auxiliary_goal("调查恢复条件", live[-1])
    goal.dispatch(live[0], "当前阶段")
    for index in range(200):
        node_id = tree.add_goal(f"已结束阶段{index}", parent_id="g0")
        tree.complete(node_id, ["重复的长篇反思" * 1000] * 4)
    before = json.dumps(goal.runtime.to_dict(), ensure_ascii=False)
    payload = json.loads(build_goal_context(goal, _observation(), compact=compact))
    visible = payload.get("goal_tree") or (
        payload["active_goal_branch"] + payload["other_open_goals"] + payload["recent_terminal_goals"]
    )
    assert set(live + [blocked, "g0"]) <= {node["goal_id"] for node in visible}
    assert next(node for node in visible if node["goal_id"] == live[-1])["status"] == "blocked"
    assert payload["goal_tree_summary"]["omitted_terminal_goals"] == 200 - (2 if compact else 6)
    assert len(json.dumps(payload, ensure_ascii=False)) < 20000
    assert all("evidence" not in node for node in visible)
    assert json.dumps(goal.runtime.to_dict(), ensure_ascii=False) == before


@pytest.mark.parametrize("compact", [True])
def test_goal_instructions_and_user_reply_survive_without_truncation(tmp_path, compact):
    root = "根目标内容" * 1000 + "禁止消耗稀有物品"
    current = "当前目标内容" * 1000 + "保留最后十两备用钱"
    reply = "用户补充说明" * 1000 + "最终要求必须实际达成"
    goal = GoalAgent.for_task(root, run_dir=tmp_path, handoff=HandoffCoordinator())
    child = goal.runtime.tree.add_goal(current, parent_id="g0")
    goal.dispatch(child, current, user_guidance="不改变账号")
    ask = AskUserContext("ask-1", child, "obs-1", "需要选择", "请选择后续方向")
    payload = json.loads(build_goal_context(
        goal, _observation(), compact=compact, ask_context=ask, user_reply=reply,
    ))
    assert payload["root_goal"] == root
    assert payload["current_instruction"] == current
    assert payload["user_reply"] == reply
    assert payload["user_guidance"] == "不改变账号"
    assert payload["ask_user_context"]["question"] == ask.question


def test_large_observation_has_typed_bounded_excerpts_and_explicit_omissions(tmp_path):
    goal = GoalAgent.for_task("成长", run_dir=tmp_path, handoff=HandoffCoordinator())
    resources = [{"process_id": "proc-live", "status": "running", "next_cursor": 90}]
    observation = _observation(
        summary="开始状态" + "长回显" * 5000 + "仍未达到最终目标",
        extras={
            "working_memory": "当前位置" + "详细状态" * 2000 + "任务仍未完成",
            "active_environment_resources": resources,
            "debug_dump": "不应进入输入" * 10000,
            "recent_evidence": [
                {"step": index, "action": "look", "observation": "环境回显" * 1000, "status": "success"}
                for index in range(30)
            ],
        },
        evidence=tuple(StoredEvidence(f"step:{index}", True) for index in range(1000)),
    )
    original = observation.to_dict()
    payload = json.loads(build_goal_context(goal, observation, compact=True))["observation"]
    assert payload["summary_truncated"] is True
    assert len(payload["summary"]) <= 8000
    assert payload["summary"].endswith("仍未达到最终目标")
    assert payload["verified_evidence_total"] == 1000
    assert len(payload["verified_evidence"]) == 40
    assert payload["extras"]["active_environment_resources"] == resources
    assert "working_memory" not in payload["extras"]  # v3: the ledger replaces it
    assert "recent_evidence" not in payload["extras"]
    assert payload["extras"]["trajectory_archive"]["omitted_steps"] == 30
    assert payload["omitted_extra_keys"] == ["debug_dump"]
    assert observation.to_dict() == original


def test_omitted_goal_can_be_retrieved_from_original_state(tmp_path):
    goal = GoalAgent.for_task("成长", run_dir=tmp_path, handoff=HandoffCoordinator())
    tree = goal.runtime.tree
    node = tree.add_goal("旧路线唯一线索 unicorn-route", parent_id="g0")
    tree.complete(node, "原始证据：此路线不再可用")
    for index in range(8):
        newer = tree.add_goal(f"新阶段{index}", parent_id="g0")
        tree.complete(newer, "已完成")
    goal.runtime.save(goal.state_path)
    before = goal.state_path.read_bytes()
    payload = json.loads(build_goal_context(goal, _observation(), compact=True))
    assert node not in {row["goal_id"] for row in payload["active_goal_branch"] + payload["other_open_goals"] + payload["recent_terminal_goals"]}
    result = search_run_evidence(tmp_path, ["unicorn-route"])
    assert any(row["source"] == "goal_state.json" and "unicorn-route" in row["excerpt"] for row in result["matches"])
    assert goal.state_path.read_bytes() == before


def test_normal_goal_context_preserves_v2_full_tree_and_observation(tmp_path):
    goal = GoalAgent.for_task("完整目标", run_dir=tmp_path, handoff=HandoffCoordinator())
    for index in range(20):
        gid = goal.runtime.tree.add_goal(f"historical {index}", "g0")
        goal.runtime.tree.complete(gid, ["原始证据" * 1000])
    observation = StoredObservation(
        "r", "a", "完整报告" * 4000,
        {"custom": "保留" * 5000, "report_kind": "handoff"}, (),
    )
    payload = json.loads(build_goal_context(goal, observation))
    assert payload["goal_tree"] == goal.runtime.tree.to_dict()
    assert "默认采信" in payload["observation"]["extras"].pop("summary_origin")
    assert "累计 N 次/件" in payload.pop("completion_review_policy")
    assert payload["observation"] == observation.to_dict()
    assert "goal_tree_summary" not in payload


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("report_kind", ["consultation", "handoff"])
def test_reports_omit_trajectory_but_keep_memory_evidence_and_archive(tmp_path, compact, report_kind):
    goal = GoalAgent.for_task("核实完整结果", run_dir=tmp_path, handoff=HandoffCoordinator())
    goal.prepare_initial_goal(["核实当前阶段"])
    memory = "最新状态：仍在等待最终回执"
    observation = _observation(extras={
        "report_kind": report_kind,
        "working_memory": memory,
        "working_memory_as_of_step": 19,
        "working_memory_source_run": "test-run",
        "recent_evidence": [{
            "step": step, "action": "probe", "environment_response": "unique-archived-result",
            "working_memory": "不应自动重放的历史记忆" * 100,
        } for step in range(1, 21)],
        "active_environment_resources": [{"process_id": "proc-live", "status": "running"}],
    })
    original = json.dumps(observation.to_dict(), ensure_ascii=False)
    archive = tmp_path / "observations.jsonl"
    archive.write_text(original + "\n", encoding="utf-8")

    context = build_goal_context(goal, observation, compact=compact)
    payload = json.loads(context)
    extras = payload["observation"]["extras"]
    assert "recent_evidence" not in extras
    assert "不应自动重放的历史记忆" not in context
    assert len(extras["latest_observations"]) == 10
    assert [row["step"] for row in extras["latest_observations"]] == [1, 2, *range(13, 21)]
    assert all(row["observation_excerpt"] == "unique-archived-result" for row in extras["latest_observations"])
    assert "working_memory" not in extras and "working_memory_provenance" not in extras  # v3
    assert payload["observation"]["summary"] == observation.summary
    assert extras["trajectory_archive"]["omitted_steps"] == 20
    assert extras["active_environment_resources"][0]["process_id"] == "proc-live"
    assert "默认采信 Action" in payload["completion_review_policy"]
    assert "step:1" in (payload["observation"]["verified_evidence"] if compact else payload["verified_evidence"])
    assert json.dumps(observation.to_dict(), ensure_ascii=False) == original
    assert archive.read_text() == original + "\n"
    results = search_run_evidence(tmp_path, ["unique-archived-result"])
    assert any("unique-archived-result" in row["excerpt"] for row in results["matches"])
