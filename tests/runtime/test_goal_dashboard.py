from __future__ import annotations

import json

from sn_agent.runtime.goal_dashboard import build_dashboard_data


def test_dashboard_reads_legacy_goal_tree(tmp_path):
    (tmp_path / "session.json").write_text(json.dumps({
        "status": "completed", "run_status": "finished",
        "task_outcome": "unverified", "steps": 8,
    }))
    (tmp_path / "goal_state.json").write_text(json.dumps({
        "tree": {"root_id": "g0", "focused_goal_id": "g1", "nodes": [
            {"goal_id": "g0", "description": "成为高手", "status": "blocked", "evidence": []},
            {"goal_id": "g1", "description": "打铁赚钱", "parent_id": "g0",
             "relation": "requires", "status": "open", "evidence": []},
        ]},
        "conditions": {"g1": {"all_keywords": ["金钱增加"]}},
    }))
    data = build_dashboard_data(tmp_path)
    assert data["schema"] == "tree"
    assert data["ultimate_goal"] == "成为高手"
    assert data["session"]["run_status"] == "finished"
    assert data["session"]["task_outcome"] == "unverified"
    assert next(goal for goal in data["goals"] if goal["id"] == "g1")["focused"] is True


def test_dashboard_reads_new_goal_stack(tmp_path):
    (tmp_path / "session.json").write_text(json.dumps({"status": "running"}))
    (tmp_path / "goal_state.json").write_text(json.dumps({
        "ultimate_goal": "成为高手",
        "stack": [{"id": "g_1", "label": "成为高手", "status": "active"},
                  {"id": "g_2", "label": "升级轻功", "status": "active", "strategy": "旧节点策略"}],
        "finished": [{"id": "g_x", "label": "完成登录", "status": "completed"}],
        "decisions": [{"applied": "push", "reason": "需要轻功", "focus_after": "升级轻功"}],
        "active_strategy": {
            "id": "s_1", "goal_id": "g_2", "description": "去训练轻功",
            "status": "active",
        },
    }))
    data = build_dashboard_data(tmp_path)
    assert data["schema"] == "stack"
    assert data["focus_id"] == "g_2"
    assert any(goal["status"] == "completed" for goal in data["goals"])
    assert data["events"][0]["operation"] == "push"
    assert "strategy" not in next(goal for goal in data["goals"] if goal["id"] == "g_2")
    assert data["current_strategy"]["description"] == "去训练轻功"


def test_dashboard_reads_goal_bound_task_plan(tmp_path):
    (tmp_path / "goal_state.json").write_text(json.dumps({
        "ultimate_goal": "成为高手",
        "stack": [{"id": "g_2", "label": "打铁赚钱", "status": "active"}],
    }))
    (tmp_path / "task_plan.json").write_text(json.dumps({
        "focus_id": "g_2", "focus_label": "打铁赚钱",
        "strategy_id": "s_1", "strategy_label": "先验证一次收益",
        "steps": [{"step": "前往铁匠铺", "status": "in_progress"}],
    }))
    data = build_dashboard_data(tmp_path)
    assert data["plan"]["focus_id"] == data["focus_id"]
    assert data["plan"]["strategy_id"] == "s_1"
    assert data["plan"]["steps"][0]["step"] == "前往铁匠铺"


def test_dashboard_reads_external_long_running_progress(tmp_path):
    (tmp_path / "external_tasks.json").write_text(json.dumps({"tasks": [{
        "id": "campaign-1", "status": "running", "summary": "episode 5/50",
        "resume_hint": "resume it",
    }]}))

    data = build_dashboard_data(tmp_path)

    assert data["external_tasks"][0]["summary"] == "episode 5/50"


def test_dashboard_reads_runtime_facts(tmp_path):
    (tmp_path / "runtime_facts.json").write_text(json.dumps({"facts": {
        "evaluation.episodes_completed": {"value": 2, "updated_at": 1},
        "completed_episode.score": {"value": 0, "updated_at": 1},
    }}))

    data = build_dashboard_data(tmp_path)

    assert data["runtime_facts"]["evaluation.episodes_completed"]["value"] == 2
