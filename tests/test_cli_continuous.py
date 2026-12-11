"""CLI 连续续跑：resume 校验 / task 可选 / 续跑任务模板（纯函数单测）。"""

import json

import pytest

from sn_agent.cli import (
    _build_continuation_task,
    _build_parser,
    _external_task_lifecycle,
    _load_session_meta,
    _run,
    _validate_resume_session,
)


def test_action_only_flag_is_available_before_and_after_run():
    parser = _build_parser()
    before = parser.parse_args(["--execution-mode", "action_only", "run", "检查输出"])
    after = parser.parse_args(["run", "检查输出", "--execution-mode", "action_only"])
    assert before.execution_mode == after.execution_mode == "action_only"
    assert parser.parse_args(["run", "检查输出"]).execution_mode is None


def test_action_only_resume_runs_one_turn_with_saved_mode(tmp_path, monkeypatch):
    from sn_agent.config.schema import Config
    from sn_agent.runtime.agent import TaskResult

    config = Config()
    config.agents.defaults.data_dir = str(tmp_path)
    run_dir = tmp_path / "runs" / "direct-cli"
    run_dir.mkdir(parents=True)
    (run_dir / "session.json").write_text(json.dumps({
        "execution_mode": "action_only", "task": "检查输出",
        "status": "max_iterations", "steps": 2,
    }))
    calls = []

    async def fake_run_task(task, **kwargs):
        calls.append((task, kwargs))
        return TaskResult("已检查", "direct-cli", run_dir, 3)

    import sn_agent.runtime.agent as agent_module
    import sn_agent.terminal_ui as terminal_ui

    monkeypatch.setattr(agent_module, "run_task", fake_run_task)
    monkeypatch.setattr(terminal_ui, "interactive_terminal_available", lambda: False)
    monkeypatch.setattr("sn_agent.cli._sediment_run_memory", lambda *args: None)
    args = _build_parser().parse_args(["run", "--quiet", "--session", "direct-cli", "--resume"])
    assert _run(args, config) == 0
    assert len(calls) == 1
    assert calls[0][0] == "检查输出"
    assert calls[0][1]["execution_mode"] == "action_only"
    assert calls[0][1]["enable_goal_dashboard"] is False


@pytest.mark.parametrize("explicit_mode", [False, True])
def test_completed_goal_resume_keeps_existing_interactive_entry(tmp_path, monkeypatch, explicit_mode):
    from sn_agent.config.schema import Config

    config = Config()
    config.agents.defaults.data_dir = str(tmp_path)
    run_dir = tmp_path / "runs" / "completed-goal"
    run_dir.mkdir(parents=True)
    (run_dir / "session.json").write_text(json.dumps({
        "task": "检查输出", "status": "goal_completed", "steps": 2,
    }))
    (run_dir / "action_handoff.json").write_text(json.dumps({
        "state": "idle", "latest_review": {"kind": "completed_root"},
    }))
    calls = []

    def interactive(args, current_config):
        calls.append((args.session, current_config))
        return 17

    monkeypatch.setattr("sn_agent.terminal_ui.interactive_terminal_available", lambda: True)
    monkeypatch.setattr("sn_agent.cli._run_interactive", interactive)
    argv = ["run", "--session", "completed-goal", "--resume"]
    if explicit_mode:
        argv += ["--execution-mode", "goal_action"]
    assert _run(_build_parser().parse_args(argv), config) == 17
    assert calls == [("completed-goal", config)]


class TestValidateResumeSession:
    def test_existing_session_ok(self, tmp_path):
        (tmp_path / "20260714-090035-a72671").mkdir()
        assert _validate_resume_session(tmp_path, "20260714-090035-a72671") is None

    def test_missing_session_errors_with_candidates(self, tmp_path):
        (tmp_path / "20260713-090000-aaaaaa").mkdir()
        (tmp_path / "20260714-090000-bbbbbb").mkdir()
        (tmp_path / "游戏QQ群").mkdir()  # 脏目录不得出现在候选列表
        error = _validate_resume_session(tmp_path, "220260714-090035-a72671")  # 多一位的手误 id
        assert error is not None
        assert "220260714-090035-a72671" in error
        assert "20260714-090000-bbbbbb" in error and "20260713-090000-aaaaaa" in error
        assert "游戏QQ群" not in error

    def test_missing_runs_root(self, tmp_path):
        error = _validate_resume_session(tmp_path / "runs", "any")
        assert error is not None and "无历史会话" in error


class TestLoadSessionMeta:
    def test_reads_task_and_steps(self, tmp_path):
        run_dir = tmp_path / "s1"
        run_dir.mkdir()
        (run_dir / "session.json").write_text(
            json.dumps({"task": "登陆成长为顶级高手", "steps": 80}), encoding="utf-8"
        )
        meta = _load_session_meta(tmp_path, "s1")
        assert meta["task"] == "登陆成长为顶级高手"
        assert meta["steps"] == 80

    def test_missing_or_corrupt_returns_empty(self, tmp_path):
        assert _load_session_meta(tmp_path, "nope") == {}
        run_dir = tmp_path / "bad"
        run_dir.mkdir()
        (run_dir / "session.json").write_text("{broken", encoding="utf-8")
        assert _load_session_meta(tmp_path, "bad") == {}


class TestBuildContinuationTask:
    def test_contains_goal_round_and_final(self):
        text = _build_continuation_task("成长为顶级高手", "已到达扬州武馆", 3)
        assert "第 3 回合" in text
        assert "成长为顶级高手" in text
        assert "已到达扬州武馆" in text
        assert "避免重复探索" in text

    def test_none_final(self):
        text = _build_continuation_task("目标", None, 2)
        assert "上一回合无收尾结论" in text

    def test_long_final_truncated(self):
        text = _build_continuation_task("目标", "长" * 2000, 2)
        assert "…（已截断）" in text
        assert "长" * 801 not in text


class TestExternalTaskLifecycle:
    def test_running_until_every_task_is_terminal(self, tmp_path):
        path = tmp_path / "external_tasks.json"
        path.write_text(json.dumps({"tasks": [
            {"id": "one", "status": "completed"},
            {"id": "two", "status": "running"},
        ]}))
        assert _external_task_lifecycle(tmp_path) == "running"

        path.write_text(json.dumps({"tasks": [
            {"id": "one", "status": "completed"},
            {"id": "two", "status": "completed"},
        ]}))
        assert _external_task_lifecycle(tmp_path) == "terminal"

    def test_missing_or_empty_lifecycle_has_no_effect(self, tmp_path):
        assert _external_task_lifecycle(tmp_path) is None
        (tmp_path / "external_tasks.json").write_text(json.dumps({"tasks": []}))
        assert _external_task_lifecycle(tmp_path) is None
