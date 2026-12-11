"""TTY routing must not change script/quiet command semantics."""

from types import SimpleNamespace

import pytest

from sn_agent.cli import _build_parser, _run, _run_interactive
from sn_agent.config.schema import Config
from sn_agent.terminal_ui import interactive_terminal_available


def test_tty_run_uses_one_persistent_ui_invocation(monkeypatch, tmp_path):
    config = Config()
    config.agents.defaults.data_dir = str(tmp_path)
    calls = []

    async def interactive(config, **kwargs):
        calls.append(kwargs)
        return 130

    monkeypatch.setattr("sn_agent.terminal_ui.interactive_terminal_available", lambda: True)
    monkeypatch.setattr("sn_agent.repl._interactive_async", interactive)
    assert _run(_build_parser().parse_args(["run", "任务"]), config) == 130
    assert len(calls) == 1
    assert calls[0]["initial"] == "任务"
    assert calls[0]["exit_when_idle"] is False
    assert calls[0]["continuation"] is None


@pytest.mark.parametrize("tty,quiet", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("stop_reason", ["completed", "conversation_reply", "goal_completed"])
def test_pipe_or_quiet_retains_plain_run_path(tty, quiet, stop_reason, monkeypatch, tmp_path, capsys):
    calls = []

    async def plain(task, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            final_content="最终答案", session_id="plain", run_dir=tmp_path,
            steps=0, stop_reason=stop_reason, task_outcome="unverified", error=None,
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("Noninteractive run must not create a terminal UI")

    monkeypatch.setattr("sn_agent.terminal_ui.interactive_terminal_available", lambda: tty)
    monkeypatch.setattr("sn_agent.cli._run_interactive", forbidden)
    monkeypatch.setattr("sn_agent.runtime.agent.run_task", plain)
    args = _build_parser().parse_args(["run", "任务", *(["--quiet"] if quiet else [])])
    assert _run(args, Config()) == 0
    assert len(calls) == 1
    assert (calls[0]["hook"] is None) is quiet
    output = capsys.readouterr()
    assert ("最终答案" in output.out) is (
        quiet or stop_reason in {"conversation_reply", "goal_completed"}
    )
    assert "session plain" in output.err
    assert "\x1b[?1049h" not in output.out


def test_tty_resume_uses_original_goal_and_stops_zero_progress_continuation(monkeypatch, tmp_path):
    config = Config()
    config.agents.defaults.data_dir = str(tmp_path)
    calls = []

    async def interactive(config, **kwargs):
        calls.append(kwargs)
        assert kwargs["initial"] == "会话原任务"
        continuation = kwargs["continuation"]
        assert continuation(SimpleNamespace(stop_reason="conversation_reply")) is None
        outcome = SimpleNamespace(steps=12, final_content="已完成这一回合", run_dir=tmp_path,
                                  stop_reason="completed")
        assert "第 2 回合" in continuation(outcome)
        assert continuation(outcome) is None
        return 0

    monkeypatch.setattr("sn_agent.cli._load_session_meta", lambda *args: {"task": "会话原任务", "steps": 12})
    monkeypatch.setattr("sn_agent.repl._interactive_async", interactive)
    args = _build_parser().parse_args(["run", "--resume", "--session", "existing"])
    assert _run_interactive(args, config) == 0
    assert len(calls) == 1


def test_tty_resume_of_completed_goal_opens_idle_without_replaying_old_goal(monkeypatch, tmp_path):
    config = Config()
    config.agents.defaults.data_dir = str(tmp_path)
    run_dir = tmp_path / "runs" / "existing"
    run_dir.mkdir(parents=True)
    (run_dir / "action_handoff.json").write_text(
        '{"state":"idle","latest_review":{"kind":"completed_root"}}',
        encoding="utf-8",
    )
    calls = []

    async def interactive(config, **kwargs):
        calls.append(kwargs)
        return 0

    monkeypatch.setattr("sn_agent.cli._load_session_meta", lambda *args: {"task": "已完成的旧目标", "steps": 8})
    monkeypatch.setattr("sn_agent.repl._interactive_async", interactive)
    args = _build_parser().parse_args(["run", "--resume", "--session", "existing"])

    assert _run_interactive(args, config) == 0
    assert calls[0]["initial"] is None
    assert calls[0]["exit_when_idle"] is False
    assert calls[0]["continuation"] is None


def test_plain_resume_of_completed_goal_requires_an_explicit_new_goal(monkeypatch, tmp_path, capsys):
    run_dir = tmp_path / "runs" / "existing"
    run_dir.mkdir(parents=True)
    (run_dir / "action_handoff.json").write_text(
        '{"state":"idle","latest_review":{"kind":"completed_root"}}',
        encoding="utf-8",
    )
    monkeypatch.setattr("sn_agent.terminal_ui.interactive_terminal_available", lambda: False)
    monkeypatch.setattr(
        "sn_agent.runtime.agent.run_task",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("不应重跑旧目标")),
    )
    args = _build_parser().parse_args([
        "run", "--resume", "--session", "existing", "--data-dir", str(tmp_path),
    ])

    assert _run(args, Config()) == 0
    assert "空闲状态" in capsys.readouterr().out


@pytest.mark.parametrize("stdin,stdout,term,expected", [
    (True, True, "xterm-256color", True),
    (False, True, "xterm-256color", False),
    (True, False, "xterm-256color", False),
    (True, True, "dumb", False),
])
def test_terminal_availability_requires_both_ttys(stdin, stdout, term, expected, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: stdin)
    monkeypatch.setattr("sys.stdout.isatty", lambda: stdout)
    monkeypatch.setenv("TERM", term)
    assert interactive_terminal_available() is expected


def test_plain_resume_stops_after_conversation_reply(monkeypatch, tmp_path, capsys):
    calls = []

    async def plain(task, **kwargs):
        calls.append(task)
        return SimpleNamespace(
            final_content="不客气。", session_id="chat", run_dir=tmp_path,
            steps=0, stop_reason="conversation_reply", task_outcome="unverified", error=None,
        )

    monkeypatch.setattr("sn_agent.runtime.agent.run_task", plain)
    monkeypatch.setattr("sn_agent.terminal_ui.interactive_terminal_available", lambda: False)
    args = _build_parser().parse_args([
        "run", "谢谢", "--resume", "--session", "chat", "--data-dir", str(tmp_path),
    ])
    assert _run(args, Config()) == 0
    assert calls == ["谢谢"]
    assert capsys.readouterr().out.count("不客气。") == 1
