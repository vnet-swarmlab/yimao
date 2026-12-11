"""evolve-cycle 一条指令内聚：参数默认值 / _auto_exam_tasks / 组装层行为。

内核（run_evolution_cycle 等）正确性由 test_cycle.py 覆盖，这里 monkeypatch 内核、
只测 CLI 组装层：记忆兜底调用与传参、无新 run 快速返回、考卷自动化。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from sn_agent.cli import _auto_exam_tasks, _build_parser, _evolve_cycle
from sn_agent.config.schema import Config


def _write_run(runs_root, session_id, task, *, verdict=None,
               status="completed", task_type="general"):
    run_dir = runs_root / session_id
    run_dir.mkdir(parents=True)
    (run_dir / "session.json").write_text(json.dumps({
        "session_id": session_id, "task": task, "task_type": task_type,
        "status": status, "judge_verdict": verdict,
    }, ensure_ascii=False), encoding="utf-8")


class TestParserDefaults:
    def test_judge_and_llm_content_default_on(self):
        args = _build_parser().parse_args(["evolve-cycle"])
        assert args.judge is True
        assert args.llm_content is True

    def test_no_flags_turn_off(self):
        args = _build_parser().parse_args(
            ["evolve-cycle", "--no-judge", "--no-llm-content"]
        )
        assert args.judge is False
        assert args.llm_content is False


class TestAutoExamTasks:
    def test_builds_exam_and_returns_gateable(self, tmp_path):
        # 交替分配：第 1 条进 train、第 2 条进 frozen（防过拟合隔离）
        runs = tmp_path / "runs"
        _write_run(runs, "r1", "打铁赚钱", verdict="fail")
        _write_run(runs, "r2", "查看背包", verdict="pass")
        tasks = _auto_exam_tasks(str(tmp_path), 5, set())
        assert tasks == ["打铁赚钱"]
        assert (tmp_path / "evolver" / "exam_train.jsonl").exists()

    def test_stateful_task_filtered(self, tmp_path):
        # train 分到 [stateful, 去武馆学艺]（i=0,2），stateful 被 gateable_tasks 过滤
        runs = tmp_path / "runs"
        _write_run(runs, "r1", "登陆游戏成长为高手", verdict="fail",
                   task_type="interactive_env")
        _write_run(runs, "r2", "查看背包", verdict="pass")
        _write_run(runs, "r3", "去武馆学艺", verdict="pass")
        tasks = _auto_exam_tasks(str(tmp_path), 5, {"interactive_env"})
        assert tasks == ["去武馆学艺"]

    def test_no_runs_returns_empty(self, tmp_path):
        assert _auto_exam_tasks(str(tmp_path), 5, set()) == []


def _cycle_args(tmp_path):
    return _build_parser().parse_args(
        ["evolve-cycle", "--no-judge", "--no-llm-content", "--yes",
         "--data-dir", str(tmp_path)]
    )


class TestEvolveCycleAssembly:
    def test_no_new_runs_fast_return(self, tmp_path, monkeypatch, capsys):
        import sn_agent.evolver.cycle as cycle_mod
        import sn_agent.evolver.state as state_mod

        monkeypatch.setattr(state_mod, "discover_new_runs", lambda *a, **k: [])
        called = {"cycle": False}
        monkeypatch.setattr(
            cycle_mod, "run_evolution_cycle",
            lambda *a, **k: called.__setitem__("cycle", True),
        )

        assert _evolve_cycle(_cycle_args(tmp_path), Config()) == 0
        assert called["cycle"] is False
        assert "无新轨迹" in capsys.readouterr().out

    def test_new_runs_are_passed_to_cycle(
        self, tmp_path, monkeypatch, capsys
    ):
        import sn_agent.evolver.cycle as cycle_mod
        import sn_agent.evolver.rule_metrics as metrics_mod
        import sn_agent.evolver.state as state_mod

        monkeypatch.setattr(
            state_mod, "discover_new_runs", lambda *a, **k: ["r1", "r2"]
        )
        seen: dict = {}

        def fake_cycle(data_dir, *, run_ids, **kw):
            seen["cycle_run_ids"] = list(run_ids)
            return SimpleNamespace(run_ids=run_ids, weaknesses=[],
                                   outcomes=[], deployed=[], staged=[])

        monkeypatch.setattr(cycle_mod, "run_evolution_cycle", fake_cycle)
        monkeypatch.setattr(
            metrics_mod, "measure_deployed_rules",
            lambda data_dir, **kwargs: SimpleNamespace(removed_chunk_ids=[],
                                             measured=0, samples=0),
        )

        assert _evolve_cycle(_cycle_args(tmp_path), Config()) == 0
        assert seen["cycle_run_ids"] == ["r1", "r2"]
        assert seen["cycle_run_ids"] == ["r1", "r2"]
        out = capsys.readouterr().out
        assert "再次执行本命令" in out
