"""auto_cycle 单元测试：opt-in 闸门、新 run 阈值、摘要与失败吞掉。

进化循环本体的正确性由 test_cycle.py 覆盖，这里只测触发编排（monkeypatch 循环）。
"""

from __future__ import annotations

import asyncio
import json
import threading

import pytest

from sn_agent.config.schema import Config
from sn_agent.evolver import auto_cycle as ac
from sn_agent.evolver.cycle import CandidateOutcome, CycleResult
from sn_agent.evolver.patch_generator import PatchCandidate


def _write_runs(data_dir, count: int) -> None:
    for i in range(count):
        run_dir = data_dir / "runs" / f"r{i}"
        run_dir.mkdir(parents=True)
        (run_dir / "session.json").write_text(json.dumps({"session_id": f"r{i}"}))


def _config(enable: bool = True, min_new_runs: int = 2) -> Config:
    config = Config()
    config.evolution.enable = enable
    config.evolution.sentinel.enable = enable
    config.evolution.auto_cycle.enable = enable
    config.evolution.auto_cycle.min_new_runs = min_new_runs
    return config


def _fake_content(attribution, evidence=""):
    return "补丁内容"


def test_disabled_by_default(tmp_path):
    data_dir = tmp_path / "data"
    _write_runs(data_dir, 5)
    assert ac.auto_cycle_if_due(data_dir, Config(), content_fn=_fake_content) is None


def test_insufficient_new_runs_returns_none(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    _write_runs(data_dir, 1)
    called = []
    monkeypatch.setattr(ac, "run_evolution_cycle", lambda *a, **k: called.append(1))
    assert ac.auto_cycle_if_due(data_dir, _config(min_new_runs=2), content_fn=_fake_content) is None
    assert not called


@pytest.mark.parametrize("deployed", [False, True])
def test_enough_runs_triggers_cycle_and_summarizes(tmp_path, monkeypatch, deployed):
    data_dir = tmp_path / "data"
    _write_runs(data_dir, 3)
    result = CycleResult(run_ids=["r0", "r1", "r2"])
    if deployed:
        cand = PatchCandidate(
            candidate_id="c1", target_asset_type="prompt_rule", target_hint="general",
            patch_kind="add", content="正文", rationale="理由", source_weakness_id="w1",
        )
        result.outcomes.append(CandidateOutcome(cand, None, "deployed", "0.1.1"))
    seen: dict = {}

    def fake_cycle(data_dir_arg, **kwargs):
        seen.update(kwargs, data_dir=data_dir_arg)
        return result

    monkeypatch.setattr(ac, "run_evolution_cycle", fake_cycle)
    note = ac.auto_cycle_if_due(data_dir, _config(min_new_runs=3), content_fn=_fake_content)
    assert seen["run_ids"] == ["r0", "r1", "r2"]
    assert seen["content_fn"] is _fake_content
    if deployed:
        assert note is not None and "部署 1 个候选" in note and "哨兵" in note
    else:
        assert note is not None and "无候选部署" in note


def test_cycle_failure_swallowed(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    _write_runs(data_dir, 2)

    def boom(*args, **kwargs):
        raise RuntimeError("炸")

    monkeypatch.setattr(ac, "run_evolution_cycle", boom)
    assert ac.auto_cycle_if_due(data_dir, _config(), content_fn=_fake_content) is None


def test_cancelled_cycle_stops_between_candidates(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    _write_runs(data_dir, 2)
    cancel_event = threading.Event()
    calls = []

    def fake_cycle(data_dir_arg, **kwargs):
        calls.append("started")
        kwargs["content_fn"](object(), "")

    monkeypatch.setattr(ac, "run_evolution_cycle", fake_cycle)
    cancel_event.set()
    with pytest.raises(ac.AutoCycleCancelled):
        ac.auto_cycle_if_due(
            data_dir,
            _config(),
            cancel_event=cancel_event,
        )
    assert calls == []


def test_llm_content_generation_cancels_in_flight_request(monkeypatch):
    cancel_event = threading.Event()
    started = threading.Event()
    errors = []

    async def fake_generate(provider, model, attribution, evidence):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(
        "sn_agent.evolver.llm_backends.llm_generate_patch_content",
        fake_generate,
    )
    monkeypatch.setattr(
        "sn_agent.runtime.providers.factory.make_evolver_provider",
        lambda config: (object(), "model"),
    )
    content_fn = ac._make_llm_content_fn(_config(), cancel_event)

    def run():
        try:
            content_fn(object(), "")
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    assert started.wait(1)
    cancel_event.set()
    worker.join(2)
    content_fn.close()

    assert not worker.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], ac.AutoCycleCancelled)


def test_llm_content_generation_reuses_one_event_loop(monkeypatch):
    loop_ids = []

    async def fake_generate(provider, model, attribution, evidence):
        loop_ids.append(id(asyncio.get_running_loop()))
        return "补丁"

    monkeypatch.setattr(
        "sn_agent.evolver.llm_backends.llm_generate_patch_content",
        fake_generate,
    )
    monkeypatch.setattr(
        "sn_agent.runtime.providers.factory.make_evolver_provider",
        lambda config: (object(), "model"),
    )
    content_fn = ac._make_llm_content_fn(_config())
    try:
        assert content_fn(object(), "") == "补丁"
        assert content_fn(object(), "") == "补丁"
    finally:
        content_fn.close()

    assert len(set(loop_ids)) == 1


class TestAutoRuleMaintenance:
    """自动维护收尾:度量→纯淘汰 release 自动晋级,免手动 rules-metrics+promote。"""

    def test_promotes_when_retirement_staged(self, tmp_path, monkeypatch):
        from sn_agent.evolver.rule_metrics import RuleMetricsReport
        promoted = []
        monkeypatch.setattr(
            "sn_agent.evolver.rule_metrics.measure_deployed_rules",
            lambda d, **kw: RuleMetricsReport(
                removed_chunk_ids=["c1", "c2"], samples=5,
                staged_release_version="0.1.200"),
        )
        import sn_agent.evolver.deployer as dep
        monkeypatch.setattr(dep, "promote",
                            lambda d, stage, **k: promoted.append(stage))
        note = ac._auto_rule_maintenance(tmp_path)
        assert promoted == []
        assert "暂存规则淘汰候选 2 条" in note

    def test_no_retirement_no_promote(self, tmp_path, monkeypatch):
        from sn_agent.evolver.rule_metrics import RuleMetricsReport
        promoted = []
        monkeypatch.setattr(
            "sn_agent.evolver.rule_metrics.measure_deployed_rules",
            lambda d, **kw: RuleMetricsReport(samples=0),
        )
        import sn_agent.evolver.deployer as dep
        monkeypatch.setattr(dep, "promote",
                            lambda d, stage, **k: promoted.append(stage))
        assert ac._auto_rule_maintenance(tmp_path) == ""
        assert promoted == []

    def test_failure_swallowed(self, tmp_path, monkeypatch):
        def _boom(d, **kw):
            raise RuntimeError("度量崩了")
        monkeypatch.setattr(
            "sn_agent.evolver.rule_metrics.measure_deployed_rules", _boom)
        assert ac._auto_rule_maintenance(tmp_path) == ""  # 吞异常不炸


class TestMaintenanceAlwaysRuns:
    """闭环②：资产维护独立于「这次是否进化」——否则规则只进不出。"""

    def test_maintenance_runs_when_new_runs_insufficient(self, tmp_path, monkeypatch):
        called = []
        monkeypatch.setattr(ac, "_auto_rule_maintenance",
                            lambda d, c=None: called.append("m") or "；已淘汰 1 条")
        data_dir = tmp_path / "data"
        _write_runs(data_dir, 1)  # 少于 min_new_runs
        note = ac.auto_cycle_if_due(data_dir, _config(min_new_runs=5),
                                    content_fn=_fake_content)
        assert called, "新 run 不足时也应执行维护"
        assert note and "规则维护" in note

    def test_maintenance_runs_when_cycle_fails(self, tmp_path, monkeypatch):
        called = []
        monkeypatch.setattr(ac, "_auto_rule_maintenance",
                            lambda d, c=None: called.append("m") or "；已淘汰 2 条")

        def _boom(*a, **k):
            raise RuntimeError("配额撞上限")

        monkeypatch.setattr(ac, "run_evolution_cycle", _boom)
        data_dir = tmp_path / "data"
        _write_runs(data_dir, 5)
        note = ac.auto_cycle_if_due(data_dir, _config(min_new_runs=2),
                                    content_fn=_fake_content)
        assert called, "进化失败时最需要维护腾空间"
        assert note and "规则维护" in note


class TestStagnationNote:
    """平台期播报接进循环收尾：检测到了但没人看见等于没检测。"""

    def _cycle(self, monkeypatch, data_dir):
        _write_runs(data_dir, 3)
        monkeypatch.setattr(ac, "_auto_rule_maintenance", lambda d, c=None: "")
        monkeypatch.setattr(ac, "run_evolution_cycle",
                            lambda *a, **k: CycleResult(run_ids=["r0", "r1", "r2"]))

    def test_note_appended_when_plateaued(self, tmp_path, monkeypatch):
        data_dir = tmp_path / "data"
        self._cycle(monkeypatch, data_dir)
        monkeypatch.setattr(
            "sn_agent.evolver.sentinel.check_stagnation",
            lambda d, **k: {
                "stagnated": True, "saturated": False, "deploys_since_gain": 7,
                "best_success_rate": 0.5, "best_version": "0.1.9",
                "evaluated_deploys": 8, "recent": [],
            },
        )
        note = ac.auto_cycle_if_due(data_dir, _config(min_new_runs=3),
                                    content_fn=_fake_content)
        assert note and "平台期" in note and "7 次部署" in note

    def test_silent_when_not_plateaued(self, tmp_path, monkeypatch):
        data_dir = tmp_path / "data"
        self._cycle(monkeypatch, data_dir)
        monkeypatch.setattr("sn_agent.evolver.sentinel.check_stagnation",
                            lambda d, **k: None)
        note = ac.auto_cycle_if_due(data_dir, _config(min_new_runs=3),
                                    content_fn=_fake_content)
        assert note and "平台期" not in note

    def test_detection_failure_does_not_break_cycle(self, tmp_path, monkeypatch):
        """与哨兵同纪律：检测炸了不能影响进化结果。"""
        data_dir = tmp_path / "data"
        self._cycle(monkeypatch, data_dir)

        def _boom(*a, **k):
            raise RuntimeError("账本损坏")

        monkeypatch.setattr("sn_agent.evolver.sentinel.check_stagnation", _boom)
        note = ac.auto_cycle_if_due(data_dir, _config(min_new_runs=3),
                                    content_fn=_fake_content)
        assert note and "无候选部署" in note

    def test_disabled_sentinel_skips_detection(self, tmp_path, monkeypatch):
        data_dir = tmp_path / "data"
        self._cycle(monkeypatch, data_dir)
        called = []
        monkeypatch.setattr("sn_agent.evolver.sentinel.check_stagnation",
                            lambda d, **k: called.append(1))
        config = _config(min_new_runs=3)
        config.evolution.sentinel.enable = False
        ac.auto_cycle_if_due(data_dir, config, content_fn=_fake_content)
        assert not called

    def test_saturated_reports_harder_tasks_not_wider_search(self, tmp_path, monkeypatch):
        """触顶与平台期的处方相反，播报必须分开——这正是真实账本的形态。"""
        data_dir = tmp_path / "data"
        self._cycle(monkeypatch, data_dir)
        monkeypatch.setattr(
            "sn_agent.evolver.sentinel.check_stagnation",
            lambda d, **k: {
                "stagnated": True, "saturated": True, "deploys_since_gain": 10,
                "best_success_rate": 1.0, "best_version": "0.1.1",
                "evaluated_deploys": 11, "recent": [],
            },
        )
        note = ac.auto_cycle_if_due(data_dir, _config(min_new_runs=3),
                                    content_fn=_fake_content)
        assert note and "触顶" in note and "更难的任务集" in note
        assert "放宽候选生成" not in note, "触顶时不该建议扩大搜索"
