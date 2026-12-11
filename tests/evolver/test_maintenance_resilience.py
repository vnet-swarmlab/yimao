"""规则维护必须在进化循环失败时也执行。

规则状态推进依赖度量,而度量此前只在循环正常返回后才跑——一次上游网关故障就让
整轮跳过维护(实证:度量停在 0.1.184 而 stable 已 0.1.193,滞后 9 版)。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sn_agent.cli import _run_rule_maintenance


def _config(enabled=False):
    return SimpleNamespace(context_research=SimpleNamespace(
        enabled=enabled, freeze_rule_transitions=False, freeze_rule_retirement=False))


class TestMaintenanceRunsOnFailure:
    def test_maintenance_called_when_cycle_raises(self, tmp_path, monkeypatch):
        """循环抛异常时 finally 仍要跑维护,且原始异常照常外抛。"""
        calls = []
        monkeypatch.setattr(
            "sn_agent.evolver.rule_metrics.measure_deployed_rules",
            lambda *a, **k: calls.append(1) or SimpleNamespace(removed_chunk_ids=[]),
        )
        boom = RuntimeError("上游网关故障")
        with pytest.raises(RuntimeError, match="上游网关故障"):
            try:
                raise boom
            finally:
                _run_rule_maintenance(tmp_path, _config(), lambda *a: None)
        assert calls == [1], "维护必须已执行"


class TestMaintenanceNeverMasksOriginalError:
    def test_maintenance_failure_does_not_shadow_cycle_error(self, tmp_path, monkeypatch):
        """维护自身失败不能掩盖进化循环的原始异常——否则真故障消失在栈里。"""
        def explode(*a, **k):
            raise OSError("度量文件损坏")
        monkeypatch.setattr(
            "sn_agent.evolver.rule_metrics.measure_deployed_rules", explode)
        with pytest.raises(RuntimeError, match="原始故障"):
            try:
                raise RuntimeError("原始故障")
            finally:
                _run_rule_maintenance(tmp_path, _config(), lambda *a: None)

    def test_maintenance_failure_alone_is_swallowed(self, tmp_path, monkeypatch):
        def explode(*a, **k):
            raise OSError("度量文件损坏")
        monkeypatch.setattr(
            "sn_agent.evolver.rule_metrics.measure_deployed_rules", explode)
        _run_rule_maintenance(tmp_path, _config(), lambda *a: None)  # 不抛


class TestResearchConfigRouting:
    def test_freeze_flags_forwarded_when_research_enabled(self, tmp_path, monkeypatch):
        seen = {}
        monkeypatch.setattr(
            "sn_agent.evolver.rule_metrics.measure_deployed_rules",
            lambda d, **k: seen.update(k) or SimpleNamespace(removed_chunk_ids=[]),
        )
        cfg = SimpleNamespace(context_research=SimpleNamespace(
            enabled=True, freeze_rule_transitions=True, freeze_rule_retirement=True))
        _run_rule_maintenance(tmp_path, cfg, lambda *a: None)
        assert seen == {"allow_transitions": False, "allow_retirement": False}

    def test_defaults_used_when_research_disabled(self, tmp_path, monkeypatch):
        seen = {}
        monkeypatch.setattr(
            "sn_agent.evolver.rule_metrics.measure_deployed_rules",
            lambda d, **k: seen.update(k) or SimpleNamespace(removed_chunk_ids=[]),
        )
        _run_rule_maintenance(tmp_path, _config(enabled=False), lambda *a: None)
        assert seen == {"allow_transitions": False, "allow_retirement": False}


class TestReporting:
    def test_removed_rules_reported(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "sn_agent.evolver.rule_metrics.measure_deployed_rules",
            lambda *a, **k: SimpleNamespace(removed_chunk_ids=["c1", "c2"]),
        )
        steps = []
        _run_rule_maintenance(tmp_path, _config(), lambda p, d: steps.append((p, d)))
        assert steps and steps[0][0] == "维护" and "c1" in steps[0][1]
