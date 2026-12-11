"""P1.G3 Feasibility Ledger 测试。"""

import pytest

from sn_agent.runtime.feasibility_ledger import (
    Clause,
    FeasibilityLedger,
    TriggerCondition,
)


class TestTriggerCondition:
    def test_empty_never_fires(self):
        assert TriggerCondition().evaluate({"money": 999}) is False

    def test_all_clauses_and(self):
        cond = TriggerCondition([Clause("money", ">=", 500), Clause("level", ">=", 3)])
        assert cond.evaluate({"money": 500, "level": 3}) is True
        assert cond.evaluate({"money": 500, "level": 2}) is False

    def test_missing_var_is_false(self):
        assert TriggerCondition([Clause("skill", "has", "剑法")]).evaluate({}) is False

    def test_has_membership(self):
        cond = TriggerCondition([Clause("skills", "has", "剑法")])
        assert cond.evaluate({"skills": ["剑法", "轻功"]}) is True
        assert cond.evaluate({"skills": ["拳法"]}) is False

    def test_type_mismatch_is_false_not_crash(self):
        cond = TriggerCondition([Clause("money", ">=", 500)])
        assert cond.evaluate({"money": "一大笔"}) is False


class TestLedger:
    def test_record_rejects_bad_state(self):
        led = FeasibilityLedger()
        with pytest.raises(ValueError):
            led.record("g1", "nonsense")

    def test_watcher_reactivates_when_condition_met(self):
        led = FeasibilityLedger()
        led.record(
            "g1", "retry_conditioned", reason="银两不足",
            trigger=TriggerCondition([Clause("money", ">=", 500)]),
        )
        # 条件未满足：不激活
        assert led.on_world_change({"money": 200}) == []
        assert led.get("g1").state == "retry_conditioned"
        # 条件满足：激活并转 feasible
        assert led.on_world_change({"money": 600}) == ["g1"]
        assert led.get("g1").state == "feasible"

    def test_unrecoverable_and_obsolete_never_reactivate(self):
        led = FeasibilityLedger()
        led.record("g1", "unrecoverable", trigger=TriggerCondition([Clause("x", ">=", 0)]))
        led.record("g2", "obsolete", trigger=TriggerCondition([Clause("x", ">=", 0)]))
        assert led.on_world_change({"x": 100}) == []

    def test_blocked_without_trigger_not_reactivatable(self):
        led = FeasibilityLedger()
        led.record("g1", "blocked_temporary")  # 无触发条件
        assert led.on_world_change({"anything": 1}) == []
        assert led.blocked_entries()[0].goal_id == "g1"

    def test_reactivation_order_stable(self):
        led = FeasibilityLedger()
        for gid in ("a", "b", "c"):
            led.record(gid, "needs_prerequisite", trigger=TriggerCondition([Clause("k", "==", 1)]))
        assert led.on_world_change({"k": 1}) == ["a", "b", "c"]


class TestSerialization:
    def test_roundtrip(self):
        led = FeasibilityLedger()
        led.record(
            "g1", "retry_conditioned", reason="钱不够",
            trigger=TriggerCondition([Clause("money", ">=", 500)]),
        )
        led.record("g2", "unrecoverable", reason="路断了")
        restored = FeasibilityLedger.from_dict(led.to_dict())
        assert restored.get("g1").state == "retry_conditioned"
        assert restored.get("g1").trigger.evaluate({"money": 500}) is True
        assert restored.get("g2").trigger is None
