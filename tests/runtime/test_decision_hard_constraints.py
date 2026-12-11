"""P3.5 决策硬约束（字段互斥）测试。"""

from sn_agent.runtime.decision_hard_constraints import (
    MutualExclusion,
    apply_hard_constraints,
)


class TestHardConstraints:
    def test_navigate_to_clears_direction(self):
        out = apply_hard_constraints({"navigate_to": "扬州", "direction": "north"})
        assert out == {"navigate_to": "扬州"}

    def test_no_primary_leaves_fields(self):
        fields = {"direction": "north"}
        assert apply_hard_constraints(fields) == {"direction": "north"}

    def test_empty_primary_not_triggered(self):
        for empty in ("", None, [], {}):
            out = apply_hard_constraints({"navigate_to": empty, "direction": "north"})
            assert out.get("direction") == "north"

    def test_does_not_mutate_input(self):
        fields = {"navigate_to": "扬州", "direction": "north"}
        apply_hard_constraints(fields)
        assert "direction" in fields  # 原 dict 未变

    def test_custom_rules(self):
        rules = (MutualExclusion("attack", ("flee", "rest")),)
        out = apply_hard_constraints({"attack": "boss", "flee": "x", "rest": "y"}, rules)
        assert out == {"attack": "boss"}
