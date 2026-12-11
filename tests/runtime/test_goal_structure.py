"""P1.G5 goal_structure 投影测试。"""

from sn_agent.runtime.completion_matcher import CompletionCondition
from sn_agent.runtime.feasibility_ledger import (
    Clause,
    FeasibilityLedger,
    TriggerCondition,
)
from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree
from sn_agent.runtime.goal_structure import build_goal_structure


def _tree_with_focus():
    t = GoalEvolutionTree("通关游戏")
    a = t.add_goal("阶段A", parent_id=t.root_id, relation="requires")
    b = t.add_goal("拿到钥匙", parent_id=a, relation="requires")
    t.set_focus(b)
    return t, a, b


class TestProjection:
    def test_top_goal_and_focus(self):
        t, a, b = _tree_with_focus()
        gs = build_goal_structure(t)
        assert gs.top_goal == "通关游戏"
        assert gs.focus_id == b
        assert gs.focus_description == "拿到钥匙"

    def test_active_chain_root_to_focus(self):
        t, a, b = _tree_with_focus()
        gs = build_goal_structure(t)
        assert [v.description for v in gs.active_chain] == ["通关游戏", "阶段A", "拿到钥匙"]

    def test_open_subgoals_exclude_root(self):
        t, a, b = _tree_with_focus()
        gs = build_goal_structure(t)
        ids = {v.goal_id for v in gs.open_subgoals}
        assert t.root_id not in ids
        assert a in ids and b in ids

    def test_completed_goal_not_in_open_subgoals(self):
        t, a, b = _tree_with_focus()
        t.complete(b, evidence="拿到了")
        gs = build_goal_structure(t)
        assert b not in {v.goal_id for v in gs.open_subgoals}


class TestComposition:
    def test_success_criteria_from_condition(self):
        t, a, b = _tree_with_focus()
        conds = {b: CompletionCondition(all_keywords=["铜钥匙"], source="game")}
        gs = build_goal_structure(t, conditions=conds)
        view_b = next(v for v in gs.active_chain if v.goal_id == b)
        assert "铜钥匙" in view_b.success_criteria and "game" in view_b.success_criteria

    def test_feasibility_from_ledger(self):
        t, a, b = _tree_with_focus()
        led = FeasibilityLedger()
        led.record("dummy", "feasible")  # 无关条目
        led.record(b, "retry_conditioned", trigger=TriggerCondition([Clause("money", ">=", 5)]))
        gs = build_goal_structure(t, ledger=led)
        view_b = next(v for v in gs.active_chain if v.goal_id == b)
        assert view_b.feasibility == "retry_conditioned"


class TestPromptText:
    def test_to_prompt_text_contains_key_parts(self):
        t, a, b = _tree_with_focus()
        conds = {b: CompletionCondition(any_keywords=["钥匙"])}
        text = build_goal_structure(t, conditions=conds).to_prompt_text()
        assert "顶层目标：通关游戏" in text
        assert "当前焦点 [g2]：拿到钥匙" in text
        assert "active chain" in text
