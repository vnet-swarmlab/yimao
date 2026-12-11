"""P1.G4 目标分解循环（编排层）测试。"""

from sn_agent.runtime.completion_matcher import CompletionCondition
from sn_agent.runtime.feasibility_ledger import Clause, TriggerCondition
from sn_agent.runtime.goal_decomposition_loop import (
    GoalDecompositionLoop,
    SubGoalSpec,
)
from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree


def _loop():
    return GoalDecompositionLoop(GoalEvolutionTree("通关游戏"))


class TestDecompose:
    def test_adds_subgoals_and_binds_conditions(self):
        loop = _loop()
        ids = loop.decompose(loop.tree.root_id, [
            SubGoalSpec("拿钥匙", condition=CompletionCondition(any_keywords=["钥匙"])),
            SubGoalSpec("开门"),
        ])
        assert len(ids) == 2
        assert loop.tree.get(ids[0]).parent_id == loop.tree.root_id

    def test_coord_initializer_called_once_per_new_coord(self):
        seen = []
        loop = GoalDecompositionLoop(
            GoalEvolutionTree("root"), coord_initializer=seen.append,
        )
        loop.decompose(loop.tree.root_id, [
            SubGoalSpec("A", coord=("阶段1", "explore")),
            SubGoalSpec("B", coord=("阶段1", "explore")),  # 相同 coord 不重复
            SubGoalSpec("C", coord=("阶段1", "combat")),
        ])
        assert seen == [("阶段1", "explore"), ("阶段1", "combat")]


class TestSelectFocus:
    def test_selects_open_frontier_leaf(self):
        loop = _loop()
        a, b = loop.decompose(loop.tree.root_id, [SubGoalSpec("A"), SubGoalSpec("B")])
        a1 = loop.decompose(a, [SubGoalSpec("A-1")])[0]
        # A 有开放子目标 A-1，故焦点应落在前沿叶子 A-1（而非 A）
        assert loop.select_focus() == a1

    def test_no_open_leaf_clears_focus(self):
        loop = _loop()
        g = loop.decompose(loop.tree.root_id, [SubGoalSpec("G")])[0]
        loop.tree.complete(g, evidence="done")
        loop.tree.complete(loop.tree.root_id, evidence="all done")
        assert loop.select_focus() is None
        assert loop.tree.focused_goal_id is None




class TestBlockAndReactivate:
    def test_block_moves_focus_and_records_ledger(self):
        loop = _loop()
        a, b = loop.decompose(loop.tree.root_id, [SubGoalSpec("打铁"), SubGoalSpec("买药")])
        loop.select_focus()  # 焦点 = 打铁
        blocked = loop.block_focus(
            state="retry_conditioned", reason="银两不足",
            trigger=TriggerCondition([Clause("money", ">=", 500)]),
        )
        assert blocked == a
        assert loop.tree.get(a).status == "blocked"
        assert loop.ledger.get(a).state == "retry_conditioned"
        assert loop.tree.focused_goal_id == b  # 焦点转到别处



class TestStructureProjection:
    def test_structure_reflects_conditions_and_ledger(self):
        loop = _loop()
        a = loop.decompose(loop.tree.root_id, [
            SubGoalSpec("拿钥匙", condition=CompletionCondition(any_keywords=["钥匙"])),
        ])[0]
        loop.select_focus()
        gs = loop.structure()
        assert gs.top_goal == "通关游戏"
        assert gs.focus_id == a


class TestPersistence:
    def test_roundtrip_preserves_tree_conditions_ledger_and_coords(self, tmp_path):
        loop = _loop()
        goal = loop.decompose(loop.tree.root_id, [
            SubGoalSpec(
                "拿钥匙",
                condition=CompletionCondition(any_keywords=["钥匙"]),
                coord=("第一关", "explore"),
            ),
        ])[0]
        loop.tree.set_focus(goal)
        loop.block_focus(
            reason="门锁着",
            trigger=TriggerCondition([Clause("has_key", "==", True)]),
        )
        path = tmp_path / "goal_state.json"
        loop.save(path)

        restored = GoalDecompositionLoop.load(path)
        assert restored is not None
        assert restored.tree.get(goal).status == "blocked"
        assert restored.ledger.get(goal).reason == "门锁着"
        assert restored.to_dict()["conditions"][goal]["any_keywords"] == ["钥匙"]
        assert ["第一关", "explore"] in restored.to_dict()["seen_coords"]


class TestGoalStateRedaction:
    def test_save_redacts_credentials(self, tmp_path):
        # goal_state 落盘副本必须脱敏（实证曾整文件明文存 pwd）
        from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree

        loop = GoalDecompositionLoop(GoalEvolutionTree(
            "连接远程服务 example.com:6666 password=secret123456 并完成批处理"))
        path = tmp_path / "goal_state.json"
        loop.save(path)
        raw = path.read_text(encoding="utf-8")
        assert "secret123456" not in raw and "[REDACTED]" in raw
        # 内存态不受影响（与 append_step 同模式）
        assert "123456" in loop.tree.focus().description
