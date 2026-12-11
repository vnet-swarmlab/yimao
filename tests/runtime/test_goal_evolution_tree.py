"""P1.G1 目标演化树测试。"""

import pytest

from sn_agent.runtime.goal_evolution_tree import (
    GoalEvolutionTree,
    GoalTreeError,
)


def _tree():
    return GoalEvolutionTree("通关游戏")


class TestGrowth:
    def test_root_created_and_focused(self):
        t = _tree()
        assert t.get(t.root_id).description == "通关游戏"
        assert t.focused_goal_id == t.root_id
        assert t.focus().goal_id == t.root_id

    def test_add_goal_does_not_change_focus(self):
        t = _tree()
        child = t.add_goal("到达第一关", parent_id=t.root_id, relation="requires")
        assert t.get(child).parent_id == t.root_id
        assert t.get(child).relation == "requires"
        assert t.focused_goal_id == t.root_id  # 生长不改焦点

    def test_add_goal_rejects_bad_parent_and_relation(self):
        t = _tree()
        with pytest.raises(GoalTreeError):
            t.add_goal("x", parent_id="nope")
        with pytest.raises(GoalTreeError):
            t.add_goal("x", parent_id=t.root_id, relation="bogus")

    def test_children_and_active_chain(self):
        t = _tree()
        a = t.add_goal("阶段A", parent_id=t.root_id)
        b = t.add_goal("阶段A的子任务", parent_id=a)
        assert [n.goal_id for n in t.children(t.root_id)] == [a]
        t.set_focus(b)
        assert [n.goal_id for n in t.active_chain()] == [t.root_id, a, b]


class TestCompletionEvidence:
    def test_complete_requires_evidence(self):
        t = _tree()
        g = t.add_goal("拿到钥匙", parent_id=t.root_id)
        with pytest.raises(GoalTreeError, match="证据"):
            t.set_status(g, "completed", evidence=None)
        with pytest.raises(GoalTreeError, match="证据"):
            t.set_status(g, "completed", evidence="   ")

    def test_complete_with_evidence_records_it(self):
        t = _tree()
        g = t.add_goal("拿到钥匙", parent_id=t.root_id)
        t.complete(g, evidence="背包出现【铜钥匙】")
        node = t.get(g)
        assert node.status == "completed"
        assert "背包出现【铜钥匙】" in node.evidence

    def test_non_completed_status_allows_empty_evidence(self):
        t = _tree()
        g = t.add_goal("走小路", parent_id=t.root_id)
        t.set_status(g, "superseded")  # 重拆保留旧分支，无需证据
        assert t.get(g).status == "superseded"


class TestSingleFocus:
    def test_only_one_focus(self):
        t = _tree()
        a = t.add_goal("A", parent_id=t.root_id)
        b = t.add_goal("B", parent_id=t.root_id)
        t.set_focus(a)
        assert t.focused_goal_id == a
        t.set_focus(b)
        assert t.focused_goal_id == b  # 焦点被替换，非累加

    def test_terminal_goal_cannot_be_focused(self):
        t = _tree()
        g = t.add_goal("G", parent_id=t.root_id)
        t.complete(g, evidence="done")
        with pytest.raises(GoalTreeError, match="终局"):
            t.set_focus(g)


class TestAuxiliaryResume:
    def test_aux_goal_blocks_parent_and_shifts_focus(self):
        t = _tree()
        main = t.add_goal("打造武器", parent_id=t.root_id)
        t.set_focus(main)
        aux = t.add_auxiliary_goal("先攒够 500 两银子", for_goal_id=main)
        assert t.get(main).status == "blocked"
        assert t.get(aux).resume_goal_id == main
        assert t.focused_goal_id == aux

    def test_completing_aux_returns_focus_and_unblocks(self):
        t = _tree()
        main = t.add_goal("打造武器", parent_id=t.root_id)
        aux = t.add_auxiliary_goal("先攒够 500 两银子", for_goal_id=main)
        t.complete(aux, evidence="银两=500")
        assert t.get(aux).status == "completed"
        assert t.get(main).status == "open"        # 阻塞解除
        assert t.focused_goal_id == main           # 焦点自动返回


class TestSerialization:
    def test_roundtrip_preserves_structure_and_focus(self):
        t = _tree()
        a = t.add_goal("A", parent_id=t.root_id, relation="requires")
        b = t.add_auxiliary_goal("辅助", for_goal_id=a)
        t.complete(b, evidence="ok")
        restored = GoalEvolutionTree.from_dict(t.to_dict())
        assert restored.root_id == t.root_id
        assert restored.focused_goal_id == t.focused_goal_id
        assert {n.goal_id for n in restored.all_goals()} == {n.goal_id for n in t.all_goals()}
        assert restored.get(a).relation == "requires"
        assert restored.get(b).evidence == ["ok"]

    def test_counter_restored_avoids_id_collision(self):
        t = _tree()
        t.add_goal("A", parent_id=t.root_id)
        restored = GoalEvolutionTree.from_dict(t.to_dict())
        new_id = restored.add_goal("B", parent_id=restored.root_id)
        assert new_id not in {"g0", "g1"}  # 不与已有 id 冲突


def test_mark_steps_records_dispatch_and_end_segments():
    tree = GoalEvolutionTree("root")
    a = tree.add_goal("a", tree.root_id)
    b = tree.add_goal("b", tree.root_id)
    tree.set_focus(a)
    assert tree.mark_steps(5) == []
    tree.complete(a, "done@9")
    tree.set_focus(b)
    ended = tree.mark_steps(9)
    assert [n.goal_id for n in ended] == [a]
    assert (tree.get(a).started_step, tree.get(a).ended_step) == (5, 9)
    assert tree.get(b).started_step == 9
    tree.set_status(b, "blocked")
    tree.set_focus(tree.add_goal("aux", b))
    tree.mark_steps(12)
    tree.set_status(b, "open")
    tree.set_focus(b)  # 恢复挂起目标：覆盖起点
    tree.mark_steps(20)
    assert tree.get(b).started_step == 20


def test_mark_steps_phase_node_and_resume():
    tree = GoalEvolutionTree("root")
    phase = tree.add_goal("phase", tree.root_id)
    leaf = tree.add_goal("leaf", phase)
    tree.set_focus(leaf)
    tree.mark_steps(3)
    tree.complete(leaf, "x")
    tree.complete(phase, "x")
    tree.mark_steps(8)
    assert (tree.get(phase).started_step, tree.get(phase).ended_step) == (3, 8)

    restored = GoalEvolutionTree.from_dict(tree.to_dict())
    assert restored.get(leaf).started_step == 3
    assert restored.mark_steps(30) == []  # 旧节点不被重记，恢复不算重新派发
    assert restored.get(restored.root_id).started_step == 0


def test_mark_steps_ignores_terminal_nodes_from_old_trees():
    data = GoalEvolutionTree("root").to_dict()
    data["nodes"].append({"goal_id": "g1", "description": "old", "parent_id": "g0", "status": "completed"})
    tree = GoalEvolutionTree.from_dict(data)
    assert tree.mark_steps(50) == [] and tree.get("g1").ended_step is None
