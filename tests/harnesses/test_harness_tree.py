"""Phase 4 Harness Tree：分支/隔离/router/merge-prune 策略测试。"""

import pytest

from sn_agent.harnesses.branch_policy import BranchPolicy, apply_policy, evaluate_branch
from sn_agent.harnesses.router import Router
from sn_agent.harnesses.tree import HarnessTree, HarnessTreeError
from sn_agent.runtime.fragment_store import Chunk


class TestTree:
    def test_add_and_query_branches(self):
        t = HarnessTree()
        t.add_branch("coding", domain="coding", match_keywords=["代码", "bug"])
        t.add_branch("coding_py", domain="coding", parent_id="coding", match_keywords=["python"])
        assert t.depth("coding") == 1 and t.depth("coding_py") == 2
        assert {b.branch_id for b in t.children("coding")} == {"coding_py"}

    def test_duplicate_and_bad_parent_rejected(self):
        t = HarnessTree()
        t.add_branch("a", domain="x")
        with pytest.raises(HarnessTreeError):
            t.add_branch("a", domain="x")
        with pytest.raises(HarnessTreeError):
            t.add_branch("b", domain="x", parent_id="nope")

    def test_coord_rules_isolated_per_branch(self):
        # 同一 Coord 在不同分支的 FragmentStore 互不影响
        t = HarnessTree()
        a = t.add_branch("a", domain="x")
        b = t.add_branch("b", domain="y")
        coord = ("阶段1", "navigate")
        a.fragment_store.add_chunk(coord, Chunk("c", "t", "FIX-A")).state = "validated"
        assert a.fragment_store.build_system_section(coord) == "FIX-A"
        assert b.fragment_store.build_system_section(coord) == ""  # 隔离

    def test_prune_removes_subtree(self):
        t = HarnessTree()
        t.add_branch("a", domain="x")
        t.add_branch("a1", domain="x", parent_id="a")
        t.remove_branch("a", reparent_children=False)
        assert {b.branch_id for b in t.branches()} == {"root"}

    def test_merge_reparents_children(self):
        t = HarnessTree()
        t.add_branch("a", domain="x")
        t.add_branch("a1", domain="x", parent_id="a")
        t.remove_branch("a", reparent_children=True)
        assert t.get("a1").parent_id == "root"

    def test_root_not_removable(self):
        with pytest.raises(HarnessTreeError):
            HarnessTree().remove_branch("root")


class TestRouter:
    def _tree(self):
        t = HarnessTree()
        t.add_branch("coding", domain="coding", match_keywords=["代码", "bug"])
        t.add_branch("coding_py", domain="coding", parent_id="coding", match_keywords=["python"])
        t.add_branch("game", domain="interactive_env", match_keywords=["游戏", "关卡"])
        return t

    def test_route_by_task_type(self):
        r = Router(self._tree())
        assert r.route("随便", task_type="interactive_env").branch_id == "game"

    def test_route_by_keyword(self):
        r = Router(self._tree())
        assert r.route("帮我修 bug").branch_id == "coding"

    def test_prefers_deeper_more_specific(self):
        r = Router(self._tree())
        # task_type=coding 命中 coding 与 coding_py(python 关键词)；更专的 coding_py 胜出
        assert r.route("写 python 代码", task_type="coding").branch_id == "coding_py"

    def test_no_match_falls_back_to_root(self):
        r = Router(self._tree())
        assert r.route("完全无关的任务").branch_id == "root"


class TestBranchPolicy:
    def _tree_with_metrics(self, child_ok, child_total, parent_ok, parent_total):
        t = HarnessTree()
        root = t.get("root")
        root.metrics.success, root.metrics.total = parent_ok, parent_total
        b = t.add_branch("b", domain="x")
        b.metrics.success, b.metrics.total = child_ok, child_total
        return t, b, root

    def test_keep_when_insufficient_samples(self):
        t, b, root = self._tree_with_metrics(1, 3, 5, 100)
        assert evaluate_branch(b, root, BranchPolicy(min_samples=20)) == "keep"

    def test_prune_when_absolute_low(self):
        t, b, root = self._tree_with_metrics(4, 40, 80, 100)  # 0.1 << 0.3
        assert evaluate_branch(b, root, BranchPolicy(min_samples=20)) == "prune"

    def test_prune_when_regressed_vs_parent(self):
        t, b, root = self._tree_with_metrics(50, 100, 90, 100)  # 0.5 vs 0.9
        assert evaluate_branch(b, root, BranchPolicy(min_samples=20)) == "prune"

    def test_merge_when_no_gain(self):
        t, b, root = self._tree_with_metrics(70, 100, 69, 100)  # 0.70 vs 0.69，无正收益
        assert evaluate_branch(b, root, BranchPolicy(min_samples=20)) == "merge"

    def test_keep_when_clearly_better(self):
        t, b, root = self._tree_with_metrics(90, 100, 60, 100)
        assert evaluate_branch(b, root, BranchPolicy(min_samples=20)) == "keep"

    def test_apply_policy_over_tree(self):
        t, b, root = self._tree_with_metrics(90, 100, 60, 100)
        actions = apply_policy(t, BranchPolicy(min_samples=20))
        assert actions == {"b": "keep"}
