"""Phase 3 集成：C-7（分解→ensure_coord_initialized）与 C-1（目标系统→Coord）闭合。"""

from sn_agent.evolver.graph_analyzer import GraphAnalyzer
from sn_agent.runtime.fragment_store import FragmentStore
from sn_agent.runtime.goal_decomposition_loop import (
    GoalDecompositionLoop,
    SubGoalSpec,
)
from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree
from sn_agent.runtime.goal_structure import build_goal_structure


def test_c7_decomposition_initializes_coord_in_fragment_store():
    # G4 的 coord_initializer 直接接 FragmentStore.ensure_coord_initialized
    fs = FragmentStore()
    tree = GoalEvolutionTree("通关")
    loop = GoalDecompositionLoop(tree, coord_initializer=fs.ensure_coord_initialized)

    loop.decompose(tree.root_id, [
        SubGoalSpec("找钥匙", coord=("阶段A", "navigate")),
        SubGoalSpec("找钥匙2", coord=("阶段A", "navigate")),  # 同 coord 不重复
        SubGoalSpec("打boss", coord=("阶段B", "combat")),
    ])

    # 两个不同 Coord 各自建了空 deductive_draft Recipe（C-7 生命周期起点）
    assert fs.recipes_for_coord(("阶段A", "navigate"))
    assert fs.recipes_for_coord(("阶段B", "combat"))
    for coord in (("阶段A", "navigate"), ("阶段B", "combat")):
        r = fs.recipes_for_coord(coord)[0]
        assert r.chunk is None and r.state == "deductive_draft"


def test_c1_locate_coord_matches_decomposition_phase():
    # C-1：GraphAnalyzer 从目标系统 active chain 定位的 Coord，与分解时用的阶段一致
    fs = FragmentStore()
    tree = GoalEvolutionTree("通关")
    phase = tree.add_goal("阶段A", parent_id=tree.root_id)
    leaf = tree.add_goal("找钥匙", parent_id=phase)
    tree.set_focus(leaf)

    ga = GraphAnalyzer(fs)
    coord = ga.locate_coord(build_goal_structure(tree), segment_type="navigate")
    assert coord == ("阶段A", "navigate")
    # 定位即初始化，可直接构建（空）注入片段
    assert fs.build_system_section(coord) == ""
