"""P3.3/P3.4 GraphAnalyzer：binary/soft Rate₁ + Rate₂ + oracle + Coord定位 + 版本事件。"""

from sn_agent.evolver.graph_analyzer import GraphAnalyzer, StepSample, measure_rates
from sn_agent.evolver.version_manager import Release, VersionManager
from sn_agent.runtime.fragment_store import Chunk, FragmentStore
from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree
from sn_agent.runtime.goal_structure import build_goal_structure


def _chunk(**kw):
    return Chunk("c1", "导航时先定位", "导航前先确认坐标", keyword_anchors=["导航", "坐标"], **kw)


class TestMeasureRates:
    def test_binary_rate1_keyword(self):
        samples = [StepSample("我要导航过去"), StepSample("先看看坐标"), StepSample("随便走走")]
        rep = measure_rates(samples, _chunk(), similarity_fn=None)  # 仅 keyword 信号
        assert abs(rep.binary_rate1 - 2 / 3) < 1e-9

    def test_soft_rate1_is_mean_cosine(self):
        # soft = 平均 cosine，连续值（不过阈）；用固定相似度函数便于断言
        samples = [StepSample("a"), StepSample("b")]
        rep = measure_rates(samples, _chunk(), similarity_fn=lambda x, y: 0.4)
        assert rep.soft_rate1 == 0.4          # 均值
        assert rep.binary_rate1 == 0.0        # 0.4 < θ₁=0.5，keyword 也没命中

    def test_rate2_among_activated(self):
        samples = [
            StepSample("导航", field_correct=True),
            StepSample("导航", field_correct=False),
            StepSample("无关", field_correct=True),  # 未激活不计
        ]
        rep = measure_rates(samples, _chunk(), similarity_fn=None)
        assert rep.activated == 2 and rep.rate2 == 0.5

    def test_oracle_filters_denominator(self):
        # trigger_condition：仅当 obs 含"没有出路"才计入分母
        chunk = Chunk("c", "t", "换方向", keyword_anchors=["换方向"],
                      trigger_condition={"obs_contains_any": ["没有出路"]})
        samples = [
            StepSample("我要换方向", obs="这个方向没有出路"),  # 计入且激活
            StepSample("换方向", obs="一切正常"),              # 不计入分母（oracle 排除）
        ]
        rep = measure_rates(samples, chunk, similarity_fn=None)
        assert rep.total == 1 and rep.binary_rate1 == 1.0

    def test_empty(self):
        rep = measure_rates([], _chunk())
        assert (rep.binary_rate1, rep.soft_rate1, rep.rate2) == (0.0, 0.0, 0.0)


class TestCoordLocation:
    def test_locate_from_active_chain(self):
        tree = GoalEvolutionTree("通关")
        phase = tree.add_goal("阶段A", parent_id=tree.root_id)
        leaf = tree.add_goal("找钥匙", parent_id=phase)
        tree.set_focus(leaf)
        fs = FragmentStore()
        coord = GraphAnalyzer(fs).locate_coord(build_goal_structure(tree), segment_type="navigate")
        assert coord == ("阶段A", "navigate")
        assert fs.recipes_for_coord(coord)  # C-7 初始化


class TestAnalyze:
    def test_binary_positive_validates(self):
        fs = FragmentStore()
        ga = GraphAnalyzer(fs)
        coord = ("阶段A", "navigate")
        chunk = _chunk()
        fs.add_chunk(coord, chunk)
        res = ga.analyze(coord, chunk, [StepSample("导航") for _ in range(5)])
        assert res.state == "validated" and res.report.binary_rate1 == 1.0

    def test_shadow_freezes(self):
        fs = FragmentStore()
        ga = GraphAnalyzer(fs)
        ga.stage = "shadow"
        coord = ("阶段A", "navigate")
        chunk = _chunk()
        fs.add_chunk(coord, chunk)
        res = ga.analyze(coord, chunk, [StepSample("导航") for _ in range(5)])
        assert res.state == "deductive_draft"  # 冻结不迁移

    def test_true_failure_surfaced(self):
        fs = FragmentStore()
        ga = GraphAnalyzer(fs)
        coord = ("阶段A", "navigate")
        chunk = _chunk(policy_required=True)
        fs.add_chunk(coord, chunk)
        # 全未激活（binary=0），policy_required → TRUE_FAILURE 告警
        res = ga.analyze(coord, chunk, [StepSample("无关内容") for _ in range(3)],
                         similarity_fn=None)
        assert res.report.binary_rate1 == 0.0
        assert res.true_failure is True
        assert res.state == "promoted"  # 强制留存精炼

    def test_c6_chain(self):
        fs = FragmentStore()
        ga = GraphAnalyzer(fs)
        coord = ("阶段A", "navigate")
        recipe = fs.add_chunk(coord, _chunk())
        recipe.state = "validated"
        vm = VersionManager("0.1.0", on_version_change=ga.on_harness_version_change)
        vm.deploy(Release("0.2.0", "0.1.0", ["c1"]), mode="shadow")
        assert recipe.state == "pending_revalidation" and ga.stage == "shadow"
