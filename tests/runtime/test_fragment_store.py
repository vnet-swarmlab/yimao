"""P3.1/P3.2 FragmentStore + Recipe 三路分流状态机测试（对齐《Decision Prompt 方法论》§5）。"""

from sn_agent.runtime.fragment_store import Chunk, FragmentStore, Recipe


def _chunk(cid="c1", policy_required=False):
    return Chunk(
        cid, text="规则说明", fix_text="注入文本",
        keyword_anchors=["导航"], policy_required=policy_required,
    )


def _recipe(**kw):
    return Recipe(coord=("阶段1", "navigate"), chunk=_chunk(**kw))


class TestThreeWayBranch:
    def test_binary_positive_goes_validated(self):
        # binary Rate₁>0 → 直接 validated（不再是 0.5 门槛）
        assert _recipe().record_round(binary_rate1=0.1, soft_rate1=0.0) == "validated"

    def test_binary_zero_soft_high_goes_promoted(self):
        # binary=0 且 soft≥0.15 → promoted（精炼态）
        assert _recipe().record_round(binary_rate1=0.0, soft_rate1=0.2) == "promoted"

    def test_binary_zero_soft_low_removed(self):
        # binary=0 且 soft<0.15 → removed
        assert _recipe().record_round(binary_rate1=0.0, soft_rate1=0.1) == "removed"

    def test_rate2_does_not_affect_state(self):
        # Rate₂ 不再是状态机入参：binary 达到统一阈值即 validated。
        r = _recipe()
        assert r.record_round(binary_rate1=0.50, soft_rate1=0.0) == "validated"

    def test_promoted_rejudged_to_validated_on_activation(self):
        r = _recipe()
        r.state = "promoted"
        assert r.record_round(binary_rate1=0.3, soft_rate1=0.5) == "validated"


class TestTrueFailure:
    def test_policy_required_not_removed(self):
        # 纠正型规则即使 soft<0.15 也强制留存精炼（TRUE_FAILURE 通道）
        r = _recipe(policy_required=True)
        assert r.record_round(binary_rate1=0.0, soft_rate1=0.05) == "promoted"

    def test_is_true_failure_alarm(self):
        r = _recipe(policy_required=True)
        assert r.is_true_failure(0.2) is True    # <0.30 → 告警
        assert r.is_true_failure(0.5) is False
        assert _recipe().is_true_failure(0.0) is False  # 非 policy_required 不告警


class TestRelapse:
    def test_validated_relapses_after_three_below_010(self):
        r = _recipe()
        r.state = "validated"
        r.record_round(0.05)
        r.record_round(0.05)
        assert r.record_round(0.05) == "promoted"  # 连续3轮 binary<0.10

    def test_validated_survives_if_not_all_low(self):
        r = _recipe()
        r.state = "validated"
        r.record_round(0.05)
        r.record_round(0.5)   # 打断
        r.record_round(0.05)
        assert r.state == "validated"

    def test_010_boundary_not_relapse(self):
        r = _recipe()
        r.state = "validated"
        for _ in range(3):
            r.record_round(0.10)  # 恰好 0.10，不算 <0.10
        assert r.state == "validated"


class TestInjectableAndVersion:
    def test_injectable_states(self):
        r = _recipe()
        assert not r.is_injectable()  # deductive_draft 不注入
        for s in ("promoted", "validated", "pending_revalidation"):
            r.state = s
            assert r.is_injectable()
        r.state = "removed"
        assert not r.is_injectable()

    def test_version_change_demotes_validated(self):
        r = _recipe()
        r.state = "validated"
        r.record_round(0.5)
        r.on_version_change()
        assert r.state == "pending_revalidation" and r.rate1_rounds == []
        assert r.is_injectable()

    def test_advance_false_only_accumulates(self):
        r = _recipe()
        assert r.record_round(0.5, advance=False) == "deductive_draft"  # 冻结不迁移
        assert r.rate1_rounds == [0.5]


class TestFragmentStore:
    def test_ensure_coord_initialized(self):
        fs = FragmentStore()
        coord = ("阶段1", "navigate")
        r = fs.ensure_coord_initialized(coord)
        assert r.chunk is None and r.state == "deductive_draft"
        fs.ensure_coord_initialized(coord)
        assert len(fs.recipes_for_coord(coord)) == 1  # 幂等

    def test_add_chunk_replaces_placeholder(self):
        fs = FragmentStore()
        coord = ("阶段1", "navigate")
        fs.ensure_coord_initialized(coord)
        fs.add_chunk(coord, _chunk())
        recipes = fs.recipes_for_coord(coord)
        assert len(recipes) == 1 and recipes[0].chunk is not None

    def test_build_system_section_only_injectable(self):
        fs = FragmentStore()
        coord = ("阶段1", "navigate")
        r = fs.add_chunk(coord, _chunk())
        assert fs.build_system_section(coord) == ""
        r.state = "validated"
        assert fs.build_system_section(coord) == "注入文本"

    def test_coords_isolated(self):
        fs = FragmentStore()
        c1, c2 = ("阶段1", "navigate"), ("阶段2", "combat")
        fs.add_chunk(c1, Chunk("a", "t", "FIX-A")).state = "validated"
        fs.add_chunk(c2, Chunk("b", "t", "FIX-B")).state = "validated"
        assert fs.build_system_section(c1) == "FIX-A"
        assert fs.build_system_section(c2) == "FIX-B"

    def test_explicit_global_coord_is_added_without_duplicates(self):
        fs = FragmentStore()
        fs.add_chunk(("*", "default"), Chunk("global", "t", "GLOBAL")).state = "validated"
        fs.add_chunk(("general", "default"), Chunk("local", "t", "LOCAL")).state = "validated"

        assert fs.build_system_section(("general", "default")) == "LOCAL\nGLOBAL"
        assert fs.build_system_section(("coding", "default")) == "GLOBAL"

    def test_record_round_drives_state(self):
        fs = FragmentStore()
        coord = ("阶段1", "navigate")
        fs.add_chunk(coord, _chunk())
        assert fs.record_round(coord, "c1", binary_rate1=0.2) == "validated"

    def test_on_version_change_propagates(self):
        fs = FragmentStore()
        coord = ("阶段1", "navigate")
        r = fs.add_chunk(coord, _chunk())
        r.state = "validated"
        fs.on_version_change("0.2.0", "shadow")
        assert r.state == "pending_revalidation"
