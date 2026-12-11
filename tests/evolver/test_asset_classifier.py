"""资产类型校正（进化⑤）：按生成出的内容修正归因，而非只信签名关键词。"""

from __future__ import annotations

from sn_agent.evolver.asset_classifier import classify_by_content, correct_asset_type


class TestClassifyByContent:
    def test_rule_phrasing_detected(self):
        content = "出现停滞时禁止继续微调重跑；必须先定位阻塞点，不得盲目重试"
        assert classify_by_content(content) == "prompt_rule"

    def test_flow_phrasing_detected(self):
        content = "会话复用流程：首先读取已有日志，然后复用产物，最后再沉淀脚本"
        assert classify_by_content(content) == "skill"

    def test_ordered_list_counts_as_flow(self):
        content = ("1. 先探测环境状态\n2. 建立持久会话\n"
                   "3. 批量下发指令\n4. 校验回显并记录")
        assert classify_by_content(content) == "skill"

    def test_mixed_signal_returns_none(self):
        """单一关键词不足以推翻归因——规则里出现「步骤」很常见。"""
        assert classify_by_content("按步骤执行时必须记录证据") is None

    def test_empty_content(self):
        assert classify_by_content("") is None
        assert classify_by_content("   ") is None


class TestCorrectAssetType:
    def test_skill_with_rule_content_corrected(self):
        content = "禁止连续重写计划；必须先执行最小动作，不得空转"
        asset, note = correct_asset_type("skill", content)
        assert asset == "prompt_rule" and "校正" in note

    def test_prompt_rule_with_flow_content_corrected(self):
        content = "标准流程：首先盘点已有资产，然后依次复用，最后沉淀入口"
        asset, note = correct_asset_type("prompt_rule", content)
        assert asset == "skill" and "校正" in note

    def test_matching_type_not_touched(self):
        asset, note = correct_asset_type("prompt_rule", "禁止越界；必须用相对路径")
        assert asset == "prompt_rule" and note == ""

    def test_tool_never_corrected(self):
        """tool/goal_policy 走不同落地机制，内容形态不足以推翻归因。"""
        content = "禁止…必须…（规则措辞但归因是 tool）"
        assert correct_asset_type("tool", content) == ("tool", "")
        assert correct_asset_type("goal_policy", content) == ("goal_policy", "")


class TestGeneratorIntegration:
    def test_generate_applies_correction(self):
        from sn_agent.evolver.attribution_engine import Attribution
        from sn_agent.evolver.patch_generator import generate

        attr = Attribution(
            weakness_id="wk-stall-x", asset_type="skill", asset_hint="general",
            confidence=0.7, rationale="签名命中 stall",
        )
        rule_text = "禁止继续同类重试；必须先读取日志定位阻塞点，不得盲目重跑"
        cands = generate([attr], content_fn=lambda a, e="": rule_text)
        assert len(cands) == 1
        cand = cands[0]
        assert cand.target_asset_type == "prompt_rule"   # 已校正
        assert cand.patch_kind == "add"                  # 随类型联动
        assert cand.applicability is not None            # prompt_rule 才有
        assert "校正" in cand.rationale                   # 决策可追溯

    def test_generate_keeps_flow_as_skill(self):
        from sn_agent.evolver.attribution_engine import Attribution
        from sn_agent.evolver.patch_generator import generate

        attr = Attribution(
            weakness_id="wk-stall-y", asset_type="skill", asset_hint="general",
            confidence=0.7, rationale="签名命中 stall",
        )
        flow = "1. 盘点已有脚本\n2. 复用可用产物\n3. 需要新逻辑时沉淀为工具"
        cand = generate([attr], content_fn=lambda a, e="": flow)[0]
        assert cand.target_asset_type == "skill"
        assert cand.applicability is None
