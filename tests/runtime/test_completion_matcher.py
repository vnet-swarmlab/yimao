"""P1.G2 证据化完成判定测试。"""

from sn_agent.runtime.completion_matcher import (
    CompletionCondition,
    Observation,
    check,
)


class TestEvidenceDiscipline:
    def test_empty_condition_never_completes(self):
        # 底线2：无结构化条件 → 无证据不算完成
        ev = check(CompletionCondition(), Observation(text="看起来做完了"))
        assert ev.matched is False
        assert "无证据" in ev.summary()


class TestKeywords:
    def test_all_keywords_required(self):
        cond = CompletionCondition(all_keywords=["铜钥匙", "背包"])
        assert check(cond, Observation(text="背包出现【铜钥匙】")).matched is True
        ev = check(cond, Observation(text="背包空空如也"))
        assert ev.matched is False and "缺少必需关键词" in ev.summary()

    def test_any_keywords(self):
        cond = CompletionCondition(any_keywords=["胜利", "获胜", "赢了"])
        assert check(cond, Observation(text="你赢了！")).matched is True
        assert check(cond, Observation(text="平局")).matched is False

    def test_forbidden_keyword_fails_even_if_positive_matches(self):
        cond = CompletionCondition(
            all_keywords=["到达"], forbidden_keywords=["失败", "死亡"],
        )
        assert check(cond, Observation(text="你到达了终点")).matched is True
        ev = check(cond, Observation(text="你到达时不幸死亡"))
        assert ev.matched is False and "禁止关键词" in ev.summary()


class TestSourceAndCommand:
    def test_source_must_match(self):
        cond = CompletionCondition(any_keywords=["ok"], source="game")
        assert check(cond, Observation(text="ok", source="game")).matched is True
        ev = check(cond, Observation(text="ok", source="user"))
        assert ev.matched is False and "来源不匹配" in ev.summary()

    def test_command_context_substring(self):
        cond = CompletionCondition(any_keywords=["成交"], command_context="buy")
        assert check(cond, Observation(text="成交", command="buy sword")).matched is True
        ev = check(cond, Observation(text="成交", command="look"))
        assert ev.matched is False and "命令上下文不匹配" in ev.summary()


class TestReasonsAreTraceable:
    def test_matched_reasons_list_concrete_evidence(self):
        cond = CompletionCondition(
            all_keywords=["铜钥匙"], source="game", command_context="open",
        )
        ev = check(cond, Observation(text="获得铜钥匙", source="game", command="open box"))
        assert ev.matched is True
        joined = ev.summary()
        assert "铜钥匙" in joined and "game" in joined and "open" in joined
