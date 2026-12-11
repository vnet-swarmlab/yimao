"""P3.6 fix_text 优化路径测试。"""

from sn_agent.evolver.fix_text_refiner import (
    MAX_CONSTRAINT_CHARS,
    append_output_constraint,
    is_rate2_false_positive,
    refine_for_rate1,
    should_optimize_rate2,
    should_refine_rate1,
)
from sn_agent.runtime.fragment_store import Chunk


class TestTriggers:
    def test_rate1_refine_on_promoted(self):
        assert should_refine_rate1("promoted") is True
        assert should_refine_rate1("validated") is False

    def test_rate2_optimize_trigger(self):
        # validated + binary>0 + rate2<0.4 + 激活≥5 → 触发
        assert should_optimize_rate2("validated", 0.3, 0.2, 6) is True

    def test_rate2_not_triggered_when_high_rate2(self):
        assert should_optimize_rate2("validated", 0.3, 0.9, 6) is False

    def test_rate2_not_triggered_when_few_samples(self):
        assert should_optimize_rate2("validated", 0.3, 0.1, 4) is False

    def test_rate2_not_triggered_when_not_validated(self):
        assert should_optimize_rate2("promoted", 0.3, 0.1, 10) is False


def _chunk():
    return Chunk("c1", "说明", "原始注入文本", keyword_anchors=["导航"])


class TestRate1Refine:
    def test_refiner_replaces_fix_text(self):
        out = refine_for_rate1(_chunk(), refiner=lambda c: "更清晰的表达")
        assert out.fix_text == "更清晰的表达"
        assert out.chunk_id == "c1"  # 其余字段不变

    def test_no_refiner_is_noop(self):
        c = _chunk()
        assert refine_for_rate1(c).fix_text == c.fix_text

    def test_does_not_mutate_original(self):
        c = _chunk()
        refine_for_rate1(c, refiner=lambda c: "变了")
        assert c.fix_text == "原始注入文本"


class TestRate2:
    def test_false_positive_detection(self):
        assert is_rate2_false_positive(_chunk(), alt_fields_filled=True) is True
        assert is_rate2_false_positive(_chunk(), alt_fields_filled=False) is False

    def test_append_constraint_truncated(self):
        long = "这是一句非常非常非常非常非常非常非常非常长的输出约束句子超过三十字了"
        out = append_output_constraint(_chunk(), long)
        appended = out.fix_text.split("\n")[-1]
        assert len(appended) <= MAX_CONSTRAINT_CHARS
        assert out.fix_text.startswith("原始注入文本")

    def test_append_empty_is_noop(self):
        c = _chunk()
        assert append_output_constraint(c, "   ").fix_text == c.fix_text
