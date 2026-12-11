"""Direction 2 · C1/C2：文本相似度 + LLM 后端。"""

import types

import pytest

from sn_agent.evolver.attribution_engine import Attribution
from sn_agent.evolver.graph_analyzer import StepSample, measure_rates
from sn_agent.evolver.llm_backends import llm_generate_patch_content, llm_refine_fix_text
from sn_agent.runtime.fragment_store import Chunk
from sn_agent.utils.text_similarity import token_cosine


class _FakeProvider:
    def __init__(self, content):
        self.content = content
        self.calls = []

    async def chat_with_retry(self, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(content=self.content)


class TestTokenCosine:
    def test_identical_high(self):
        assert token_cosine("先去铁匠铺打听", "先去铁匠铺打听") == pytest.approx(1.0)

    def test_disjoint_zero(self):
        assert token_cosine("hello world", "完全无关") == 0.0

    def test_empty_zero(self):
        assert token_cosine("", "x") == 0.0

    def test_partial_overlap(self):
        s = token_cosine("去铁匠铺打造武器", "铁匠铺 打造")
        assert 0.0 < s < 1.0


class TestRate1WithRealSimilarity:
    def test_similarity_signal_activates(self):
        chunk = Chunk("c", "t", "先去铁匠铺打听消息", keyword_anchors=[])  # 无 keyword
        # thought 与 fix_text 词汇高度重叠 → 余弦信号激活
        samples = [StepSample("我打算去铁匠铺打听")]
        rep = measure_rates(samples, chunk, similarity_fn=token_cosine, theta=0.3)
        assert rep.binary_rate1 == 1.0


class TestLLMBackends:
    async def test_generate_patch_content(self):
        provider = _FakeProvider("把导航规则前置到系统提示")
        attr = Attribution("w1", "prompt_rule", "navigate", 0.7, "导航常失败")
        content = await llm_generate_patch_content(provider, "m", attr)
        assert content == "把导航规则前置到系统提示"
        # rubric 里带上了资产类型
        assert "prompt_rule" in provider.calls[0]["messages"][0]["content"]

    async def test_refine_fix_text(self):
        provider = _FakeProvider("导航前务必先确认当前坐标")
        chunk = Chunk("c", "t", "原始表达", keyword_anchors=[])
        refined = await llm_refine_fix_text(provider, "m", chunk)
        assert refined == "导航前务必先确认当前坐标"

    async def test_refine_falls_back_on_empty(self):
        provider = _FakeProvider("   ")
        chunk = Chunk("c", "t", "原始表达")
        assert await llm_refine_fix_text(provider, "m", chunk) == "原始表达"
