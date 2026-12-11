"""内容生成失败守卫：LLM 上游错误绝不被当补丁部署（真实事故修复）。

真实事故：evolve-cycle 跑时 LLM 上游报错，provider 以 finish_reason=error 返回、
content 是错误串，却被当 skill 内容部署到 stable（还覆盖了原本好的 skill）。
三层守卫：_complete 抛错 → generate 跳过该候选 → deployer 拒绝空内容。
"""

from __future__ import annotations

import types

import pytest

from sn_agent.evolver.attribution_engine import Attribution
from sn_agent.evolver.deployer import apply_candidate
from sn_agent.evolver.llm_backends import llm_generate_patch_content
from sn_agent.evolver.patch_generator import PatchCandidate, generate
from sn_agent.evolver.validation_gate import ValidationResult


class _ErrorProvider:
    async def chat_with_retry(self, **kwargs):
        return types.SimpleNamespace(
            content="Error: {'message': 'Upstream request failed', 'type': 'upstream_error'}",
            finish_reason="error",
        )


async def test_complete_raises_on_llm_error():
    """finish_reason=error → 抛出，绝不把错误串当内容返回。"""
    attr = Attribution("w1", "skill", "execution", 0.7, "白忙")
    with pytest.raises(RuntimeError, match="LLM 内容生成失败"):
        await llm_generate_patch_content(_ErrorProvider(), "m", attr)


def test_generate_skips_candidate_when_content_fn_raises():
    attr = Attribution("w1", "skill", "execution", 0.7, "白忙")

    def boom(_a, _e=""):
        raise RuntimeError("LLM 内容生成失败：upstream")

    assert generate([attr], content_fn=boom) == []  # 跳过，不产出垃圾候选


def test_generate_skips_when_generated_content_blank():
    attr = Attribution("w1", "skill", "execution", 0.7, "白忙")
    assert generate([attr], content_fn=lambda _a, _e="": "   ") == []


def test_generate_keeps_valid_content():
    attr = Attribution("w1", "skill", "execution", 0.7, "白忙")
    cands = generate([attr], content_fn=lambda _a, _e="": "先复用已有产物，别反复建脚本")
    assert len(cands) == 1 and cands[0].content_source == "generated"


def test_deployer_rejects_blank_content(tmp_path):
    """兜底：即便空内容候选流到部署，也拒发。"""
    cand = PatchCandidate("c1", "skill", "execution", "modify", "   ", "why", "w1",
                          content_source="generated")
    gate = ValidationResult(True, "m", 3, 0.2, 3, 0, 0, 0.01)
    with pytest.raises(ValueError, match="空内容"):
        apply_candidate(tmp_path, cand, gate)
