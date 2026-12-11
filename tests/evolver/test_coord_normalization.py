"""coord 兜底必须过 taxonomy 归一化。

target_hint 来自归因的 asset_hint,对错误型弱点就是错误签名本身。把它直接当
task_type 会造出永远匹配不上的 coord——规则等于投递到不存在的地址。
实证:23 条已部署规则里 8 条(35%)的 coord 是错误串,平均 Rate₁ 只有 3.3%。
"""

from __future__ import annotations

import pytest

from sn_agent.evolver.deployer import _recipe_coords
from sn_agent.evolver.patch_generator import PatchCandidate


def _cand(target_hint, applicability=None):
    return PatchCandidate(
        candidate_id="c1", target_asset_type="skill", target_hint=target_hint,
        patch_kind="modify", content="正文", rationale="因",
        source_weakness_id="wk", applicability=applicability,
    )


class TestFallbackNormalization:
    @pytest.mark.parametrize("hint", [
        "tool:write_stdin:process exited with code -9",
        "error:CancelledError: ",
        "interrupted",
        "",
        None,
    ])
    def test_non_taxonomy_hints_fall_back_to_general(self, hint):
        assert _recipe_coords(_cand(hint)) == [("general", "default")]

    @pytest.mark.parametrize("hint", ["interactive_env", "data_analysis", "automation"])
    def test_valid_task_types_preserved(self, hint):
        assert _recipe_coords(_cand(hint)) == [(hint, "default")]

    def test_error_signature_never_becomes_coord(self):
        """核心回归:错误串不能出现在 coord 里。"""
        coords = _recipe_coords(_cand("tool:write_stdin:process exited with code -9"))
        assert all("write_stdin" not in c[0] for c in coords)


class TestExplicitApplicabilityUnaffected:
    def test_declared_coords_used_as_is(self):
        """显式声明的 coords 不走兜底,原样使用。"""
        cand = _cand("whatever", applicability={
            "coords": [{"task_type": "interactive_env", "segment_type": "combat"}]})
        assert _recipe_coords(cand) == [("interactive_env", "combat")]

    def test_wildcard_coord_preserved(self):
        cand = _cand("whatever", applicability={"coords": [{"segment_type": "default"}]})
        assert _recipe_coords(cand) == [("*", "default")]

    def test_phase_coord_preserved(self):
        cand = _cand("x", applicability={"coords": [{"phase_id": "p1"}]})
        assert _recipe_coords(cand) == [("phase:p1", "default")]
