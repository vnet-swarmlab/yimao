"""P1.E4-E6 测试：patch_generator / validation_gate / version_manager。"""

import pytest

from sn_agent.evolver.attribution_engine import Attribution
from sn_agent.evolver.patch_generator import generate
from sn_agent.evolver.validation_gate import (
    run_composed_validation,
    run_paired_validation,
    validate,
)
from sn_agent.evolver.version_manager import Release, VersionManager


def _attr(wid, asset_type="prompt_rule"):
    return Attribution(wid, asset_type, "hint", 0.7, "because")


class TestPatchGenerator:
    def test_generates_one_candidate_per_attribution(self):
        cands = generate([_attr("w1"), _attr("w2", "tool")])
        assert len(cands) == 2
        assert cands[1].target_asset_type == "tool"
        assert cands[1].patch_kind == "modify"  # tool → modify
        assert cands[0].patch_kind == "add"     # prompt_rule → add
        assert cands[0].source_weakness_id == "w1"

    def test_custom_content_fn(self):
        cands = generate([_attr("w1")], content_fn=lambda a, ev="": "LLM 生成的规则")
        assert cands[0].content == "LLM 生成的规则"


class TestValidationGate:
    def test_clear_improvement_accepted(self):
        # candidate 在全部 seed 上都更好 → 接受
        base = [0.5] * 6
        cand = [0.7] * 6
        res = run_paired_validation(base, cand, min_effect=0.05, alpha=0.05)
        assert res.accepted is True
        assert res.wins == 6 and res.losses == 0

    def test_no_improvement_rejected(self):
        base = [0.6] * 6
        cand = [0.6] * 6  # 全平局
        res = run_paired_validation(base, cand)
        assert res.accepted is False
        assert res.ties == 6

    def test_mixed_but_insignificant_rejected(self):
        # 4 胜 2 负，p 值不够显著（单侧符号检验）
        base = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        cand = [0.6, 0.6, 0.6, 0.6, 0.4, 0.4]
        res = run_paired_validation(base, cand, alpha=0.05)
        assert res.wins == 4 and res.losses == 2
        assert res.accepted is False  # p≈0.34 > 0.05

    def test_effect_size_gate(self):
        # 全胜但提升极小，min_effect 卡掉
        base = [0.50] * 6
        cand = [0.501] * 6
        res = run_paired_validation(base, cand, min_effect=0.05)
        assert res.accepted is False

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            run_paired_validation([0.5], [0.6, 0.7])

    def test_validate_uses_score_fn(self):
        def score_fn(seed, with_candidate):
            return 0.8 if with_candidate else 0.5
        res = validate([1, 2, 3, 4, 5], score_fn, min_effect=0.1)
        assert res.accepted is True and res.n_seeds == 5

    def test_composed_validation_labels_method(self):
        res = run_composed_validation([0.5] * 5, [0.7] * 5, min_effect=0.05)
        assert res.method == "paired_sign_test_composed"


class TestVersionManager:
    def test_merge_bumps_patch(self):
        vm = VersionManager("0.1.0")
        assert vm.merge_and_rebaseline("c1") == "0.1.1"
        assert vm.merge_and_rebaseline("c2") == "0.1.2"
        assert vm.accepted == ["c1", "c2"]

    def test_compose_release_bumps_minor(self):
        vm = VersionManager("0.1.3")
        rel = vm.compose_release(["a", "b"])
        assert rel.version == "0.2.0"
        assert rel.candidate_ids == ["a", "b"]

    def test_deploy_triggers_c6_hook(self):
        events = []
        vm = VersionManager("0.1.0", on_version_change=lambda v, s: events.append((v, s)))
        rel = Release(version="0.2.0", base_version="0.1.0", candidate_ids=["a"])
        vm.deploy(rel, mode="shadow")
        assert events == [("0.2.0", "shadow")]
        assert vm.current_version == "0.2.0"

    def test_deploy_rejects_bad_stage(self):
        vm = VersionManager()
        with pytest.raises(ValueError):
            vm.deploy(Release("0.2.0", "0.1.0"), mode="prod")

    def test_bisect_finds_conflicting_candidate(self):
        vm = VersionManager()
        # 候选 "bad" 一旦进入前缀就使验证失败
        def validate_fn(subset):
            return "bad" not in subset
        conflict = vm.bisect_conflicts(["a", "b", "bad", "c"], validate_fn)
        assert conflict == "bad"

    def test_bisect_returns_none_when_all_pass(self):
        vm = VersionManager()
        assert vm.bisect_conflicts(["a", "b"], lambda s: True) is None

    def test_should_rollback_on_metric_regression(self):
        vm = VersionManager()
        before = {"success_rate": 0.8, "latency": 100, "verifier_fail_rate": 0.1}
        after = {"success_rate": 0.7, "latency": 130, "verifier_fail_rate": 0.2}
        rollback, reasons = vm.should_rollback(before, after)
        assert rollback is True
        assert any("success_rate" in r for r in reasons)
        assert len(reasons) == 3

    def test_no_rollback_on_improvement(self):
        vm = VersionManager()
        before = {"success_rate": 0.7, "cost_per_success": 1.0}
        after = {"success_rate": 0.8, "cost_per_success": 0.9}
        rollback, reasons = vm.should_rollback(before, after)
        assert rollback is False and reasons == []


def test_redeploy_after_rollback_skips_orphan_bundle(tmp_path):
    """rollback 只回退指针、保留旧 bundle 目录；重新部署跳到空闲版本，不撞 FileExistsError。"""
    from sn_agent.evolver import deployer
    from sn_agent.evolver.patch_generator import PatchCandidate
    from sn_agent.evolver.validation_gate import ValidationResult

    gate = ValidationResult(True, "m", 3, 0.2, 3, 0, 0, 0.01)

    def cand(cid):
        return PatchCandidate(cid, "skill", "interactive", "modify", f"内容-{cid}", "why", cid,
                              content_source="generated")

    r1 = deployer.apply_candidate(tmp_path, cand("c1"), gate)
    deployer.promote_to_live(tmp_path, r1.version)
    deployer.rollback(tmp_path)                          # 回退，但 r1 的 bundle 目录仍在
    r2 = deployer.apply_candidate(tmp_path, cand("c2"), gate)  # 不复用 r1 版本号
    assert r2.version != r1.version
    assert deployer.release_bundle_path(tmp_path, r2.version).exists()
