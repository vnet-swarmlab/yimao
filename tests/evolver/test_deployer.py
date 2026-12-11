"""deployer 单元测试：skill/prompt_rule 分流落地、rollback、promote 晋级。

recheck 的端到端行为在 tests/integration/test_deploy_loop.py 覆盖（需真跑 gate）。
"""

from __future__ import annotations

import json

from sn_agent.evolver.deployer import (
    apply_candidate,
    channel_pointer_path,
    deployed_rules_path,
    promote,
    recipes_store_path,
    release_bundle_path,
    release_skills_path,
    releases_path,
    rollback,
    rule_applicability_path,
)
from sn_agent.evolver.patch_generator import PatchCandidate
from sn_agent.evolver.validation_gate import ValidationResult
from sn_agent.runtime.fragment_store import FragmentStore


def _gate() -> ValidationResult:
    return ValidationResult(
        accepted=True, method="paired_sign_test", n_seeds=5, mean_delta=1.0,
        wins=5, losses=0, ties=0, p_value=0.03125, detail="test",
    )


def _candidate(asset: str, cid: str = "c1") -> PatchCandidate:
    return PatchCandidate(
        candidate_id=cid, target_asset_type=asset, target_hint="general",
        patch_kind="add", content=f"{asset} 正文", rationale="理由 一 二",
        source_weakness_id="w1",
    )


def test_apply_skill_writes_skill_md_and_rollback_removes(tmp_path):
    data_dir = tmp_path / "data"
    workspace = tmp_path / "ws"
    rel = apply_candidate(data_dir, _candidate("skill", "s1"), _gate(), workspace=workspace)

    skill_md = release_skills_path(data_dir, "shadow") / "evolved-s1" / "SKILL.md"
    assert skill_md.exists()
    text = skill_md.read_text(encoding="utf-8")
    assert "always: true" not in text and "skill 正文" in text
    assert rel.version == "0.1.1" and rel.stage == "shadow"
    # skill 走 SKILL.md，不落 deployed_rules.md
    assert not deployed_rules_path(data_dir).exists()

    bundle = release_bundle_path(data_dir, rel.version)
    entry = rollback(data_dir)
    assert entry["candidate_id"] == "s1"
    assert bundle.exists() and skill_md.exists()  # immutable audit artifact
    assert json.loads(channel_pointer_path(data_dir, "shadow").read_text())["version"] is None


def test_apply_skill_without_workspace_uses_release_bundle(tmp_path):
    data_dir = tmp_path / "data"
    apply_candidate(data_dir, _candidate("skill"), _gate())
    assert release_skills_path(data_dir, "shadow") is not None


def test_skill_dir_slugified_for_dirty_candidate_id(tmp_path):
    # 真实 stall 候选 id 含 / : & 空格（来自动作签名里的绝对路径）——目录名须净化
    dirty = "patch-0-wk-stall-general-exec:cd /Users/x/scripts && python# remote-service"
    data_dir = tmp_path / "data"
    workspace = tmp_path / "ws"
    rel = apply_candidate(data_dir, _candidate("skill", dirty), _gate(), workspace=workspace)
    skill_dirs = list(release_skills_path(data_dir, "shadow").iterdir())
    assert len(skill_dirs) == 1
    name = skill_dirs[0].name
    # 目录名安全：只含字母数字下划线连字符，无路径分隔符
    assert "/" not in name and ":" not in name and " " not in name
    assert (skill_dirs[0] / "SKILL.md").exists()
    assert rel.version == "0.1.1"
    # 回滚只切指针，审计 bundle 保留
    rollback(data_dir)
    assert skill_dirs[0].exists()


def test_apply_prompt_rule_writes_rules_file(tmp_path):
    data_dir = tmp_path / "data"
    apply_candidate(data_dir, _candidate("prompt_rule", "r1"), _gate())

    rules = deployed_rules_path(data_dir, "shadow")
    assert rules.exists() and "prompt_rule 正文" in rules.read_text(encoding="utf-8")
    applicability = json.loads(
        rule_applicability_path(data_dir, "shadow").read_text(encoding="utf-8")
    )
    assert applicability["rules"][0]["rule_id"] == "r1"
    assert applicability["rules"][0]["coords"] == [
        {
            "task_type": "general",
            "phase_id": None,
            "focus_id": None,
            "segment_type": "default",
            "situation": None,
        }
    ]
    rollback(data_dir)
    assert rules.exists()


def test_explicit_candidate_applicability_is_persisted(tmp_path):
    data_dir = tmp_path / "data"
    candidate = _candidate("prompt_rule", "r-explicit")
    candidate.applicability = {
        "eligibility_class": "conditional",
        "coords": [{"task_type": "interactive_env"}],
        "scope": "task_epoch",
        "trigger": {
            "field": "failure_streak",
            "op": "gte",
            "value": 2,
        },
        "source": "test",
    }

    apply_candidate(data_dir, candidate, _gate())

    applicability = json.loads(
        rule_applicability_path(data_dir, "shadow").read_text(encoding="utf-8")
    )
    rule = applicability["rules"][0]
    assert rule["rule_id"] == "r-explicit"
    assert rule["eligibility_class"] == "conditional"
    assert rule["trigger"]["field"] == "failure_streak"
    store = FragmentStore.load(recipes_store_path(data_dir, "shadow"))
    assert store.get_recipe(("interactive_env", "default"), "r-explicit") is not None
    assert store.get_recipe(("general", "default"), "r-explicit") is None


def test_promote_advances_stage_and_fires_c6(tmp_path):
    data_dir = tmp_path / "data"
    apply_candidate(data_dir, _candidate("prompt_rule", "r1"), _gate())

    events: list[tuple[str, str]] = []
    rel = promote(data_dir, "canary", on_version_change=lambda v, s: events.append((v, s)))
    assert rel is not None and rel.stage == "canary"
    assert events and events[-1][1] == "canary"

    # 落盘可见最新 deployment 已到 canary
    data = json.loads(releases_path(data_dir).read_text(encoding="utf-8"))
    assert data["version_manager"]["deployments"][-1]["stage"] == "canary"

    rel2 = promote(data_dir, "stable")
    assert rel2 is not None and rel2.stage == "stable"
    stable = json.loads(channel_pointer_path(data_dir, "stable").read_text())
    assert stable["version"] == rel2.version


def test_promote_without_deploy_returns_none(tmp_path):
    assert promote(tmp_path / "data", "canary") is None


class TestWeaknessDedup:
    """P1-2 同弱点归并：跨批次同弱点候选替换旧段落，不再挤占配额。"""

    _RULES = (
        "## 0.1.55 · patch-6-wk-error-tool:write_stdin:process exited with code -9\n"
        "旧规则A\n\n"
        "## 0.1.66 · patch-5-wk-error-tool:write_stdin:process exited with code -9\n"
        "旧规则B\n\n"
        "## 0.1.67 · patch-0-wk-tasktype-general\n"
        "别的弱点规则\n\n"
        "## 0.1.2 · manual-stateful-session-reuse\n"
        "人工规则\n"
    )

    def test_weakness_key_extraction(self):
        from sn_agent.evolver.deployer import _weakness_key
        assert _weakness_key(
            "patch-6-wk-error-tool:write_stdin:process exited with code -9"
        ) == "wk-error-tool:write_stdin:process exited with code -9"
        assert _weakness_key("manual-stateful-session-reuse") is None

    def test_same_weakness_sections_merged(self):
        from sn_agent.evolver.deployer import (
            _strip_same_weakness_sections,
            _weakness_key,
        )
        wk = _weakness_key("patch-9-wk-error-tool:write_stdin:process exited with code -9")
        out = _strip_same_weakness_sections(self._RULES, wk)
        # 同弱点两条(patch-6/patch-5)全删；别的弱点与人工规则保留
        assert "旧规则A" not in out and "旧规则B" not in out
        assert "别的弱点规则" in out and "人工规则" in out

    def test_different_weakness_untouched(self):
        from sn_agent.evolver.deployer import _strip_same_weakness_sections
        out = _strip_same_weakness_sections(self._RULES, "wk-error-interrupted")
        assert out == self._RULES  # 无同弱点段 → 原样


class TestWeaknessDedupChannels:
    """P1-2 补全:skill 目录与 recipes 注入通道的同弱点收敛。"""

    def test_same_weakness_slug_with_truncation(self):
        from sn_agent.evolver.deployer import _same_weakness_slug
        # 真实截断样本:patch 序号不同导致尾缀截断点错位
        assert _same_weakness_slug(
            "patch-3-wk-error-stall-repeated_action-exec-pyth",
            "patch-11-wk-error-stall-repeated_action-exec-py",
        )
        assert not _same_weakness_slug(
            "patch-3-wk-error-stall-repeated_action-exec-pyth",
            "patch-3-wk-growth-stall-general",
        )
        assert not _same_weakness_slug("manual-stateful", "patch-3-wk-x")

    def test_superseded_chunks_removed(self):
        from sn_agent.evolver.deployer import (
            _remove_superseded_weakness_chunks,
            _weakness_key,
        )
        from sn_agent.runtime.fragment_store import Chunk, FragmentStore
        store = FragmentStore()
        old_id = "patch-5-wk-error-tool:write_stdin:process exited with code -9"
        new_id = "patch-9-wk-error-tool:write_stdin:process exited with code -9"
        other = "patch-0-wk-tasktype-general"
        for cid in (old_id, other):
            store.add_chunk(("interactive_env", "default"),
                            Chunk(chunk_id=cid, text="r", fix_text="f"))
        _remove_superseded_weakness_chunks(store, _weakness_key(new_id), new_id)
        ids = [r.chunk.chunk_id for r in store.all_recipes() if r.chunk]
        assert old_id not in ids and other in ids


class TestSemanticMerge:
    """欠账2:不同弱点 id 但语义重复的规则合并(阈值 0.65 实测标定)。"""

    _MD = (
        "## 0.1.14 · patch-1-wk-error-error:CancelledError: \n"
        "<!-- 归因：xxx -->\n"
        "交互式环境必须先建立持久会话，用 write_stdin 续写，整个任务复用该会话；"
        "禁止每次调用都重建连接，沉淀脚本必须支持批量执行多条指令。\n\n"
        "## 0.1.67 · patch-0-wk-tasktype-general\n"
        "计划要小步推进，每个子目标可在几步内完成并验证。\n\n"
        "## 0.1.2 · manual-stateful-session-reuse\n"
        "交互式环境必须先建立持久会话，用 write_stdin 续写，整个任务复用该会话；"
        "禁止每次调用都重建连接，沉淀脚本必须支持批量执行多条指令。\n"
    )

    def test_semantic_duplicate_removed_manual_protected(self):
        from sn_agent.evolver.deployer import _strip_semantic_duplicates
        # 新规则与 0.1.14 和 manual 段几乎同文——只删自动段,人工段保护
        new = ("交互式环境必须先建立持久会话，用 write_stdin 续写并复用会话；"
               "禁止每次调用重建连接，脚本要支持批量执行多条指令。")
        out, removed = _strip_semantic_duplicates(self._MD, new)
        assert removed == ["patch-1-wk-error-error:CancelledError:"]
        assert "manual-stateful-session-reuse" in out   # 人工规则保留
        assert "patch-0-wk-tasktype-general" in out     # 不相似段保留

    def test_dissimilar_content_untouched(self):
        from sn_agent.evolver.deployer import _strip_semantic_duplicates
        out, removed = _strip_semantic_duplicates(
            self._MD, "遇到网关限速时应指数退避重试，最多三次。")
        assert removed == [] and out == self._MD


class TestManualRuleCapExemption:
    """配额只数自动规则:manual-* 人工授权入库,不占也不受 20 条上限。"""

    def _gate(self):
        from sn_agent.evolver.validation_gate import ValidationResult
        return ValidationResult(accepted=True, method="manual", n_seeds=0,
                                mean_delta=0.0, wins=0, losses=0, ties=0,
                                p_value=1.0, detail="人工授权")

    def _candidate(self, cid):
        from sn_agent.evolver.patch_generator import PatchCandidate
        return PatchCandidate(
            candidate_id=cid, target_asset_type="prompt_rule",
            target_hint="interactive_env", patch_kind="add",
            content="规则内容:按维度轮换投资,评估机会成本。",
            rationale="r", source_weakness_id="w")

    def test_manual_rule_bypasses_cap(self, tmp_path):
        from sn_agent.evolver.deployer import MAX_DEPLOYED_RULES, apply_candidate
        # 先部署一条 manual 建立 bundle,再灌满 20 条自动规则
        apply_candidate(tmp_path, self._candidate("manual-seed"), self._gate())
        from sn_agent.evolver.deployer import resolve_release_bundle
        bundle = resolve_release_bundle(tmp_path, "shadow")
        rules = bundle / "deployed_rules.md"
        text = rules.read_text(encoding="utf-8")
        text += "".join(f"\n## v{i} · patch-{i}-wk-x{i}\n自动规则{i}\n"
                        for i in range(MAX_DEPLOYED_RULES))
        rules.write_text(text, encoding="utf-8")
        # 自动候选被拦
        import pytest
        with pytest.raises(ValueError, match="已达上限"):
            apply_candidate(tmp_path, self._candidate("patch-9-wk-new"), self._gate())
        # manual 候选照常入库
        rel = apply_candidate(tmp_path, self._candidate("manual-extra"), self._gate())
        assert rel is not None
        new_bundle = resolve_release_bundle(tmp_path, "shadow")
        assert "manual-extra" in (new_bundle / "deployed_rules.md").read_text(encoding="utf-8")


class TestRuleIdExtraction:
    """配额只数自动规则：早前否定预查 `·\\s*(?!manual)` 因 \\s* 回溯到零宽而失效。"""

    _MD = (
        "## 0.1.2 · manual-stateful-session-reuse\n人工规则A\n\n"
        "## 0.1.5 · manual-script-sedimentation\n人工规则B\n\n"
        "## 0.1.14 · patch-1-wk-error-x\n自动规则A\n\n"
        "## 0.1.66 · patch-5-wk-error-tool:write_stdin:code -9\n自动规则B\n"
    )

    def test_extracts_ids_and_separates_manual(self):
        from sn_agent.evolver.deployer import _RULE_ID_RE
        ids = _RULE_ID_RE.findall(self._MD)
        assert len(ids) == 4
        auto = [i for i in ids if not i.startswith("manual")]
        assert len(auto) == 2  # 人工不计入配额（旧正则会误数成 4）
        assert "patch-5-wk-error-tool:write_stdin:code -9" in auto

    def test_manual_deploys_when_auto_at_cap(self, tmp_path):
        """自动满配额时：自动候选被拦，人工候选仍可入库。"""
        import pytest

        from sn_agent.evolver.deployer import (
            MAX_DEPLOYED_RULES,
            apply_candidate,
            resolve_release_bundle,
        )
        from sn_agent.evolver.patch_generator import PatchCandidate
        from sn_agent.evolver.validation_gate import ValidationResult

        def cand(cid):
            return PatchCandidate(
                candidate_id=cid, target_asset_type="prompt_rule",
                target_hint="general", patch_kind="add",
                content=f"规则内容 {cid}", rationale="r", source_weakness_id="w")

        gate = ValidationResult(accepted=True, method="manual", n_seeds=0,
                                mean_delta=0.0, wins=0, losses=0, ties=0,
                                p_value=1.0, detail="d")
        apply_candidate(tmp_path, cand("manual-seed"), gate)
        rules = resolve_release_bundle(tmp_path, "shadow") / "deployed_rules.md"
        # 灌满自动配额 + 若干人工规则
        text = rules.read_text(encoding="utf-8")
        text += "".join(f"\n## v{i} · patch-{i}-wk-x{i}\n自动{i}\n"
                        for i in range(MAX_DEPLOYED_RULES))
        text += "\n## v99 · manual-extra-a\n人工额外\n"
        rules.write_text(text, encoding="utf-8")

        with pytest.raises(ValueError, match="已达上限"):
            apply_candidate(tmp_path, cand("patch-999-wk-new"), gate)
        rel = apply_candidate(tmp_path, cand("manual-another"), gate)
        assert rel is not None


class TestTruncatedWeaknessKeyMerge:
    """进化④：上游截断导致同弱点归并失效（实证：stable 里堆了 5 条 code -9 规则）。"""

    def test_truncated_key_treated_as_same_weakness(self):
        from sn_agent.evolver.deployer import _same_weakness_key
        full = "wk-error-tool:write_stdin:process exited with code -9"
        cut = "wk-error-tool:write_stdin:process exited with code -"
        assert _same_weakness_key(full, cut)
        assert _same_weakness_key(cut, full)

    def test_short_keys_not_merged_by_prefix(self):
        """短前缀不判同——否则 wk-error 会把所有 error 类弱点合成一条。"""
        from sn_agent.evolver.deployer import _same_weakness_key
        assert not _same_weakness_key("wk-error", "wk-error-tool:exec:xxx")

    def test_different_weaknesses_not_merged(self):
        from sn_agent.evolver.deployer import _same_weakness_key
        assert not _same_weakness_key(
            "wk-error-tool:write_stdin:code -9", "wk-tasktype-general")

    def test_strips_all_truncated_variants(self):
        from sn_agent.evolver.deployer import _strip_same_weakness_sections
        md = (
            "## 0.1.55 · patch-6-wk-error-tool:write_stdin:process exited with code -9\n"
            "旧规则A\n\n"
            "## 0.1.66 · patch-5-wk-error-tool:write_stdin:process exited with code -\n"
            "旧规则B（键被截断一位）\n\n"
            "## 0.1.67 · patch-0-wk-tasktype-general\n别的弱点\n\n"
            "## 0.1.2 · manual-stateful-session-reuse\n人工规则\n"
        )
        out = _strip_same_weakness_sections(
            md, "wk-error-tool:write_stdin:process exited with code -9")
        assert "旧规则A" not in out and "旧规则B" not in out
        assert "别的弱点" in out and "人工规则" in out
