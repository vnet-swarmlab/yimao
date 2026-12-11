"""方案C：统一注入通道——recipes 持久化 / deploy 写 Chunk / Coord 注入 / 度量淘汰。"""

import pytest

from sn_agent.evolver.deployer import (
    MAX_DEPLOYED_RULES,
    _extract_anchors,
    apply_candidate,
    deployed_rules_path,
    promote,
    recipes_store_path,
    rollback,
)
from sn_agent.evolver.patch_generator import PatchCandidate
from sn_agent.evolver.rule_metrics import (
    _strip_rule_section,
    measure_deployed_rules,
    rule_metrics_store_path,
)
from sn_agent.evolver.validation_gate import ValidationResult
from sn_agent.runtime.fragment_store import Chunk, FragmentStore
from sn_agent.runtime.trace import AgentStep, RunTrace, TraceRecorder


def _gate_ok():
    return ValidationResult(True, "m", 3, 0.2, 3, 0, 0, 0.01)


def _candidate(cid="c1", content="导航前先用地图确认当前位置，再选择方向。", hint="interactive_env"):
    return PatchCandidate(cid, "prompt_rule", hint, "add", content, "导航常迷路", "w1")


class TestFragmentStorePersistence:
    def test_save_load_roundtrip(self, tmp_path):
        store = FragmentStore()
        r = store.add_chunk(("阶段A", "default"), Chunk("c1", "t", "FIX", ["导航"]))
        r.state = "validated"
        r.rate1_rounds.append(0.4)
        path = tmp_path / "recipes.json"
        store.save(path)
        loaded = FragmentStore.load(path)
        lr = loaded.get_recipe(("阶段A", "default"), "c1")
        assert lr is not None and lr.state == "validated"
        assert lr.chunk.fix_text == "FIX" and lr.rate1_rounds == [0.4]

    def test_load_missing_returns_empty(self, tmp_path):
        assert FragmentStore.load(tmp_path / "nope.json").all_recipes() == []


class TestDeployWritesChunk:
    def test_apply_writes_coord_recipe(self, tmp_path):
        apply_candidate(tmp_path, _candidate(), _gate_ok())
        store = FragmentStore.load(recipes_store_path(tmp_path, "shadow"))
        recipe = store.get_recipe(("interactive_env", "default"), "c1")
        assert recipe is not None
        assert recipe.state == "validated"          # 过 gate 即 validated
        assert recipe.chunk.keyword_anchors          # anchors 已提取
        # 注入片段可构建
        assert "地图" in store.build_system_section(("interactive_env", "default"))

    def test_rollback_removes_recipe(self, tmp_path):
        apply_candidate(tmp_path, _candidate(), _gate_ok())
        rollback(tmp_path)
        store = FragmentStore.load(recipes_store_path(tmp_path, "shadow"))
        assert store.get_recipe(("interactive_env", "default"), "c1") is None

    def test_anchor_extraction(self):
        anchors = _extract_anchors("导航前确认位置，导航要看地图 map")
        assert "导航前" in anchors or "导航" in "".join(anchors)
        assert "map" in anchors

    def test_rule_cap_enforced(self, tmp_path):
        rules = "\n\n".join(f"## v{i} · patch-{i}\n内容" for i in range(MAX_DEPLOYED_RULES))
        p = deployed_rules_path(tmp_path)
        p.parent.mkdir(parents=True)
        p.write_text(rules, encoding="utf-8")
        with pytest.raises(ValueError, match="上限"):
            apply_candidate(tmp_path, _candidate("cX"), _gate_ok())
        bundles = tmp_path / "evolver" / "release_bundles"
        assert not bundles.exists() or not any(bundles.iterdir())

    def test_rule_cap_replaces_low_activation_rule(self, tmp_path):
        """满配额时用两轮低激活证据原子换出最弱自动规则。"""
        rules = []
        store = FragmentStore()
        for i in range(MAX_DEPLOYED_RULES):
            rule_id = f"patch-{i}"
            rules.append(f"## v{i} · {rule_id}\n独立规则正文 token{i}")
            recipe = store.add_chunk(
                ("general", "default"),
                Chunk(rule_id, f"原因{i}", f"独立规则正文 token{i}"),
            )
            recipe.state = "validated"
            recipe.rate1_rounds = [0.0, 0.0] if i == 0 else [0.5, 0.5]
        rules_path = deployed_rules_path(tmp_path)
        rules_path.parent.mkdir(parents=True)
        rules_path.write_text("\n\n".join(rules), encoding="utf-8")
        store.save(tmp_path / "evolver" / "recipes.json")
        metrics = tmp_path / "evolver" / "rule_metrics" / "legacy.json"
        store.save(metrics)
        from sn_agent.evolver.control_store import write_document
        write_document(tmp_path, "exposures:legacy:patch-0", ["r1:1", "r2:1"])

        apply_candidate(
            tmp_path,
            _candidate("candidate-new", "新规则：处理刚观测到的失败并验证结果。", "general"),
            _gate_ok(),
        )

        md = deployed_rules_path(tmp_path, "shadow").read_text(encoding="utf-8")
        assert md.count("## ") == MAX_DEPLOYED_RULES
        assert "· patch-0\n" not in md
        assert "candidate-new" in md
        deployed_store = FragmentStore.load(recipes_store_path(tmp_path, "shadow"))
        assert deployed_store.get_recipe(("general", "default"), "patch-0") is None
        assert deployed_store.get_recipe(("general", "default"), "candidate-new") is not None

        import json
        history = json.loads((tmp_path / "evolver" / "releases.json").read_text())["history"]
        assert history[-1]["capacity_replaced_rule"] == "patch-0"
        assert history[-1]["capacity_metrics_version"] == "legacy"

    def test_redeploy_same_candidate_replaces_section(self, tmp_path):
        """同 candidate_id 重复部署 = 更新规则内容，不追加重复段落。"""
        apply_candidate(tmp_path, _candidate("c1", content="旧规则：先看地图。"), _gate_ok())
        apply_candidate(tmp_path, _candidate("c1", content="新规则：先看地图再确认方向。"), _gate_ok())
        md = deployed_rules_path(tmp_path, "shadow").read_text(encoding="utf-8")
        assert md.count("· c1") == 1
        assert "新规则" in md and "旧规则" not in md

    def test_rule_cap_allows_redeploy_of_existing_candidate(self, tmp_path):
        """文件满 20 段但含同 id 旧段时，重部署该 id 先替换旧段，不撞上限。"""
        sections = [f"## v{i} · patch-dup\n内容" for i in range(6)]
        sections += [f"## v{i} · patch-{i}\n内容" for i in range(6, MAX_DEPLOYED_RULES)]
        p = deployed_rules_path(tmp_path)
        p.parent.mkdir(parents=True)
        p.write_text("\n\n".join(sections), encoding="utf-8")
        apply_candidate(tmp_path, _candidate("patch-dup"), _gate_ok())
        md = deployed_rules_path(tmp_path, "shadow").read_text(encoding="utf-8")
        assert md.count("· patch-dup") == 1
        assert md.count("## ") == MAX_DEPLOYED_RULES - 5


class TestRuleMetricsLifecycle:
    def test_strip_rule_section(self):
        md = "## 0.1.1 · c1\n<!-- x -->\n规则一\n\n## 0.1.2 · c2\n规则二\n"
        out = _strip_rule_section(md, "c1")
        assert "规则一" not in out and "规则二" in out

    def _run_with_reasoning(self, tmp_path, run_id, reasonings):
        rec = TraceRecorder(tmp_path / "runs" / run_id)
        from sn_agent.evolver.deployer import channel_version
        rec.write_run(RunTrace(session_id=run_id, release_version=channel_version(tmp_path, "stable")))  # 目录名与 session_id 一致才是合法 run 目录
        for i, r in enumerate(reasonings, 1):
            rec.append_step(AgentStep(i, "t", "act", r, "wm", "env", exposed_rule_ids=("hit", "miss")))

    def test_activated_rule_stays_removed_rule_purged(self, tmp_path):
        # 部署两条规则：一条与轨迹 thought 强相关，一条彻底无关
        apply_candidate(tmp_path, _candidate("hit", content="导航前先用地图确认位置"), _gate_ok())
        apply_candidate(tmp_path, _candidate("miss", content="quantum flux capacitor calibration"), _gate_ok())
        promote(tmp_path, "stable")
        # 真实生命周期：validated 退出走 relapse（连续3轮低激活→promoted），
        # 再一轮三路重判 soft<0.15 → removed。度量 4 轮走完全程。
        for index in range(4):
            run_id = f"r{index}"
            self._run_with_reasoning(
                tmp_path, run_id, ["我先用地图确认位置再导航", "继续导航"]
            )
            report = measure_deployed_rules(tmp_path, allow_transitions=True, allow_retirement=True, run_ids=[run_id])

        assert report.samples == 2
        assert report.measured["hit"]["state"] == "validated"  # 持续激活的规则不受影响
        assert report.measured["miss"]["state"] == "removed"
        assert "miss" in report.removed_chunk_ids
        assert report.staged_release_version is not None
        # stable 不可变；淘汰结果进入新的 shadow maintenance release
        stable_md = deployed_rules_path(tmp_path, "stable").read_text(encoding="utf-8")
        shadow_md = deployed_rules_path(tmp_path, "shadow").read_text(encoding="utf-8")
        assert "quantum flux" in stable_md
        assert "quantum flux" not in shadow_md and "地图确认" in shadow_md
        # 生命周期遥测按 stable 版本独立落盘
        store = FragmentStore.load(rule_metrics_store_path(tmp_path))
        assert store.get_recipe(("interactive_env", "default"), "miss").state == "removed"

    def test_reused_evidence_does_not_advance_lifecycle(self, tmp_path):
        apply_candidate(tmp_path, _candidate("miss", content="quantum flux capacitor"), _gate_ok())
        promote(tmp_path, "stable")
        self._run_with_reasoning(tmp_path, "r1", ["完全无关的任务轨迹"])

        first = measure_deployed_rules(tmp_path, allow_transitions=True, allow_retirement=True, run_ids=["r1"])
        second = measure_deployed_rules(tmp_path, allow_transitions=True, allow_retirement=True, run_ids=["r1"])

        assert first.evidence_reused is False
        assert second.evidence_reused is True
        store = FragmentStore.load(rule_metrics_store_path(tmp_path))
        recipe = store.get_recipe(("interactive_env", "default"), "miss")
        assert len(recipe.rate1_rounds) == 1

    def test_legacy_metrics_bootstrap_marks_default_snapshot_used(self, tmp_path):
        apply_candidate(tmp_path, _candidate("miss", content="quantum flux capacitor"), _gate_ok())
        promote(tmp_path, "stable")
        self._run_with_reasoning(tmp_path, "r1", ["完全无关的任务轨迹"])
        measure_deployed_rules(tmp_path, allow_transitions=True, allow_retirement=True, run_ids=["r1"])

        # 模拟升级前已有 metrics、尚无证据账本。
        ledger = tmp_path / "evolver" / "rule_metrics" / "0.1.1.evidence.json"
        ledger.unlink()
        before = FragmentStore.load(rule_metrics_store_path(tmp_path))
        before_rounds = len(before.get_recipe(
            ("interactive_env", "default"), "miss"
        ).rate1_rounds)

        report = measure_deployed_rules(tmp_path, allow_transitions=True, allow_retirement=True)
        after = FragmentStore.load(rule_metrics_store_path(tmp_path))
        assert report.evidence_reused is True
        assert len(after.get_recipe(
            ("interactive_env", "default"), "miss"
        ).rate1_rounds) == before_rounds

    def test_no_samples_no_transitions(self, tmp_path):
        apply_candidate(tmp_path, _candidate(), _gate_ok())
        promote(tmp_path, "stable")
        report = measure_deployed_rules(tmp_path, allow_transitions=True, allow_retirement=True)
        assert report.samples == 0 and report.measured == {}
        store = FragmentStore.load(recipes_store_path(tmp_path, "shadow"))
        assert store.get_recipe(("interactive_env", "default"), "c1").state == "validated"


class TestRunTimeInjection:
    def test_state_view_injects_deployed_coord_rules(self, tmp_path):
        # v3: deployed rules for (task_type, "default") enter the state view's 适用经验 section.
        from sn_agent.eval.taxonomy import classify
        from sn_agent.runtime.ledger.render import GoalView, ViewLimits, render_state_view
        from sn_agent.runtime.ledger.store import empty_state

        task_text = "去游戏里打怪升级"
        task_type = classify(task_text)  # interactive_env
        apply_candidate(tmp_path, _candidate(hint=task_type), _gate_ok())

        store = FragmentStore.load(recipes_store_path(tmp_path, "shadow"))
        experience = store.build_system_section((task_type, "default"))
        view = render_state_view(empty_state(), GoalView(), step=1, limits=ViewLimits(),
                                 max_tokens=4_000, experience=experience)
        assert "适用经验（参考）" in view and "地图" in view
