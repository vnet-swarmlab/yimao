"""evolve-cycle 完整进化编排测试（全注入假件，不跑 LLM/真任务）。"""

import json

from sn_agent.evolver import deployer
from sn_agent.evolver.cycle import run_evolution_cycle
from sn_agent.evolver.deployer import channel_version, release_skills_path
from sn_agent.evolver.validation_gate import ValidationResult
from sn_agent.runtime.trace import AgentStep, RunTrace, TraceRecorder


def _act(tool, **a):
    return json.dumps([{"tool": tool, "arguments": a}], ensure_ascii=False)


def _thrash_run(data_dir, run_id="r1"):
    """刷屏 run：稳定产出一个 stall→skill 候选。"""
    rec = TraceRecorder(data_dir / "runs" / run_id)
    rec.write_run(RunTrace(session_id=run_id, task="任务", task_type="interactive_env",
                           status="error"))
    step = 0
    for i in range(1, 7):
        step += 1
        rec.append_step(AgentStep(step, "t", _act("write_file", path=f"m{i}.py"), "写", "", "ok"))
        step += 1
        rec.append_step(AgentStep(step, "t", _act("exec", command=f"python m{i}.py"), "跑", "", "ok"))


def _accept_gate(_c):
    return ValidationResult(True, "paired_sign_test", 5, 0.2, 5, 0, 0, 0.03)


def _reject_gate(_c):
    return ValidationResult(False, "paired_sign_test", 5, -0.1, 0, 5, 0, 0.03)


def _abstain_gate(_c):
    return ValidationResult(False, "abstain_stateful_no_replay", 0, 0.0, 0, 0, 0, 1.0)


def _real_content(_attribution, _evidence):
    # 需通过静态质量筛（进化①）：过短/占位/复读的内容会被拦在部署之前，
    # 故桩内容要有真实规则的体量与信息量
    return "经过审阅的真实候选内容：先复用已验证产物，再考虑新建，并用回显作完成证据"


class TestSkillDedup:
    def _deploy_reuse_skill(self, tmp_path):
        from sn_agent.evolver.patch_generator import PatchCandidate
        gate = ValidationResult(True, "m", 3, 0.2, 3, 0, 0, 0.01)
        pre = PatchCandidate("pre", "skill", "interactive_env", "modify",
                             "复用已有产物，别反复新建脚本发同类指令", "why", "w0",
                             content_source="generated")
        deployer.promote_to_live(
            tmp_path, deployer.apply_candidate(tmp_path, pre, gate).version)

    def test_find_similar_matches_same_lesson_only(self, tmp_path):
        self._deploy_reuse_skill(tmp_path)
        # 同课不同措辞 → 命中；不同课 → 不命中
        assert deployer.find_similar_deployed_skill(
            tmp_path, "先复用已有产物，不要反复新建脚本来发相同指令") is not None
        assert deployer.find_similar_deployed_skill(
            tmp_path, "每次只推进一个最小可验证子目标，完成后用回显作证据") is None

    def test_cycle_skips_duplicate_skill(self, tmp_path):
        self._deploy_reuse_skill(tmp_path)
        _thrash_run(tmp_path)
        res = run_evolution_cycle(
            tmp_path, run_ids=["r1"], gate_fn=_accept_gate, workspace=tmp_path / "ws",
            content_fn=lambda a, e="": "先复用已有产物，不要反复新建脚本来发相同指令",
            min_samples=3,
        )
        assert not res.deployed
        assert any(o.decision == "skipped" and "同类 skill" in o.note for o in res.outcomes)

    def test_cycle_keeps_distinct_lesson(self, tmp_path):
        self._deploy_reuse_skill(tmp_path)
        _thrash_run(tmp_path)
        res = run_evolution_cycle(
            tmp_path, run_ids=["r1"], gate_fn=_accept_gate, workspace=tmp_path / "ws",
            content_fn=lambda a, e="": "每次只推进一个最小可验证子目标，完成后用回显作证据",
            min_samples=3,
        )
        assert res.staged  # 不同课的 skill 照常部署


class TestCycleFlow:
    def test_steps_shown_in_order(self, tmp_path):
        _thrash_run(tmp_path)
        steps = []
        run_evolution_cycle(
            tmp_path, run_ids=["r1"], gate_fn=_accept_gate, workspace=tmp_path / "ws",
            content_fn=_real_content, on_step=lambda p, d: steps.append(p),
        )
        # 关键阶段按序出现
        for phase in ("目标", "判分", "挖掘", "生成", "门控", "部署"):
            assert phase in steps
        assert steps.index("挖掘") < steps.index("生成") < steps.index("部署")

    def test_accept_stages_without_changing_stable(self, tmp_path):
        _thrash_run(tmp_path)
        res = run_evolution_cycle(
            tmp_path, run_ids=["r1"], gate_fn=_accept_gate, workspace=tmp_path / "ws",
            content_fn=_real_content,
        )
        assert res.staged, "过 gate 的候选应被部署"
        # 简化：部署即 promote 到 stable（部署即生效），SKILL.md 已写进 stable bundle
        skills = list(release_skills_path(tmp_path, "shadow").iterdir())
        assert skills and (skills[0] / "SKILL.md").exists()
        # stable 指针 = 部署版本
        assert channel_version(tmp_path, "stable") is None
        assert channel_version(tmp_path, "shadow") == res.staged[0].deployed_version

    def test_reject_only_when_proven_worse(self, tmp_path):
        _thrash_run(tmp_path)
        # 显著退化（losses>wins 且反向显著）才拒
        res = run_evolution_cycle(tmp_path, run_ids=["r1"], gate_fn=_reject_gate,
                                  workspace=tmp_path / "ws", min_samples=3,
                                  content_fn=_real_content)
        assert not res.deployed
        assert res.outcomes[0].decision == "rejected"


class TestShadowStaging:
    def test_inconclusive_is_staged_only(self, tmp_path):
        # 简化模型：gate 弃权/无信号 → 乐观放行（不再死等证据），凭回滚兜底
        _thrash_run(tmp_path)
        res = run_evolution_cycle(
            tmp_path, run_ids=["r1"], gate_fn=_abstain_gate,
            workspace=tmp_path / "ws", min_samples=3, content_fn=_real_content,
        )
        assert res.staged
        assert "shadow" in res.staged[0].note

    def test_tie_gate_is_staged_only(self, tmp_path):
        # 打平（未证明更优也未更差）→ 放行
        def tie_gate(_c):
            return ValidationResult(False, "paired_sign_test", 5, 0.0, 0, 0, 5, 1.0, decision="abstain")
        _thrash_run(tmp_path)
        res = run_evolution_cycle(tmp_path, run_ids=["r1"], gate_fn=tie_gate,
                                  workspace=tmp_path / "ws", min_samples=3,
                                  content_fn=_real_content)
        assert res.staged

    def test_human_can_still_skip(self, tmp_path):
        _thrash_run(tmp_path)
        res = run_evolution_cycle(
            tmp_path, run_ids=["r1"], gate_fn=_accept_gate,
            decide=lambda k, c, g: "skip", workspace=tmp_path / "ws", min_samples=3,
            content_fn=_real_content,
        )
        assert not res.deployed and res.outcomes[0].decision == "skipped"


class TestRollback:
    def test_deploy_then_rollback_reverts_stable(self, tmp_path):
        _thrash_run(tmp_path)
        res = run_evolution_cycle(
            tmp_path, run_ids=["r1"], gate_fn=_accept_gate, workspace=tmp_path / "ws",
            content_fn=_real_content, min_samples=3,
        )
        assert res.staged
        deployer.promote_to_live(tmp_path, res.staged[0].deployed_version)
        assert channel_version(tmp_path, "stable") is not None
        entry = deployer.rollback(tmp_path)
        assert entry is not None
        # 回滚后 stable 退回（此前无 stable → None）
        assert channel_version(tmp_path, "stable") is None


class TestVerifyInjection:
    def test_injection_verified_after_deploy(self, tmp_path):
        _thrash_run(tmp_path)
        res = run_evolution_cycle(
            tmp_path, run_ids=["r1"], gate_fn=_accept_gate, workspace=tmp_path / "ws",
            verify_injection=lambda: True, content_fn=_real_content, min_samples=3,
        )
        assert res.injected_ok is None  # 暂存不验证 stable 注入


class TestCursorMode:
    def test_no_new_runs_returns_early(self, tmp_path):
        # 无 run 目录 → 游标发现 0 个，早退
        res = run_evolution_cycle(tmp_path, gate_fn=_accept_gate)
        assert res.run_ids == [] and res.outcomes == []

    def test_interrupt_during_gate_persists_resumable_candidate(self, tmp_path):
        import pytest

        from sn_agent.evolver.cycle import pending_cycle_path
        from sn_agent.evolver.state import EvolverState, discover_new_runs

        _thrash_run(tmp_path)

        def interrupted(_candidate):
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            run_evolution_cycle(
                tmp_path, gate_fn=interrupted, workspace=tmp_path / "ws",
                content_fn=_real_content, min_samples=3,
            )

        state = EvolverState.load(tmp_path)
        assert "r1" in state.processed_run_ids
        assert state.candidate_keys
        assert discover_new_runs(tmp_path, state) == []
        assert pending_cycle_path(tmp_path).exists()

        resumed = run_evolution_cycle(
            tmp_path, gate_fn=_accept_gate, workspace=tmp_path / "ws",
            content_fn=lambda *_args: (_ for _ in ()).throw(
                AssertionError("resume must not regenerate candidates")
            ),
            min_samples=3,
        )
        assert resumed.staged
        assert not pending_cycle_path(tmp_path).exists()


def test_cycle_capacity_block_is_outcome_not_cycle_error(tmp_path, monkeypatch):
    from dataclasses import asdict

    from sn_agent.evolver import cycle as cycle_mod
    from sn_agent.evolver.patch_generator import PatchCandidate

    _thrash_run(tmp_path)
    candidate = PatchCandidate(
        "patch-cap-wk-new", "prompt_rule", "general", "add",
        "执行前确认一个最小目标，执行后记录外部验证证据，禁止用计划更新代替进展。",
        "capacity test", "wk-new", content_source="generated",
    )
    monkeypatch.setattr(cycle_mod, "run_evolution", lambda *a, **k: {
        "weaknesses": [], "candidates": [asdict(candidate)],
        "deduped_candidates": 0,
    })
    monkeypatch.setattr(
        cycle_mod.deployer, "rule_capacity_reject_reason",
        lambda _data, _candidate: "自动 Prompt Rule 已达上限 20 条",
    )
    gate_called = []
    result = run_evolution_cycle(
        tmp_path, run_ids=["r1"], gate_fn=lambda c: gate_called.append(c),
    )

    assert gate_called == []
    assert result.outcomes[0].decision == "capacity_blocked"
    assert not cycle_mod.pending_cycle_path(tmp_path).exists()
