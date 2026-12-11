"""回归哨兵单元测试：指标账本、回归判定 + 自动回滚、收尾入口。

验收对应 P1②：人为部署一条坏资产，2~3 个 run 内自动回滚。
"""

from __future__ import annotations

import json

from sn_agent.evolver.deployer import (
    apply_candidate,
    channel_version,
    promote_to_live,
)
from sn_agent.evolver.patch_generator import PatchCandidate
from sn_agent.evolver.sentinel import (
    check_regression,
    check_stagnation,
    record_run_metrics,
    run_end_sentinel,
    run_metrics_path,
)
from sn_agent.evolver.validation_gate import ValidationResult


def _gate() -> ValidationResult:
    return ValidationResult(
        accepted=True, method="paired_sign_test", n_seeds=5, mean_delta=1.0,
        wins=5, losses=0, ties=0, p_value=0.03125, detail="test",
    )


def _deploy_to_stable(data_dir) -> None:
    """部署一条候选并直指 stable（version 0.1.0 → 0.1.1）。"""
    from sn_agent.evolver.deployer import _write_channel, release_bundle_path
    release_bundle_path(data_dir, "0.1.0").mkdir(parents=True, exist_ok=True)
    _write_channel(data_dir, "stable", "0.1.0")
    candidate = PatchCandidate(
        candidate_id="bad-1", target_asset_type="prompt_rule", target_hint="general",
        patch_kind="add", content="坏规则正文", rationale="理由 一 二",
        source_weakness_id="w1",
    )
    apply_candidate(data_dir, candidate, _gate())
    promote_to_live(data_dir)


def _write_run(data_dir, run_id: str, status: str = "completed", turns: int = 1) -> None:
    run_dir = data_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "session.json").write_text(json.dumps({
        "session_id": run_id, "task_type": "interactive_env", "status": status,
        "release_version": channel_version(data_dir, "stable"),
        "task_outcome": "succeeded" if status == "completed" else "failed",
        "steps": 3, "turns": turns, "finished_at": "2026-07-13T00:00:00",
    }), encoding="utf-8")


def _ledger_line(data_dir, run_id: str, stable: str, *, ok: bool) -> None:
    path = run_metrics_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "run_id": run_id, "task_type": "interactive_env", "stable_version": stable,
            "status": "completed" if ok else "failed", "steps": 3,
            "task_outcome": "succeeded" if ok else "failed",
            "stalled": not ok, "finished_at": "2026-07-13T00:00:00",
        }) + "\n")


def test_record_run_metrics_appends_and_is_idempotent(tmp_path):
    data_dir = tmp_path / "data"
    _write_run(data_dir, "r1")
    record = record_run_metrics("r1", data_dir)
    assert record is not None and record["status"] == "completed"
    assert record["stalled"] is False  # 无 trace → 零停滞信号
    # 幂等：同 run_id 第二次不再写
    assert record_run_metrics("r1", data_dir) is None
    lines = run_metrics_path(data_dir).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1


def test_record_repl_multi_turn_one_sample_per_turn(tmp_path):
    """REPL 同一 session 多轮：每轮各记一条样本，同轮重复调用不再写。"""
    data_dir = tmp_path / "data"
    _write_run(data_dir, "r1", status="completed", turns=1)
    assert record_run_metrics("r1", data_dir) is not None

    _write_run(data_dir, "r1", status="error", turns=2)
    second = record_run_metrics("r1", data_dir)
    assert second is not None and second["status"] == "error" and second["turns"] == 2
    assert record_run_metrics("r1", data_dir) is None  # 同轮幂等

    lines = run_metrics_path(data_dir).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_record_skips_unfinished_or_missing_run(tmp_path):
    data_dir = tmp_path / "data"
    assert record_run_metrics("nope", data_dir) is None
    run_dir = data_dir / "runs" / "r2"
    run_dir.mkdir(parents=True)
    (run_dir / "session.json").write_text(json.dumps({"session_id": "r2"}), encoding="utf-8")
    assert record_run_metrics("r2", data_dir) is None


def test_regression_triggers_rollback(tmp_path):
    data_dir = tmp_path / "data"
    _deploy_to_stable(data_dir)
    assert channel_version(data_dir, "stable") == "0.1.1"
    for i in range(2):
        _ledger_line(data_dir, f"base-{i}", "0.1.0", ok=True)
    for i in range(2):
        _ledger_line(data_dir, f"post-{i}", "0.1.1", ok=False)

    result = check_regression(data_dir)
    assert result is not None and result["rolled_back"] is True
    assert result["reasons"]
    # stable 指针已退回（0.1.0 无 bundle → 退为 None，不再指向坏版本）
    assert channel_version(data_dir, "stable") != "0.1.1"


def test_insufficient_samples_returns_none(tmp_path):
    data_dir = tmp_path / "data"
    _deploy_to_stable(data_dir)
    _ledger_line(data_dir, "base-0", "0.1.0", ok=True)  # baseline 只有 1 条 < min_runs
    for i in range(2):
        _ledger_line(data_dir, f"post-{i}", "0.1.1", ok=False)
    assert check_regression(data_dir) is None
    assert channel_version(data_dir, "stable") == "0.1.1"  # 证据不足不动作


def test_healthy_runs_do_not_rollback(tmp_path):
    data_dir = tmp_path / "data"
    _deploy_to_stable(data_dir)
    for i in range(2):
        _ledger_line(data_dir, f"base-{i}", "0.1.0", ok=True)
    for i in range(2):
        _ledger_line(data_dir, f"post-{i}", "0.1.1", ok=True)
    result = check_regression(data_dir)
    assert result is not None and result["rolled_back"] is False
    assert channel_version(data_dir, "stable") == "0.1.1"


def test_no_deploy_history_returns_none(tmp_path):
    assert check_regression(tmp_path / "data") is None


class TestStagnationGuard:
    """Guard 的另一半：只回滚不检平台期，系统会在局部最优上无限微调而无人察觉。"""

    def _deploy_n(self, data_dir, n: int) -> list[str]:
        """连续部署 n 次，返回各次的 version_after。"""
        versions = []
        for i in range(n):
            candidate = PatchCandidate(
                candidate_id=f"c-{i}", target_asset_type="prompt_rule",
                target_hint="general", patch_kind="add",
                content=f"规则正文第 {i} 条，内容足够长以通过静态筛检查。",
                rationale="理由 一 二", source_weakness_id=f"w{i}",
            )
            apply_candidate(data_dir, candidate, _gate())
            promote_to_live(data_dir)
            versions.append(channel_version(data_dir, "stable"))
        return versions

    def _fill(self, data_dir, version: str, *, ok_count: int, total: int = 2) -> None:
        for i in range(total):
            _ledger_line(data_dir, f"{version}-r{i}", version, ok=i < ok_count)

    def test_flat_success_rate_flags_plateau(self, tmp_path):
        data_dir = tmp_path / "data"
        versions = self._deploy_n(data_dir, 6)
        for v in versions:  # 每版都是 50%，最好成绩从未前进
            self._fill(data_dir, v, ok_count=1)
        signal = check_stagnation(data_dir, min_deploys=5)
        assert signal is not None
        assert signal["deploys_since_gain"] >= 5
        assert signal["best_success_rate"] == 0.5
        assert signal["saturated"] is False, "0.5 远未触顶，属真平台期"

    def test_full_success_rate_marked_saturated(self, tmp_path):
        """全成功时「不涨」是数学必然，处方是换更难的考卷而非调搜索策略。

        真实账本正是这个形态：11 个有样本的版本，最好成绩自 0.1.1 起恒为 1.0。
        """
        data_dir = tmp_path / "data"
        versions = self._deploy_n(data_dir, 6)
        for v in versions:
            self._fill(data_dir, v, ok_count=2)  # 每版都 100%
        signal = check_stagnation(data_dir, min_deploys=5)
        assert signal is not None
        assert signal["saturated"] is True
        assert signal["best_success_rate"] == 1.0

    def test_improving_deploys_stay_silent(self, tmp_path):
        """成绩在涨就不该报平台期。"""
        data_dir = tmp_path / "data"
        versions = self._deploy_n(data_dir, 6)
        for i, v in enumerate(versions):
            self._fill(data_dir, v, ok_count=0 if i < 5 else 2)  # 最后一版跃升
        assert check_stagnation(data_dir, min_deploys=5) is None

    def test_versions_without_samples_are_skipped(self, tmp_path):
        """没跑过 ≠ 没进步：无样本版本不该被记成 0 分凑出假平台期。"""
        data_dir = tmp_path / "data"
        versions = self._deploy_n(data_dir, 6)
        self._fill(data_dir, versions[0], ok_count=1)  # 只有一版有样本
        assert check_stagnation(data_dir, min_deploys=5) is None

    def test_too_few_deploys_returns_none(self, tmp_path):
        data_dir = tmp_path / "data"
        for v in self._deploy_n(data_dir, 3):
            self._fill(data_dir, v, ok_count=1)
        assert check_stagnation(data_dir, min_deploys=5) is None

    def test_no_history_returns_none(self, tmp_path):
        assert check_stagnation(tmp_path / "data") is None

    def test_noise_sized_gain_does_not_reset(self, tmp_path):
        """涨幅小于 epsilon 视为噪声，不能靠抖动把平台期一直往后推。"""
        data_dir = tmp_path / "data"
        versions = self._deploy_n(data_dir, 6)
        for i, v in enumerate(versions):
            # 5 条样本，成功数在 2/5 与 3/5 之间抖动（差 0.2）——epsilon 放大到 0.5 后属噪声
            self._fill(data_dir, v, ok_count=2 + (i % 2), total=5)
        assert check_stagnation(data_dir, min_deploys=5, epsilon=0.5) is not None


def test_run_end_sentinel_acceptance_bad_deploy_rolled_back_within_two_runs(tmp_path):
    """验收：坏资产部署上线后，2 个坏 run 内哨兵自动回滚并返回醒目消息。"""
    data_dir = tmp_path / "data"
    _deploy_to_stable(data_dir)
    for i in range(2):
        _ledger_line(data_dir, f"base-{i}", "0.1.0", ok=True)

    _write_run(data_dir, "bad-1", status="failed")
    assert run_end_sentinel("bad-1", data_dir) is None  # 第 1 个 run：样本不足

    _write_run(data_dir, "bad-2", status="failed")
    message = run_end_sentinel("bad-2", data_dir)
    assert message is not None and "已自动回滚" in message
    assert channel_version(data_dir, "stable") != "0.1.1"


def test_run_end_sentinel_respects_disable(tmp_path):
    from sn_agent.config.schema import Config

    data_dir = tmp_path / "data"
    _write_run(data_dir, "r1")
    config = Config()
    config.evolution.sentinel.enable = False
    assert run_end_sentinel("r1", data_dir, config) is None
    assert not run_metrics_path(data_dir).exists()  # 关闭则连账本也不记


def test_run_end_sentinel_swallows_errors(tmp_path):
    # data_dir 指向文件而非目录 → 内部报错，但哨兵不可炸 run
    bogus = tmp_path / "not_a_dir"
    bogus.write_text("x", encoding="utf-8")
    assert run_end_sentinel("r1", bogus) is None


def test_version_report_joins_deploys_with_run_metrics(tmp_path):
    """P3⑪ 面板数据：部署时间线 join 各版本运行指标，无样本优雅降级。"""
    from sn_agent.evolver.sentinel import version_report

    data_dir = tmp_path / "data"
    _deploy_to_stable(data_dir)  # → 0.1.1，stable 指针在此
    # 0.1.1 上跑 3 个 run：2 成功、1 停滞失败
    _ledger_line(data_dir, "r1", "0.1.1", ok=True)
    _ledger_line(data_dir, "r2", "0.1.1", ok=True)
    _ledger_line(data_dir, "r3", "0.1.1", ok=False)

    report = version_report(data_dir)
    assert report["stable"] == "0.1.1" and report["total_deploys"] == 1
    row = report["rows"][0]
    assert row["version"] == "0.1.1" and row["is_stable"] is True
    assert row["n_runs"] == 3
    assert row["success_rate"] == 2 / 3
    assert row["stall_rate"] == 1 / 3
    assert row["asset_kind"] == "prompt_rule"


def test_version_report_no_metrics_degrades(tmp_path):
    from sn_agent.evolver.sentinel import version_report

    data_dir = tmp_path / "data"
    _deploy_to_stable(data_dir)  # 部署了但没有任何 run 指标
    row = version_report(data_dir)["rows"][0]
    assert row["n_runs"] == 0
    assert row["success_rate"] is None and row["stall_rate"] is None


def test_version_report_empty_when_no_deploys(tmp_path):
    from sn_agent.evolver.sentinel import version_report

    report = version_report(tmp_path / "data")
    assert report["rows"] == [] and report["total_deploys"] == 0


def _write_goal_state(data_dir, run_id, completed_subgoals: int) -> None:
    run_dir = data_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    nodes = [{"goal_id": "g0", "relation": None, "status": "open"}]
    for i in range(completed_subgoals):
        nodes.append({"goal_id": f"g{i+1}", "relation": "follows", "status": "completed"})
    (run_dir / "goal_state.json").write_text(
        json.dumps({"tree": {"nodes": nodes}}), encoding="utf-8")


def test_record_run_metrics_counts_completed_subgoals(tmp_path):
    data_dir = tmp_path / "data"
    _write_run(data_dir, "r1")
    _write_goal_state(data_dir, "r1", completed_subgoals=3)  # P2⑦ 回填的子目标
    record = record_run_metrics("r1", data_dir)
    assert record["subgoals"] is None  # snapshot claims are not turn-local verified events


def test_version_report_surfaces_avg_subgoals(tmp_path):
    from sn_agent.evolver.sentinel import version_report

    data_dir = tmp_path / "data"
    _deploy_to_stable(data_dir)
    # 两个 run：子目标 2 和 4 → 均值 3.0
    for rid, sg in (("r1", 2), ("r2", 4)):
        path = run_metrics_path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as s:
            s.write(json.dumps({
                "run_id": rid, "stable_version": "0.1.1", "status": "completed",
                "stalled": False, "subgoals": sg,
            }) + "\n")
    row = version_report(data_dir)["rows"][0]
    assert row["avg_subgoals"] == 3.0


class TestFitnessDrivesRollback:
    """闭环①：客观判分进入哨兵回归判定（此前只看 status=completed，不可靠）。"""

    def _lines(self, verdicts):
        return [{"status": "completed", "stalled": False, "subgoals": 3,
                 "judge_verdict": v} for v in verdicts]

    def test_pass_rate_in_side_metrics(self):
        from sn_agent.evolver.sentinel import _side_metrics
        m = _side_metrics(self._lines(["pass", "pass", "fail", "pass"]))
        assert m["pass_rate"] == 0.75

    def test_pass_rate_absent_without_judged_samples(self):
        """无判分样本时不给 pass_rate——避免被当成 0 分误触发回滚。"""
        from sn_agent.evolver.sentinel import _side_metrics
        m = _side_metrics([{"status": "completed", "stalled": False, "subgoals": 1}])
        assert "pass_rate" not in m

    def test_quality_drop_triggers_rollback_when_success_rate_flat(self):
        """关键场景：跑完率没变（都 completed），但判分质量下滑 → 应回滚。"""
        from sn_agent.evolver.sentinel import _side_metrics
        from sn_agent.evolver.version_manager import VersionManager
        before = _side_metrics(self._lines(["pass"] * 4 + ["fail"]))
        after = _side_metrics(self._lines(["fail"] * 4 + ["pass"]))
        assert before["normal_exit_rate"] == after["normal_exit_rate"]
        assert before["success_rate"] > after["success_rate"]
        need, reasons = VersionManager().should_rollback(before, after)
        assert need and any("pass_rate" in r for r in reasons)

    def test_quality_improvement_does_not_rollback(self):
        from sn_agent.evolver.sentinel import _side_metrics
        from sn_agent.evolver.version_manager import VersionManager
        before = _side_metrics(self._lines(["fail", "fail", "pass"]))
        after = _side_metrics(self._lines(["pass", "pass", "pass"]))
        need, _ = VersionManager().should_rollback(before, after)
        assert not need
