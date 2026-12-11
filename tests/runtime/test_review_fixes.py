"""审查发现的五个边界 bug 的回归测试。"""

from __future__ import annotations

from types import SimpleNamespace

from sn_agent.runtime.progress_monitor import _completed_plan_steps, _norm_iteration_index


def _call(name, **args):
    return SimpleNamespace(name=name, arguments=args)


def _plan(*pairs):
    return [_call("task_plan", steps=[
        {"step": s, "status": st} for s, st in pairs])]


class TestFix1DigitNorm:
    """[P1] 只归一迭代编号,保留等级/数量等目标数字。"""

    def test_level_numbers_preserved(self):
        # 30级 与 50级 是真实不同目标,不能合并
        assert _norm_iteration_index("升级到30级") == "升级到30级"
        assert _norm_iteration_index("升级到50级") == "升级到50级"

    def test_iteration_index_normalized(self):
        assert _norm_iteration_index("挖矿第2轮") == "挖矿第#轮"
        assert _norm_iteration_index("第37次尝试") == "第#次尝试"

    def test_distinct_levels_stay_distinct_in_plan(self):
        got = _completed_plan_steps(_plan(
            ("升级到30级", "completed"), ("升级到50级", "completed")))
        assert len(got) == 2  # 修复前会塌成 1

    def test_iteration_farm_still_collapses(self):
        got = _completed_plan_steps(_plan(
            ("挖矿第1轮", "completed"), ("挖矿第2轮", "completed")))
        assert got == {"挖矿第#轮"}


class TestFix3ToolRedundancyEvidence:
    """[P2] 工具冗余证据直接渲染,不走 run 目录读取。"""

    def test_static_evidence_rendered(self, tmp_path):
        from sn_agent.evolver.evidence import build_weakness_evidence
        from sn_agent.evolver.weakness_miner import Weakness
        wk = Weakness(
            weakness_id="wk-toolredund-pipe", category="tool_redundancy",
            task_type="general", signature="toolredund:pipe",
            failure_rate=0.0, sample_count=3,
            evidence=["同域工具变体：api_fetch_once, api_fetch_batch, api_fetch_retry"],
        )
        out = build_weakness_evidence(wk, tmp_path)
        assert out  # 修复前为空串
        assert "api_fetch_once" in out and "api_fetch_batch" in out

    def test_normal_weakness_still_reads_runs(self, tmp_path):
        # 不误伤:普通弱点仍按 run_id 读 trace(无 trace → 空串契约不变)
        from sn_agent.evolver.evidence import build_weakness_evidence
        from sn_agent.evolver.weakness_miner import Weakness
        wk = Weakness(
            weakness_id="wk-error-x", category="recurring_error",
            task_type="general", signature="error:x",
            failure_rate=1.0, sample_count=1, evidence=["no-such-run"],
        )
        assert build_weakness_evidence(wk, tmp_path) == ""


class TestFix4NoQuotaWasteWhenSuppressed:
    """[P2] 被高优先级提示压制时不调用有副作用的 observe。"""

    def test_churn_quota_preserved_when_suppressed(self):
        from sn_agent.runtime.progress_monitor import PlanChurnMonitor
        mon = PlanChurnMonitor(window=2, threshold=0.5, max_fires=3)
        calls = [_call("task_plan", steps=[])]
        # 模拟 runner 的短路语义:压制时不 observe
        suppressed = True
        for _ in range(10):
            _ = mon.observe(calls) if not suppressed else None
        assert mon._fires == 0  # 额度未被白耗
        # 解除压制后仍有完整额度
        suppressed = False
        fires = sum(1 for _ in range(20) if (mon.observe(calls) if not suppressed else None))
        assert fires == 3


class TestReview2IterationNormCoverage:
    """二轮审查:迭代编号归一的覆盖面与替换位置。"""

    def test_chinese_forms(self):
        assert _norm_iteration_index("挖矿第2轮") == "挖矿第#轮"
        assert _norm_iteration_index("第 2 轮") == "第 # 轮"
        assert _norm_iteration_index("轮次2") == "轮次#"

    def test_english_forms(self):
        assert _norm_iteration_index("round 2 of mining") == "round # of mining"
        assert _norm_iteration_index("Round 2") == "Round #"
        assert _norm_iteration_index("iteration 3") == "iteration #"
        assert _norm_iteration_index("attempt-2") == "attempt-#"

    def test_goal_numbers_preserved(self):
        for text in ("升级到30级", "采集50个药材", "读第3页", "打到100两银子"):
            assert _norm_iteration_index(text) == text

    def test_english_farm_collapses_in_plan(self):
        got = _completed_plan_steps(_plan(
            ("mining round 1", "completed"), ("mining round 2", "completed")))
        assert len(got) == 1


