"""客观指标驱动的停滞熔断。"""

from __future__ import annotations

import pytest

from sn_agent.runtime.progress_monitor import (
    MilestoneStagnationMonitor,
    named_metric_extractor,
    scoped_progress_source_filter,
    structured_progress_extractor,
)


class TestNamedMetricExtractor:
    def test_reads_named_value_from_text(self):
        e = named_metric_extractor(("积分",))
        assert e("  累计积分：    79096\t\t  任务计数：        1") == 79096.0

    def test_suffix_match(self):
        """环境常给标签加限定前缀,要求全等会漏掉绝大多数读数。"""
        e = named_metric_extractor(("积分",))
        assert e("累计积分： 100") == 100.0
        assert e("积分： 100") == 100.0

    def test_english_labels(self):
        e = named_metric_extractor(("exp",))
        assert e("exp: 250") == 250.0

    @pytest.mark.parametrize("text", [
        "现在 北京 时间是：公元二千零二十六年",
        "你身上有 500 两白银",
        "往东是长廊，距离：3 里",
        "",
    ])
    def test_unrelated_numbers_ignored(self, text):
        assert named_metric_extractor(("积分",))(text) is None

    def test_unconfigured_name_not_matched(self):
        assert named_metric_extractor(("余额",))("累计积分： 79096") is None

    @pytest.mark.parametrize("text", [
        '{"state": "NOT_FINISHED", "levels_completed": 4, "win_levels": 6}',
        "{'levels_completed': 4, 'state': 'NOT_FINISHED'}",
        "levels_completed=4 state=NOT_FINISHED",
        "levels_completed: 4",
    ])
    def test_script_env_writings(self, text):
        """脚本类环境（ARC/REPL）把状态打成 JSON / dict / ``k=v``。

        实测：原先 12 字符键名上限 + 只认裸冒号，对这四种形态全部返回 None，
        熔断器照样永不武装——这正是 r11l 任务空转 25 小时时的实际状态。
        """
        assert named_metric_extractor(("levels_completed",))(text) == 4.0

    def test_long_name_reachable(self):
        """键名超过原先 12 字符上限时也要能读到。"""
        assert named_metric_extractor(("levels_completed",))(
            "levels_completed: 6") == 6.0


class TestMonitorFiresOnTextMetric:
    def _run(self, values, window=12, steps=60):
        """values: {step: 指标值}；其余步无读数。"""
        e = named_metric_extractor(("积分",))
        mon = MilestoneStagnationMonitor(window=window, extractor=e)
        fired = []
        for i in range(1, steps + 1):
            text = f"积分： {values[i]}" if i in values else "本轮没有指标回执。"
            sig = mon.observe([text])
            if sig:
                fired.append(i)
        return fired

    def test_fires_when_metric_flat(self):
        assert self._run({1: 100, 2: 100}) != []

    def test_silent_when_metric_grows(self):
        """每步都在涨就不该报警。"""
        assert self._run({i: 100 + i for i in range(1, 61)}) == []

    def test_never_fires_without_extractor(self):
        mon = MilestoneStagnationMonitor(window=2, extractor=None)
        assert all(mon.observe(["积分： 1"]) is None for _ in range(20))

    def test_structured_contract_still_works(self):
        """原有结构化契约路径不受影响:窗口 2、指标不涨 → 第 3 步触发。"""
        mon = MilestoneStagnationMonitor(
            window=2, extractor=structured_progress_extractor)
        fired = [i for i in range(1, 6)
                 if mon.observe([{"progress": 0.5}]) is not None]
        assert fired == [3]


class TestArcStallWouldFire:
    """回归 r11l 的真实失败形态：关卡数停在 4，规划器无限重来。

    实证：6 个会话约 800 次工具调用，``levels_completed=6`` 从未出现，
    熔断器全程未武装（提取器读不了 JSON 形态的回执）。
    """

    def _trajectory(self, stuck_at=4, steps=60):
        """前 2 步推进到第 4 关，之后关卡数恒定不动。"""
        for i in range(1, steps + 1):
            level = min(i, stuck_at) if i <= 2 else stuck_at
            yield f'{{"state": "NOT_FINISHED", "levels_completed": {level}}}'

    def test_fires_on_flat_level_count(self):
        mon = MilestoneStagnationMonitor(
            window=12, extractor=named_metric_extractor(("levels_completed",)))
        fired = [i for i, text in enumerate(self._trajectory(), 1)
                 if mon.observe([text]) is not None]
        assert fired, "关卡数长期不涨必须触发熔断"

    def test_silent_while_levels_advance(self):
        """真在过关就不该报警。"""
        mon = MilestoneStagnationMonitor(
            window=12, extractor=named_metric_extractor(("levels_completed",)))
        texts = [f'{{"levels_completed": {i}}}' for i in range(1, 40)]
        assert all(mon.observe([t]) is None for t in texts)


class TestBackoff:
    def _fire_steps(self, backoff, steps=400):
        e = named_metric_extractor(("经验",))
        mon = MilestoneStagnationMonitor(window=12, extractor=e, backoff=backoff)
        return [i for i in range(1, steps + 1)
                if mon.observe(["经验： 100" if i <= 2 else "看了看"]) is not None]

    def test_backoff_cuts_noise(self):
        """反复发同一条没能改变行为的警告就是噪声(实测固定窗口触发 149 次)。"""
        assert len(self._fire_steps(2.0)) < len(self._fire_steps(1.0)) / 3

    def test_intervals_escalate(self):
        fired = self._fire_steps(2.0)
        gaps = [b - a for a, b in zip(fired, fired[1:])]
        assert gaps == sorted(gaps), "间隔必须单调不减——间隔越长代表情况越严重"

    def test_window_resets_on_real_gain(self):
        """真涨了就把退避清零——下一次停滞要能及早报警。"""
        e = named_metric_extractor(("经验",))
        mon = MilestoneStagnationMonitor(window=12, extractor=e, backoff=2.0)
        for _ in range(40):            # 持平到退避放大
            mon.observe(["经验： 100"])
        assert mon.window > 12
        mon.observe(["经验： 101"])     # 指标真涨
        assert mon.window == 12

    def test_window_capped(self):
        e = named_metric_extractor(("经验",))
        mon = MilestoneStagnationMonitor(
            window=12, extractor=e, backoff=10.0, max_window=50)
        for i in range(600):
            mon.observe(["经验： 100" if i < 2 else "看了看"])
        assert mon.window <= 50


class TestExtractorWiring:
    def test_unconfigured_keeps_structured_only(self):
        from types import SimpleNamespace

        from sn_agent.runtime.agent import _build_progress_extractor
        e = _build_progress_extractor(SimpleNamespace(progress_metric_names=[]))
        assert e is structured_progress_extractor

    def test_configured_falls_back_to_text(self):
        from types import SimpleNamespace

        from sn_agent.runtime.agent import _build_progress_extractor
        e = _build_progress_extractor(SimpleNamespace(progress_metric_names=["经验"]))
        assert e({"progress": 0.5}) == 0.5      # 结构化优先
        assert e("实战经验： 79096") == 79096.0   # 回落到文本

    def test_text_metric_requires_matching_source_in_monitor(self):
        from types import SimpleNamespace

        extractor = named_metric_extractor(("经验",))
        source_filter = scoped_progress_source_filter(("exec:*baseline.py*",))
        mon = MilestoneStagnationMonitor(
            window=2,
            extractor=extractor,
            source_filter=source_filter,
        )
        unsafe = SimpleNamespace(name="read_file", arguments={"path": "old.log"})
        trusted = SimpleNamespace(
            name="exec", arguments={"command": "python3 /tmp/baseline.py"}
        )
        for _ in range(4):
            assert mon.observe(["实战经验： 999999"], [unsafe]) is None
        assert mon._best is None
        mon.observe(["实战经验： 10"], [trusted])
        mon.observe(["实战经验： 10"], [trusted])
        assert mon.observe(["no metric"], [trusted]) is not None

    def test_structured_progress_bypasses_text_source_filter(self):
        from types import SimpleNamespace

        source_filter = scoped_progress_source_filter(())
        call = SimpleNamespace(name="arbitrary_adapter", arguments={})
        assert source_filter(call, {"progress": 3}) is True
        assert source_filter(call, "经验： 999") is False
