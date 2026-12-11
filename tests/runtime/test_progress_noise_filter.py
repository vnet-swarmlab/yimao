"""进展指纹的噪声过滤与软硬门禁分级（S4.1）。

背景：归一化表此前只有两条中文轮次正则，时间戳/PID/UUID 完全没过滤——
一条带时间戳的输出就能让指纹每次都变，「同一动作产生同一观察」永远判不成立，
停滞计数被无限重置，原地打转反而绕过了熔断。
"""

from __future__ import annotations

from sn_agent.runtime.progress_monitor import (
    ProgressMonitor,
    _outcome_signature,
    _strip_volatile,
)


class _Call:
    def __init__(self, name: str = "exec", **args) -> None:
        self.name = name
        self.arguments = args


def _ok_event(name: str = "exec") -> dict[str, str]:
    return {"name": name, "status": "ok", "detail": "done"}


class TestStripVolatile:
    def test_timestamps_and_clocks(self):
        assert _strip_volatile("2026-08-18T15:04:05.123Z done") == "<ts> done"
        assert _strip_volatile("at 15:04:05 done") == "at <time> done"
        assert _strip_volatile("on 2026-08-18 done") == "on <date> done"

    def test_ids_and_hashes(self):
        assert "<uuid>" in _strip_volatile("id=7c9e6679-7425-40de-944b-e07fc1f90ae7")
        assert "<addr>" in _strip_volatile("object at 0x7f8e12ab")
        assert "<hash>" in _strip_volatile("sha 3f5a9c1de4b7a08f92")
        assert "<proc>" in _strip_volatile("process proc-9ab3f1 exited")

    def test_pid_only_in_keyword_context(self):
        assert "pid=<id>" in _strip_volatile("pid: 12345 started")
        # 裸整数必须原样保留：等级、数量、分数都是真实进展信号
        assert _strip_volatile("升级到 30 级") == "升级到 30 级"
        assert _strip_volatile("found 12345 rows") == "found 12345 rows"

    def test_durations_and_epochs(self):
        assert "<dur>" in _strip_volatile("elapsed 1.234s")
        assert "<dur>" in _strip_volatile("took 250ms")
        assert "<epoch_ms>" in _strip_volatile("t=1755500000000")

    def test_real_progress_numbers_survive(self):
        """过滤只针对易变上下文；进度数字变化必须仍然产生不同指纹。"""
        before = _outcome_signature(["score: 100"])
        after = _outcome_signature(["score: 200"])
        assert before != after


class TestNoiseCannotResetStallCounter:
    def test_same_action_with_changing_timestamp_is_still_repeated(self):
        monitor = ProgressMonitor(thresholds=(3,))
        calls = [_Call(command="poll")]

        signal = None
        for index in range(4):
            signal = monitor.observe(
                calls,
                [f"still waiting at 2026-08-18T10:00:0{index}Z (pid: {1000 + index})"],
                [_ok_event()],
            )
        assert monitor.stagnation_count >= 3
        assert signal is not None
        assert signal.repeated_observation is True

    def test_genuinely_new_observation_still_clears_the_counter(self):
        """收紧的是噪声，不是真实新信息——真进展仍必须清零计数。"""
        monitor = ProgressMonitor(thresholds=(3,))
        calls = [_Call(command="poll")]

        # 首次观察只建立基线（无「上一对」可比），从第二次起才可能计入停滞
        for _ in range(3):
            monitor.observe(calls, ["still waiting at 10:00:00"], [_ok_event()])
        assert monitor.stagnation_count > 0

        monitor.observe(calls, ["job finished, 42 rows written"], [_ok_event()])
        assert monitor.stagnation_count == 0
        assert monitor.last_progressed is True


class TestEscalationIsSoftBeforeHard:
    def test_first_threshold_reports_escalation_one(self):
        """第一档只该注入换路提示；硬冻结留给第二档（runner 侧按 escalation 判定）。"""
        monitor = ProgressMonitor(thresholds=(3, 6))
        calls = [_Call(command="poll")]
        signals = []
        # 首次观察建立基线，因此跨到第二档需要 7 次
        for _ in range(7):
            signal = monitor.observe(calls, ["same output"], [_ok_event()])
            if signal is not None:
                signals.append(signal)

        assert [item.escalation for item in signals] == [1, 2]


class TestMissingGainsAreDiagnosable:
    """熔断触发时必须能看出缺的是哪一类增益，否则「无进展」不可诊断。"""

    @staticmethod
    def _first_signal(monitor, calls, outputs):
        """信号只在跨过阈值那一次返回，之后为 None —— 取第一条。"""
        for output in outputs:
            signal = monitor.observe(calls, [output], [_ok_event()])
            if signal is not None:
                return signal
        raise AssertionError("预期应触发停滞信号")

    def test_repeated_identical_observation_reports_all_three_missing(self):
        signal = self._first_signal(
            ProgressMonitor(thresholds=(3,)),
            [_Call(command="poll")],
            ["same output"] * 6,
        )
        assert set(signal.missing_gains) == {"information", "state", "evidence"}

    def test_new_information_without_state_is_reported_precisely(self):
        """严格模式下：观察一直在变但拿不到结构化状态 —— 只缺 state/evidence。

        这正是「正常探索被误伤」的机制：信息增益是真的，但严格模式只认
        state/evidence。记录下来才能判断该不该把信息增益也计入。
        """
        signal = self._first_signal(
            ProgressMonitor(thresholds=(3,), require_objective_gain=True),
            [_Call(command="probe")],
            [f"different output {index}" for index in range(6)],
        )
        assert "information" not in signal.missing_gains
        assert "state" in signal.missing_gains
        assert "evidence" in signal.missing_gains
