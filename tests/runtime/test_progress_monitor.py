from types import SimpleNamespace

from sn_agent.runtime.action_outcome import normalize_action_outcome
from sn_agent.runtime.progress_monitor import (
    MilestoneStagnationMonitor,
    PlanProgressMonitor,
    ProgressMonitor,
    StrategyEscalationGate,
    _completed_plan_steps,
    action_families,
    no_progress_evidence,
    structured_progress_extractor,
)
from sn_agent.runtime.runner import _safe_monitor_observe


def _call(command: str):
    return SimpleNamespace(name="exec", arguments={"command": command})


def _plan(*status_text_pairs):
    steps = [{"step": text, "status": status} for status, text in status_text_pairs]
    return SimpleNamespace(name="task_plan", arguments={"steps": steps})


def test_detects_generic_semantic_failure():
    assert no_progress_evidence("执行失败: unknown command")
    assert no_progress_evidence("created artifact.json") is None


def test_same_action_same_observation_eventually_triggers():
    monitor = ProgressMonitor()
    signal = None
    for _ in range(4):
        signal = monitor.observe(
            [_call("poll-status")], ["state=pending"],
            [{"name": "exec", "status": "ok", "detail": "completed"}],
        )
    assert signal is not None and signal.repeated_observation


def test_structured_progress_protocol_is_explicit():
    assert structured_progress_extractor({"progress": 2}) == 2.0
    assert structured_progress_extractor({"progress": {"value": 3.5}}) == 3.5
    assert structured_progress_extractor({"state": {"score": 99}}) is None
    assert structured_progress_extractor({"progress": True}) is None


def test_objective_monitor_fires_on_flat_progress():
    monitor = MilestoneStagnationMonitor(window=3, extractor=structured_progress_extractor)
    monitor.observe([{"progress": 5}])
    monitor.observe([{"progress": 5}])
    signal = None
    for _ in range(5):
        signal = monitor.observe([{"status": "ok"}])
        if signal:
            break
    assert signal is not None and signal.best_value == 5


def test_objective_growth_resets_window():
    monitor = MilestoneStagnationMonitor(window=4, extractor=structured_progress_extractor)
    monitor.observe([{"progress": 1}])
    monitor.observe([{"progress": 1}])
    for _ in range(2):
        assert monitor.observe([{}]) is None
    assert monitor.observe([{"progress": 2}]) is None


def test_plan_monitor_fires_without_new_completed_subgoal():
    monitor = PlanProgressMonitor(window=3)
    monitor.observe([_plan(("completed", "inspect"), ("in_progress", "change"))])
    signal = None
    for _ in range(5):
        signal = monitor.observe([_call("probe")])
        if signal:
            break
    assert signal is not None and signal.completed == 1


def test_plan_monitor_backs_off_repeated_identical_stalls():
    monitor = PlanProgressMonitor(window=2, repeat_window_multiplier=3)
    monitor.observe([_plan(("completed", "inspect"))])
    assert monitor.observe([_call("probe")]) is None
    assert monitor.observe([_call("probe")]) is not None
    for _ in range(5):
        assert monitor.observe([_call("probe")]) is None
    assert monitor.observe([_call("probe")]) is not None


def test_plan_monitor_stays_quiet_without_plan():
    monitor = PlanProgressMonitor(window=2)
    for _ in range(10):
        assert monitor.observe([_call("echo ok")]) is None


def test_plan_monitor_ignores_malformed_model_arguments():
    malformed = (
        SimpleNamespace(name="task_plan", arguments={"steps": "not-an-array"}),
        SimpleNamespace(name="task_plan", arguments={"steps": ["not-an-object"]}),
        SimpleNamespace(name="task_plan", arguments="not-an-object"),
    )
    monitor = PlanProgressMonitor(window=2)

    for call in malformed:
        assert _completed_plan_steps([call]) is None
        assert monitor.observe([call]) is None

    # Invalid calls do not initialize plan-stagnation tracking.
    for _ in range(4):
        assert monitor.observe([_call("echo ok")]) is None


def test_action_families_tolerates_non_object_arguments():
    call = SimpleNamespace(name="exec", arguments="echo malformed")
    assert action_families([call]) == ("exec",)


def test_advisory_monitor_failure_is_fail_open():
    def explode() -> None:
        raise AttributeError("malformed telemetry")

    assert _safe_monitor_observe("test", explode) is None


def test_strategy_gate_requires_evidence_before_release():
    gate = StrategyEscalationGate()
    gate.arm({"exec:poll-status"})

    assert gate.reject_reason([_call("poll-status")]) is not None
    assert gate.reject_reason([_call("inspect-status")]) is None
    assert gate.reject_reason([_call("inspect-status"), _call("poll-status")]) is not None
    assert gate.blocked == ("exec:poll-status",)

    gate.resolve(progressed=False)
    assert gate.blocked == ("exec:poll-status",)
    gate.resolve(progressed=True)
    assert gate.blocked == ()


def test_read_file_pages_are_distinct_action_families():
    first = SimpleNamespace(
        name="read_file",
        arguments={"path": "/tmp/run.log", "offset": 0, "limit": 50},
    )
    second = SimpleNamespace(
        name="read_file",
        arguments={"path": "/tmp/run.log", "offset": 50, "limit": 80},
    )

    assert action_families([first]) == ("read_file:run.log@0+50",)
    assert action_families([second]) == ("read_file:run.log@50+80",)


def test_multi_action_state_order_does_not_create_false_progress():
    monitor = ProgressMonitor(thresholds=(1,))
    outcomes = [
        normalize_action_outcome("a", {"state": {"value": 1}}),
        normalize_action_outcome("b", {"state": {"value": 2}}),
    ]
    calls = [SimpleNamespace(name="a", arguments={}), SimpleNamespace(name="b", arguments={})]
    results = [{"state": {"value": 1}}, {"state": {"value": 2}}]
    events = [
        {"name": "a", "status": "ok", "detail": "1"},
        {"name": "b", "status": "ok", "detail": "2"},
    ]

    assert monitor.observe(calls, results, events, outcomes) is None
    assert monitor.observe(calls, results, events, outcomes) is not None


def test_strict_monitor_does_not_treat_different_read_results_as_progress():
    monitor = ProgressMonitor(thresholds=(2,), require_objective_gain=True)
    first = SimpleNamespace(name="read_file", arguments={"path": "a.py"})
    second = SimpleNamespace(name="read_file", arguments={"path": "b.py"})
    event = [{"name": "read_file", "status": "ok", "detail": "read"}]

    assert monitor.observe([first], ["different page one"], event) is None
    signal = monitor.observe([second], ["different page two"], event)

    assert signal is not None
    assert signal.stagnation_count == 2
    assert monitor.last_progressed is False


def test_strict_monitor_resets_only_on_new_objective_state():
    monitor = ProgressMonitor(thresholds=(2,), require_objective_gain=True)
    call = SimpleNamespace(name="probe", arguments={})
    event = [{"name": "probe", "status": "ok", "detail": "ok"}]

    monitor.observe([call], ["opaque one"], event)
    outcomes = [normalize_action_outcome("probe", {"state": {"phase": 1}})]
    assert monitor.observe([call], [{"state": {"phase": 1}}], event, outcomes) is None
    assert monitor.stagnation_count == 0
    assert monitor.last_progressed is True


def test_long_read_only_plateau_is_classified_as_analysis_loop():
    monitor = ProgressMonitor(
        thresholds=(12,),
        require_objective_gain=True,
        readonly_tools=lambda: {"read_file", "grep"},
    )
    event = [{"name": "read_file", "status": "ok", "detail": "read"}]
    signal = None
    for index in range(12):
        call = SimpleNamespace(
            name="read_file",
            arguments={"path": f"source_{index}.py"},
        )
        signal = monitor.observe([call], [f"novel page {index}"], event)

    assert signal is not None
    assert signal.analysis_window_calls == 12
    assert signal.analysis_readonly_calls == 12


def test_objective_gain_clears_analysis_activity_window():
    monitor = ProgressMonitor(
        thresholds=(20,),
        require_objective_gain=True,
        readonly_tools=lambda: {"read_file"},
    )
    read = SimpleNamespace(name="read_file", arguments={"path": "source.py"})
    event = [{"name": "read_file", "status": "ok", "detail": "read"}]
    for _ in range(8):
        monitor.observe([read], ["page"], event)

    probe = SimpleNamespace(name="probe", arguments={})
    outcome = normalize_action_outcome("probe", {"state": {"exp": 2}})
    monitor.observe(
        [probe],
        [{"state": {"exp": 2}}],
        [{"name": "probe", "status": "ok", "detail": "state"}],
        [outcome],
    )

    assert not monitor._activity


class TestOutcomeRepetitionDrivesMechanismFreezing:
    """冻结机制族只能由「结果不再变化」触发，不能由「没有客观增益」触发。

    实证：严格模式下 require_objective_gain 把「不同的成功观测」也算无进展，
    于是 16 次内容各异、每步都在推进的 socket 往返（账号已经建成）被判成
    exec:python3 停滞并冻结，模型被赶去 nc/perl/telnetlib 全部失败，再没回来。
    """

    def _call(self, command):
        return SimpleNamespace(name="exec", arguments={"command": command})

    def _last_signal(self, pairs):
        monitor = ProgressMonitor(require_objective_gain=True)
        signals = []
        for command, output in pairs:
            signal = monitor.observe(
                [self._call(command)], [output], [{"name": "exec", "status": "ok"}],
            )
            if signal is not None and signal.escalation >= 2:
                signals.append(signal)
        return signals[0] if signals else None

    def test_an_advancing_conversation_does_not_repeat_its_outcome(self):
        replies = [
            "使用[register]这个名字…", "请输入您的名字", "请再输入一次您的管理密码",
            "现在系统要求输入普通密码", "请再输入一次您的普通密码",
            "您要扮演男性(m)还是女性(f)？", "目前权限：(player) 欢迎光临",
            "实战经验：0", "你在客店中",
        ]
        signal = self._last_signal(
            [(f"python3 -c '...step{i}...'", reply) for i, reply in enumerate(replies)]
        )
        assert signal is not None, "严格模式仍会报停滞——这里检验的是它不该冻结机制"
        assert signal.repeated_outcome is False

    def test_an_identical_response_repeats_the_outcome(self):
        signal = self._last_signal([("python3 probe.py", "指令错误。")] * 9)
        assert signal is not None and signal.repeated_outcome is True

    def test_rewording_the_command_does_not_hide_an_unchanged_outcome(self):
        """给命令加 --retryN 就绕过冻结，正是门禁自己声明「不算换族」的行为。"""
        signal = self._last_signal(
            [(f"python3 probe.py --retry{i}", "指令错误。") for i in range(9)]
        )
        assert signal is not None and signal.repeated_outcome is True
