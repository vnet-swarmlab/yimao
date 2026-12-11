from types import SimpleNamespace

from sn_agent.runtime.execution_commitment import (
    _SESSION_STALE_LIMIT,
    ExecutionCommitmentGate,
)
from sn_agent.runtime.observation import GENERIC_EXEC, observation_envelope
from sn_agent.runtime.verification import VerificationQueue


def _call(name: str, **arguments):
    return SimpleNamespace(name=name, arguments=arguments)


def test_gate_blocks_tool_category_hopping_after_bounded_exploration():
    gate = ExecutionCommitmentGate(threshold=3)
    queue = VerificationQueue()

    gate.observe([observation_envelope("first new source page")])
    gate.observe([observation_envelope("second, different source page")])
    gate.observe([observation_envelope("third, different command output")])

    assert gate.armed
    assert gate.reject_reason([_call("read_file", path="fourth.py")], queue, advisory=True)
    # Changing from a reader to a shell command does not launder exploration.
    assert gate.reject_reason([_call("exec", command="inspect something else")], queue, advisory=True)


def test_gate_allows_registration_then_only_the_bound_action():
    gate = ExecutionCommitmentGate(threshold=1)
    queue = VerificationQueue()
    gate.observe([observation_envelope("opaque investigation")])

    register = _call(
        "verification",
        action="register",
        claim="action reaches target",
        next_action="run exact check",
        tool_name="exec",
        tool_arguments={"command": "run-check"},
    )
    assert gate.reject_reason([register], queue, advisory=True) is None
    queue.register(register.arguments)

    assert gate.reject_reason([_call("exec", command="another-check")], queue, advisory=True)
    assert gate.reject_reason([_call("exec", command="run-check")], queue, advisory=True) is None
    assert not gate.is_bound_execution([_call("exec", command="another-check")], queue)
    assert gate.is_bound_execution([_call("exec", command="run-check")], queue)


def test_gate_reports_field_level_difference_for_near_bound_action():
    gate = ExecutionCommitmentGate(threshold=1)
    queue = VerificationQueue()
    gate.observe([observation_envelope("opaque")])
    queue.register({
        "id": "run", "claim": "works", "next_action": "run",
        "tool_name": "exec",
        "tool_arguments": {"command": "python3 worker.py", "timeout": 30},
    })

    reason = gate.reject_reason([
        _call("exec", command="python3 worker.py", timeout=60),
    ], queue, advisory=True)

    assert "Bound action mismatch" in str(reason)
    assert "timeout: expected 30, got 60" in str(reason)


def test_gate_allows_exec_wait_duration_drift_for_same_command():
    gate = ExecutionCommitmentGate(threshold=1)
    queue = VerificationQueue()
    gate.observe([observation_envelope("opaque")])
    queue.register({
        "id": "run", "claim": "works", "next_action": "run",
        "tool_name": "exec",
        "tool_arguments": {"command": "python3 worker.py", "yield_time_ms": 20_000},
    })

    call = _call("exec", command="python3 worker.py", yield_time_ms=30_000)
    assert gate.reject_reason([call], queue, advisory=True) is None
    assert gate.is_bound_execution([call], queue)


def test_new_objective_evidence_releases_gate():
    gate = ExecutionCommitmentGate(threshold=1)
    queue = VerificationQueue()
    gate.observe([observation_envelope("opaque")])
    assert gate.armed

    assert gate.observe([observation_envelope({"progress": 0.25})])
    assert not gate.armed
    assert gate.reject_reason([_call("read_file", path="next.py")], queue, advisory=True) is None


def test_live_process_continuation_survives_armed_gate_and_mixed_batch():
    gate = ExecutionCommitmentGate(threshold=1)
    queue = VerificationQueue()
    gate.observe_process_results(
        [_call("exec", command="python3 -u worker.py")],
        [{"process_id": "proc-live", "status": "running"}],
    )
    gate.observe([observation_envelope("opaque startup")])
    poll = _call("write_stdin", process_id="proc-live", wait_ms=3000)
    unrelated = _call("read_file", path="worker.py")

    reasons = gate.rejection_reasons([poll, unrelated], queue)

    assert reasons[0] is None
    assert reasons[1] is None, "纪律降级为提醒：同批的无关调用不再被拦下"
    advisories = gate.advisory_reasons([poll, unrelated], queue)
    assert any("Execution commitment required" in item for item in advisories)
    assert gate.is_bound_execution([poll], queue)

    gate.observe_process_results(
        [poll],
        [{"process_id": "proc-live", "status": "exited", "exit_code": 0}],
    )
    assert gate.reject_reason([poll], queue, advisory=True) is not None


def test_finished_execution_grants_bounded_diagnose_repair_lease():
    gate = ExecutionCommitmentGate(threshold=1, recovery_budget=2)
    queue = VerificationQueue()
    execution = _call("exec", command="python3 -u worker.py")
    gate.observe_process_results(
        [execution],
        [{
            "process_id": "proc-failed",
            "status": "exited",
            "exit_code": 0,
            "output": "password prompt was not handled",
        }],
    )
    gate.observe([observation_envelope("opaque execution transcript")])
    diagnose = _call("read_file", path="worker.py")
    repair = _call("edit_file", path="worker.py", old="bad", new="good")

    reasons = gate.rejection_reasons([diagnose, repair], queue)

    assert reasons == [None, None]
    assert gate.is_bound_execution([diagnose, repair], queue)
    gate.record_recovery_actions([diagnose, repair], reasons, queue)
    assert gate.reject_reason([_call("read_file", path="another.py")], queue, advisory=True) is not None


def test_novel_running_process_output_restarts_exploration_budget():
    gate = ExecutionCommitmentGate(threshold=6)
    for index in range(5):
        gate.observe([observation_envelope(f"opaque {index}")])
    assert gate.iterations_without_evidence == 5

    call = _call("exec", command="python3 worker.py")
    result = {
        "process_id": "proc-live", "status": "running",
        "output": "new server prompt requiring a different input",
    }
    gate.observe_process_results([call], [result])
    gate.observe([observation_envelope(result)])

    assert gate.iterations_without_evidence == 1
    assert not gate.armed


def test_same_execution_failure_cannot_refresh_repair_lease_with_new_process_id():
    gate = ExecutionCommitmentGate(threshold=1, recovery_budget=1)
    queue = VerificationQueue()
    execution = _call("exec", command="python3 -u worker.py")
    first_result = {
        "process_id": "proc-one", "status": "exited", "exit_code": 1,
        "output": "same deterministic failure",
    }
    gate.observe_process_results([execution], [first_result])
    gate.observe([observation_envelope("opaque")])
    diagnose = _call("read_file", path="worker.py")
    reasons = gate.rejection_reasons([diagnose], queue)
    gate.record_recovery_actions([diagnose], reasons, queue)

    gate.observe_process_results([execution], [{**first_result, "process_id": "proc-two"}])

    assert gate.reject_reason([_call("read_file", path="other.py")], queue, advisory=True) is not None


def test_synchronous_execution_transcript_also_grants_repair_lease():
    gate = ExecutionCommitmentGate(threshold=1, recovery_budget=1)
    queue = VerificationQueue()
    gate.observe_process_results(
        [_call("exec", command="pytest")],
        ["FAILED test_password_handler\nExit code: 1"],
    )
    gate.observe([observation_envelope("opaque")])

    assert gate.reject_reason([_call("edit_file", path="worker.py")], queue, advisory=True) is None


def test_failed_bound_edit_releases_candidate_and_allows_diagnosis():
    """old_text mismatch must not lock out the read needed to repair it."""

    gate = ExecutionCommitmentGate(threshold=1, recovery_budget=2)
    queue = VerificationQueue()
    gate.observe([observation_envelope("opaque inspection")])
    binding = {
        "id": "fix-password",
        "claim": "the edit fixes password handling",
        "next_action": "apply the exact edit",
        "tool_name": "edit_file",
        "tool_arguments": {
            "path": "worker.py", "old_text": "stale text", "new_text": "fixed text",
        },
    }
    queue.register(binding)
    edit = _call("edit_file", **binding["tool_arguments"])
    assert gate.reject_reason([edit], queue, advisory=True) is None

    candidate = queue.record_execution(
        "edit_file",
        binding["tool_arguments"],
        observation_envelope("Error: old_text not found in worker.py"),
        step_ref="step:3",
        failed=True,
        failure_summary="old_text not found",
    )
    gate.record_commitment_result(matched=candidate is not None, failed=True)

    assert candidate is not None
    assert candidate.status == "rejected"
    assert queue.pending() == []
    diagnose = _call("read_file", path="worker.py")
    reasons = gate.rejection_reasons([diagnose], queue)
    assert reasons == [None]
    assert gate.is_bound_execution([diagnose], queue)


def test_gate_rejects_candidate_stacking_and_underspecified_binding():
    gate = ExecutionCommitmentGate(threshold=1)
    queue = VerificationQueue()
    gate.observe([observation_envelope("opaque")])

    missing_binding = _call(
        "verification", action="register", candidate_id="v1",
        claim="works", next_action="run it",
    )
    assert "tool_name" in str(gate.reject_reason([missing_binding], queue))

    queue.register({
        "id": "v1",
        "claim": "works",
        "next_action": "run it",
        "tool_name": "exec",
        "tool_arguments": {"command": "run-it"},
    })
    second = _call(
        "verification", action="register", candidate_id="v2",
        claim="other", next_action="run other",
        tool_name="exec", tool_arguments={"command": "other"},
    )
    assert "already active" in str(gate.reject_reason([second], queue, advisory=True))


def test_gate_allows_abandon_and_malformed_verification_to_reach_tool_validation():
    gate = ExecutionCommitmentGate(threshold=1)
    queue = VerificationQueue()
    gate.observe([observation_envelope("opaque")])
    queue.register({
        "id": "v1",
        "claim": "works",
        "next_action": "read it",
        "tool_name": "read_file",
        "tool_arguments": {"path": "worker.py"},
    })

    abandon = _call(
        "verification", action="abandon", candidate_id="v1",
        resolution="candidate is superseded",
    )
    misspelled = _call(
        "verification", action="abandonn", candidate_id="v1",
        resolution="candidate is superseded",
    )

    assert gate.reject_reason([abandon], queue, advisory=True) is None
    # The verification tool schema, not the commitment gate, should explain
    # an invalid action to the model.
    assert gate.reject_reason([misspelled], queue, advisory=True) is None


def test_gate_stops_new_candidates_after_failed_commitment_budget():
    gate = ExecutionCommitmentGate(threshold=1, failure_budget=2)
    queue = VerificationQueue()
    gate.observe([observation_envelope("opaque")])
    gate.record_commitment_result(matched=True, failed=True)
    gate.record_commitment_result(matched=True, failed=True)

    register = _call(
        "verification", action="register", candidate_id="v3",
        claim="third try", next_action="run third",
        tool_name="exec", tool_arguments={"command": "third"},
    )
    reason = str(gate.reject_reason([register], queue))

    assert "failure budget exhausted" in reason
    report = _call(
        "verification", action="report_terminal", terminal_outcome="blocked",
        resolution="required resource missing", evidence_refs=["step:3"],
    )
    assert gate.reject_reason([report], queue, advisory=True) is None


def test_negative_evidence_does_not_reset_failed_commitment_budget():
    gate = ExecutionCommitmentGate(threshold=1, failure_budget=1)
    gate.record_commitment_result(matched=True, failed=True)

    assert gate.observe([observation_envelope({"evidence_refs": ["step:2"]})])
    assert gate.failed_commitments == 1

    gate.observe([observation_envelope({"state": {"phase": "advanced"}})])
    assert gate.failed_commitments == 0


def test_reported_measurement_clears_the_gate_but_activity_alone_does_not():
    """门禁的脱困出口必须是「报出测量值」，而不是「换个命令继续探」。

    这两条性质要一起成立：只满足前者会让门禁形同虚设（动作一变就复位），
    只满足后者则门禁永远关不掉——实测 579 步 run 走的正是后一种死局。
    """
    gate = ExecutionCommitmentGate(threshold=3)

    for text in ("read one file", "read another file", "run some command"):
        gate.observe([observation_envelope(text)])
    assert gate.armed, "无客观证据的连续探索应当武装门禁"

    # 换花样的不透明输出不构成客观进展，门禁保持武装。
    gate.observe([observation_envelope("yet another different command output")])
    assert gate.armed

    # 一次带 state 的解析结果即可脱困。
    resolved = {
        "status": "ok",
        "summary": "resolved verification candidate grind-cycle as verified",
        "evidence_refs": ["step:41"],
        "state": {"exp": 1350},
    }
    gate.observe([observation_envelope(resolved)])
    assert not gate.armed

    # 重复上报同一个值不再算新证据：门禁重新武装，刷同一个数骗不过去。
    for _ in range(3):
        gate.observe([observation_envelope(resolved)])
    assert gate.armed

    # 数值真的推进了，才再次脱困。
    gate.observe([observation_envelope({**resolved, "state": {"exp": 4200}})])
    assert not gate.armed


def test_rejection_names_the_unmet_criterion_keys():
    """卡住时唯一会被认真读的就是拒发消息，该报哪个键必须写在这里。

    实证：上一次 run 里 38 次 verification 只有 1 次带 observed_state，而
    ``实战经验`` 的数值至少 5 次出现在观测里却从未上报——键名此前只静静躺在
    GOAL CONTEXT 中。
    """
    criteria = [
        {"key": "account_created", "operator": "==", "target": True,
         "observed_value": None, "satisfied": False},
        {"key": "exp", "operator": ">=", "target": 10000.0,
         "observed_value": None, "satisfied": False},
    ]
    gate = ExecutionCommitmentGate(threshold=2, pending_criteria=lambda: criteria)
    queue = VerificationQueue()
    for _ in range(3):
        gate.observe([observation_envelope("opaque output")])

    message = gate.reject_reason([_call("read_file", path="x.py")], queue, advisory=True)
    assert message and "observed_state" in message
    assert "account_created" in message and "exp" in message
    assert "10000.0" in message

    # 已满足的判据不再重复要求上报。
    criteria[0].update(observed_value=True, satisfied=True)
    gate2 = ExecutionCommitmentGate(threshold=1, pending_criteria=lambda: criteria)
    gate2.observe([observation_envelope("opaque a")])
    gate2.observe([observation_envelope("opaque b")])
    message2 = gate.reject_reason([_call("read_file", path="y.py")], queue, advisory=True)
    assert "account_created" not in message2
    assert "exp (needs" in message2


def test_rejection_survives_a_broken_criteria_source():
    """提示是旁路，取不到判据也不能把门禁本身打挂。"""
    def _boom():
        raise RuntimeError("contract unavailable")

    gate = ExecutionCommitmentGate(threshold=1, pending_criteria=_boom)
    gate.observe([observation_envelope("opaque")])
    gate.observe([observation_envelope("opaque again")])
    message = gate.reject_reason([_call("read_file", path="z.py")], VerificationQueue(), advisory=True)
    assert message and "Execution commitment required" in message


def _criterion(key: str, *, observed, satisfied: bool, stagnant: int) -> dict:
    return {
        "key": key, "operator": ">=", "target": 10000.0, "observed_value": observed,
        "satisfied": satisfied, "stagnant_observations": stagnant,
    }


def test_gate_questions_the_measurement_when_a_reading_stops_moving():
    """读数不动时，「确实没涨」和「测量管道已断」上报出来一模一样。

    运行时无法替模型分辨，但可以逼它先去证伪后者——实证：一次 16 小时的 run 里
    角色卡在 MUD 分页器中、每条指令都是空操作，指标被如实上报十几次同一个值，
    全程无人察觉。
    """
    criteria = [_criterion("exp", observed=0, satisfied=False, stagnant=4)]
    gate = ExecutionCommitmentGate(threshold=2, pending_criteria=lambda: criteria)
    for _ in range(3):
        gate.observe([observation_envelope("opaque")])

    message = gate.reject_reason([_call("read_file", path="x.py")], VerificationQueue(), advisory=True)
    assert "Measurement liveness check" in message
    assert "exp has read 0 on 5 consecutive measurements" in message
    assert "prove your actions actually take effect" in message


def test_gate_stays_quiet_while_a_reading_is_still_young():
    criteria = [_criterion("exp", observed=0, satisfied=False, stagnant=1)]
    gate = ExecutionCommitmentGate(threshold=2, pending_criteria=lambda: criteria)
    for _ in range(3):
        gate.observe([observation_envelope("opaque")])

    message = gate.reject_reason([_call("read_file", path="x.py")], VerificationQueue(), advisory=True)
    assert "Still unmeasured or unmet" in message, "键名提示照常给"
    assert "Measurement liveness check" not in message


def test_satisfied_criterion_never_triggers_a_liveness_warning():
    criteria = [_criterion("exp", observed=20000, satisfied=True, stagnant=9)]
    gate = ExecutionCommitmentGate(threshold=2, pending_criteria=lambda: criteria)
    for _ in range(3):
        gate.observe([observation_envelope("opaque")])

    message = gate.reject_reason([_call("read_file", path="x.py")], VerificationQueue(), advisory=True)
    assert "Measurement liveness check" not in message


class TestDeclaredInteractiveSessions:
    """自声明的交互会话与活进程同权，但豁免以「输出是否在变」为界。

    实证缺陷：续写豁免写死成工具名 ``write_stdin``，于是自建的会话工具——哪怕
    职责就是维持连接逐轮收发——被算成无界探索。一段完全正确的 MUD 登录
    （中文名→管理密码→确认→普通密码→确认→性别）恰好 6 轮，正好撞上阈值，
    在登录成功那一步被拦；模型注册候选后原样重发同一条指令即通过，
    拦截产生了零行为改变、净耗 2 步。
    """

    def _session_call(self, command: str):
        return _call("mud_session", commands=[command])

    def _gate(self, **kwargs):
        return ExecutionCommitmentGate(
            threshold=6, session_tools=lambda: {"mud_session"}, **kwargs,
        )

    def _step(self, gate, queue, command: str, reply: str) -> str | None:
        """按 runner 的真实顺序驱动一轮。"""
        calls = [self._session_call(command)]
        rejections = gate.rejection_reasons(calls, queue)
        gate.record_recovery_actions(calls, rejections, queue)
        gate.observe_process_results(calls, [reply])
        gate.observe([observation_envelope(reply)])
        return rejections[0]

    def test_a_healthy_login_conversation_is_never_blocked(self):
        gate, queue = self._gate(), VerificationQueue()
        login = [
            ("云", "请输入您的中文名字(不要超过两个汉字)："),
            ("飞扬", "游戏要求您设置两个密码…请输入您的管理密码："),
            ("ym884411", "请再输入一次您的管理密码，以确认您没记错："),
            ("ym884411", "现在系统要求输入的是您的普通密码：" ),
            ("ym123456", "请再输入一次您的普通密码，以确认您没记错："),
            ("ym123456", "您要扮演男性(m)的角色或女性(f)的角色？"),
            ("m", "目前权限：(player) 欢迎光临「炎黄群侠传」之 炎黄武魂。"),
        ]
        for command, reply in login:
            assert self._step(gate, queue, command, reply) is None, command

    def test_a_session_that_stops_advancing_still_gets_blocked(self):
        """反停滞性质必须保留：同一条指令、服务器回同一句，最终仍要拦。"""
        gate, queue = self._gate(), VerificationQueue()
        same = "指令错误，请输入 help 查看游戏帮助。"
        blocked_at = next(
            (i for i in range(1, 21) if self._step(gate, queue, "look", same)), None
        )
        assert blocked_at is not None, "重复输出的会话必须终止，否则就是无限洗探索"
        # 有界即可；这里钉住上界，防止将来有人把豁免改成无条件的。
        assert blocked_at <= 12, f"拦截过晚（第 {blocked_at} 轮）"

    def test_stale_session_loses_the_continuation_exemption(self):
        gate = self._gate()
        same = "指令错误。"
        for _ in range(_SESSION_STALE_LIMIT + 1):
            gate.observe_process_results([self._session_call("look")], [same])
        assert not gate._is_process_continuation(self._session_call("look"))

    def test_new_output_restores_the_exemption(self):
        gate = self._gate()
        for _ in range(_SESSION_STALE_LIMIT + 1):
            gate.observe_process_results([self._session_call("look")], ["同一句"])
        assert not gate._is_process_continuation(self._session_call("look"))
        gate.observe_process_results([self._session_call("score")], ["实战经验：0"])
        assert gate._is_process_continuation(self._session_call("score"))

    def test_undeclared_tools_are_unaffected(self):
        gate, queue = ExecutionCommitmentGate(threshold=3), VerificationQueue()
        for _ in range(4):
            gate.observe([observation_envelope("opaque")])
        assert gate.reject_reason([self._session_call("m")], queue, advisory=True) is not None

    def test_a_broken_declaration_source_does_not_break_the_gate(self):
        def _boom():
            raise RuntimeError("registry gone")

        gate, queue = ExecutionCommitmentGate(threshold=2, session_tools=_boom), VerificationQueue()
        for _ in range(3):
            gate.observe([observation_envelope("opaque")])
        assert gate.reject_reason([self._session_call("m")], queue, advisory=True) is not None


class TestReadOnlyProbesStayAvailableWhileArmed:
    """武装后不得没收诊断能力，但「读来读去都是同一份」仍要拦。

    实证：一次 885 步的 run 里 242 次拒发有 234 次拦的是 read_file/list_dir/glob
    ——那是模型被拦住后仅剩的手段，拦掉它并没有改变行为，只是把步数烧光；
    同一份 mud_register_xuanfeng.py 被重读 162 次。
    """

    def _gate(self):
        return ExecutionCommitmentGate(
            threshold=3, readonly_tools=lambda: {"read_file", "list_dir", "glob", "grep"},
        )

    def _arm(self, gate):
        for index in range(3):
            gate.observe([observation_envelope(f"opaque {index}")])
        assert gate.armed

    def _step(self, gate, queue, call, result):
        calls = [call]
        rejections = gate.rejection_reasons(calls, queue)
        gate.record_recovery_actions(calls, rejections, queue)
        gate.observe_process_results(calls, [result])
        gate.observe([observation_envelope(result)])
        return rejections[0]

    def test_reading_different_files_is_allowed_while_armed(self):
        gate, queue = self._gate(), VerificationQueue()
        self._arm(gate)
        for index in range(6):
            call = _call("read_file", path=f"/w/f{index}.py")
            assert self._step(gate, queue, call, f"1| content {index}") is None

    def test_tweaking_offsets_does_not_reset_the_counter(self):
        """实测：同一个 mud_register_probe.py 被读 109 次，拆成 37 种 offset/limit
        组合——按完整参数记账时每种都是全新计数器，谁也到不了上限。
        这与族签名被 cd 前缀塌陷、命令加 --retryN 绕过冻结是同一个病。
        """
        gate, queue = self._gate(), VerificationQueue()
        self._arm(gate)
        path = "/w/mud_register_probe.py"
        stub = f"[File unchanged since last read: {path}]"
        variants = [{}, {"offset": 100}, {"limit": 100}, {"offset": 130},
                    {"offset": 80}, {"offset": 40}, {"limit": 200}]
        blocked_at = None
        for index, extra in enumerate(variants * 3, 1):
            call = _call("read_file", path=path, **extra)
            if self._step(gate, queue, call, stub) and blocked_at is None:
                blocked_at = index
        assert blocked_at is not None, "参数微调不该换来一个全新计数器"
        assert blocked_at <= 10

    def test_paging_through_a_large_file_is_allowed(self):
        """翻页读大文件每片内容都不同，属于真实探索，不得误伤。"""
        gate, queue = self._gate(), VerificationQueue()
        self._arm(gate)
        for index in range(12):
            call = _call("read_file", path="/w/big.py", offset=index * 50)
            assert self._step(gate, queue, call, f"{index * 50}| 第 {index} 段内容") is None

    def test_interleaved_re_reads_are_caught(self):
        """实测形态：重读是交错的（读A旧 → 读B新 → 读A旧），最长连续段只有 1。

        全局连续计数器会被每一次新鲜读取清零，永远到不了上限——一次 110 步的 run
        里同一份 mud_register_probe.py 仍被读了 31 次、20 次返回「未变」。
        计数必须按**具体这次读取**分别记账。
        """
        gate, queue = self._gate(), VerificationQueue()
        self._arm(gate)
        stub = "[File unchanged since last read: /w/probe.py]"
        stale = _call("read_file", path="/w/probe.py")
        blocked_at = None
        for index in range(1, 15):
            if self._step(gate, queue, stale, stub) and blocked_at is None:
                blocked_at = index
            self._step(gate, queue, _call("read_file", path=f"/w/o{index}.py"), f"1| new {index}")
        assert blocked_at is not None, "交错重读必须被抓住"
        assert blocked_at <= 8

    def test_re_reading_the_same_file_is_still_blocked(self):
        gate, queue = self._gate(), VerificationQueue()
        self._arm(gate)
        stub = "[File unchanged since last read: /w/mud_register_xuanfeng.py]"
        call = _call("read_file", path="/w/mud_register_xuanfeng.py")
        blocked_at = next(
            (i for i in range(1, 15) if self._step(gate, queue, call, stub)), None
        )
        assert blocked_at is not None, "重读同一份必须终止，否则只读豁免就是新的空转出口"
        assert blocked_at <= 8, f"拦截过晚（第 {blocked_at} 次）"

    def test_the_exemption_does_not_leak_to_executing_calls(self):
        gate, queue = self._gate(), VerificationQueue()
        self._arm(gate)
        self._step(gate, queue, _call("read_file", path="/w/a.py"), "1| fresh")
        run_it = _call("exec", command="python3 probe.py")
        # 提醒要在调用**之前**取：调用跑出新输出后会续上修复租约，门禁理应安静。
        assert gate.reject_reason([run_it], queue, advisory=True) is not None, "应收到提醒"
        assert self._step(gate, queue, run_it, "out") is None, (
            "纪律已降级为提醒：执行类动作不再被硬拦"
        )

    def test_undeclared_readonly_source_keeps_old_behaviour(self):
        gate, queue = ExecutionCommitmentGate(threshold=3), VerificationQueue()
        self._arm(gate)
        assert gate.reject_reason([_call("read_file", path="/w/a.py")], queue, advisory=True) is not None


class TestUnmeasuredEnvironmentMode:
    """纪律反复施加却换不来证据时，门禁退化为纯重复检测器。

    承诺纪律（register→绑定→resolve）的前提是证据可得——resolve 得有东西可挂。
    环境只回文本时该前提不成立，门禁永久武装：实证一次 885 步的 run 拦了 242 次，
    50% 的动作在 3 步内被原样重来，可归因于拦截的证据产出只有 1 次。

    但门禁不能删：它的另一半职责——阻止「同一动作反复产出同一结果」——不需要
    结构化证据，且是 134 次/162 次重读那类空转的唯一防线。所以是拆，不是删。
    """

    def _step(self, gate, queue, call, result):
        calls = [call]
        rejections = gate.rejection_reasons(calls, queue)
        gate.record_recovery_actions(calls, rejections, queue)
        gate.observe_process_results(calls, [result])
        gate.observe([observation_envelope(result, source=GENERIC_EXEC)])
        return rejections[0]

    def _stuck_gate(self):
        """长期拿不到证据，直到门禁退化为纯重复检测器。"""
        gate, queue = ExecutionCommitmentGate(threshold=3), VerificationQueue()
        for index in range(40):
            self._step(gate, queue, _call("exec", command=f"ls /w/d{index}"), f"listing {index}")
            if gate.unmeasured:
                break
        assert gate.unmeasured, "长期零证据时应进入无度量模式"
        return gate, queue

    def test_an_early_baseline_does_not_disable_the_escape_hatch(self):
        """实证：一次 live run 里第 1 步的 baseline progress=0.0 就把退化通道永久关死，
        此后 58 轮颗粒无收仍无法降级。判据必须看**当前**拿不拿得到证据，不是「有没有过」。
        """
        gate, queue = ExecutionCommitmentGate(threshold=3), VerificationQueue()
        gate.observe([observation_envelope(
            '{"progress": 0.0}\n\nExit code: 0', source=GENERIC_EXEC,
        )])
        assert gate._best_progress == 0.0
        for index in range(40):
            self._step(gate, queue, _call("exec", command=f"ls /w/d{index}"), f"listing {index}")
        assert gate.unmeasured

    def test_mode_engages_only_after_a_long_evidence_free_stretch(self):
        gate, _ = self._stuck_gate()
        assert gate.iterations_without_evidence >= gate.threshold

    def test_fresh_actions_are_no_longer_blocked_in_that_mode(self):
        gate, queue = self._stuck_gate()
        for index in range(30):
            call = _call("exec", command=f"python3 try{index}.py")
            assert self._step(gate, queue, call, f"服务器回应 {index}") is None

    def test_repeating_one_action_for_one_result_is_still_blocked(self):
        gate, queue = self._stuck_gate()
        call = _call("exec", command="cat same.txt")
        blocked_at = next(
            (i for i in range(1, 12) if self._step(gate, queue, call, "同一份内容")), None
        )
        assert blocked_at is not None, "退化后仍必须拦住纯重复，否则空转就无人看管"

    def test_any_objective_evidence_leaves_the_mode_immediately(self):
        gate, _ = self._stuck_gate()
        gate.observe([observation_envelope(
            '{"exp": 120}\n\nExit code: 0', source=GENERIC_EXEC,
        )])
        assert not gate.unmeasured

    def test_ordinary_work_never_enters_the_mode(self):
        """普通编码任务同样没有结构化证据，但每次成功编辑都会重置无证据计数。"""
        gate, queue = ExecutionCommitmentGate(threshold=3), VerificationQueue()
        for index in range(40):
            self._step(
                gate, queue,
                _call("edit_file", path=f"/w/f{index}.py"),
                f"Successfully edited /w/f{index}.py",
            )
        assert not gate.unmeasured, "成功编辑会把无证据计数清零，不该被判成无度量环境"


class TestReRunningYourOwnScriptChangesTheAdvice:
    """反复跑自己刚写的脚本，该换的不是命令，是观察层。

    实证：一次 297 步的 run 里，agent 把自写的 mud_register_probe.py 跑了 15 次，
    其中 12 次输出逐字节相同（连上→banner→``[REG] step=1: `` 空→FATAL），
    又读了同一个文件 109 次、拆成 37 种 offset/limit 组合。两条路都不产新信息，
    于是在二者之间往复。真正的故障在脚本自己的 recv_all 里——世界的样子完全由
    它的代码决定，而代码里的故障看起来恰好就像「什么都没发生」。
    """

    SCRIPT = "/w/scripts/mud_register_probe.py"
    OUTPUT = "[CONNECT] OK\n[SEND] 'register'\n[REG] step=1: \n[FATAL] failed\n\nExit code: 0"

    def _step(self, gate, queue, call, result):
        calls = [call]
        rejections = gate.rejection_reasons(calls, queue)
        gate.record_recovery_actions(calls, rejections, queue)
        gate.observe_process_results(calls, [result])
        gate.observe([observation_envelope(result, source=GENERIC_EXEC)])
        return rejections[0]

    def _gate_with_authored_script(self):
        gate, queue = ExecutionCommitmentGate(threshold=3), VerificationQueue()
        self._step(
            gate, queue, _call("write_file", path=self.SCRIPT),
            f"Successfully wrote 3000 characters to {self.SCRIPT}",
        )
        return gate, queue

    def _first_rejection(self, gate, queue, command, output, rounds=30):
        for _ in range(rounds):
            rejection = self._step(gate, queue, _call("exec", command=command), output)
            if rejection:
                return rejection
        return None

    def test_identical_output_from_an_authored_script_redirects_the_lens(self):
        gate, queue = self._gate_with_authored_script()
        rejection = self._first_rejection(
            gate, queue, f"python3 {self.SCRIPT}", self.OUTPUT,
        )
        assert rejection is not None
        assert "did not author" in rejection, "应指出观察层本身有问题"
        assert "mud_register_probe.py" in rejection, "应指名是哪个文件"
        assert "write_stdin" in rejection, "应给出运行时持有的那条替代通道"

    def test_a_script_the_agent_did_not_write_keeps_the_generic_advice(self):
        """反复跑项目既有的测试是在查可信判据，不是在用可能有病的仪器。"""
        gate, queue = ExecutionCommitmentGate(threshold=3), VerificationQueue()
        rejection = self._first_rejection(
            gate, queue, "python3 -m pytest tests/", "1 failed\n\nExit code: 1",
        )
        assert rejection is not None
        assert "did not author" not in rejection

    def test_an_authored_script_whose_output_changes_is_left_alone(self):
        """输出每次不同说明还在推进，不该被判成「仪器坏了」。"""
        gate, queue = self._gate_with_authored_script()
        for index in range(12):
            rejection = self._step(
                gate, queue,
                _call("exec", command=f"python3 {self.SCRIPT}"),
                f"[REG] step={index}: 服务器回应 {index}",
            )
            assert rejection is None or "did not author" not in rejection


def test_deferred_final_escalation_only_after_repeat():
    """首次收尾拦截保持原文；连击时才追加升级指令，避免一次误判就改口径。"""
    from sn_agent.runtime.runner import _escalate_deferred_final

    guard = "[完成契约] 判据 exp 尚未观测到。"

    # 第 1 次：原样返回，给模型按原提示自行改正的机会
    assert _escalate_deferred_final(guard, 1) == guard

    # 第 2 次起：追加升级指令，且保留 guard 原文
    escalated = _escalate_deferred_final(guard, 2)
    assert escalated.startswith(guard)
    assert "重复收尾拦截 ×2" in escalated
    assert "不要再输出收尾文字" in escalated

    # 连击次数如实反映在提示里
    assert "重复收尾拦截 ×13" in _escalate_deferred_final(guard, 13)
