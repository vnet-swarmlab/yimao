import pytest

from sn_agent.runtime.observation import observation_envelope
from sn_agent.runtime.verification import VerificationQueue
from sn_agent.tools.implementations.shell import ExecTool
from sn_agent.tools.implementations.verification import VerificationTool
from sn_agent.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_verification_tool_requires_execution_evidence_for_verified_resolution():
    queue = VerificationQueue()
    tool = VerificationTool(queue)
    registered = await tool.execute(
        action="register",
        claim="recording reaches terminal",
        next_action="replay recording in a fresh environment",
        tool_name="probe", tool_arguments={},
    )
    candidate_id = registered["verification_candidate"]["candidate_id"]

    missing = await tool.execute(
        action="resolve",
        candidate_id=candidate_id,
        status="verified",
        resolution="it worked",
    )
    assert missing["failure_category"] == "missing_evidence"
    assert queue.pending()

    queue.record_execution(
        "probe", {}, observation_envelope("observed completion"), step_ref="step:12",
    )
    resolved = await tool.execute(
        action="resolve",
        candidate_id=candidate_id,
        status="verified",
        resolution="fresh replay returned terminal success",
    )
    assert resolved["status"] == "ok"
    assert resolved["evidence_refs"] == ["step:12"]
    assert queue.pending() == []


@pytest.mark.parametrize("binding", [{}, {"tool_name": "probe"}, {"tool_arguments": {}}])
async def test_register_rejects_unbound_candidates_without_mutating_queue(binding):
    queue = VerificationQueue()
    result = await VerificationTool(queue).execute(
        action="register", claim="proof", next_action="test", **binding,
    )
    assert result["failure_category"] == "invalid_bound_action"
    assert queue.pending() == []


@pytest.mark.asyncio
async def test_verification_tool_abandons_bad_candidate_without_execution_evidence():
    queue = VerificationQueue()
    tool = VerificationTool(queue, evidence_verifier=lambda refs, **kwargs: ())
    registered = await tool.execute(
        action="register",
        candidate_id="bad-binding",
        claim="reading the file proves the fix",
        next_action="read the file",
        tool_name="read_file",
        tool_arguments={"path": "worker.py"},
    )
    assert registered["status"] == "ok"

    abandoned = await tool.execute(
        action="abandon",
        candidate_id="bad-binding",
        resolution="reading alone cannot verify the behavioral fix",
    )

    assert abandoned["status"] == "ok"
    assert abandoned["verification_result"]["status"] == "abandoned"
    assert abandoned["evidence_refs"] == []
    assert queue.pending() == []


@pytest.mark.asyncio
async def test_legacy_resolve_abandoned_also_needs_no_evidence():
    queue = VerificationQueue()
    tool = VerificationTool(queue)
    await tool.execute(
        action="register",
        candidate_id="old-client",
        claim="candidate",
        next_action="run candidate",
        tool_name="probe", tool_arguments={},
    )

    result = await tool.execute(
        action="resolve",
        candidate_id="old-client",
        status="abandoned",
        resolution="superseded by a concrete candidate",
    )

    assert result["status"] == "ok"
    assert queue.pending() == []


@pytest.mark.asyncio
async def test_register_accepts_but_ignores_pending_status_from_weak_model():
    queue = VerificationQueue()
    registry = ToolRegistry()
    registry.register(VerificationTool(queue))

    result = await registry.execute("verification", {
        "action": "register",
        "candidate_id": "weak-model",
        "claim": "command runs",
        "next_action": "run command",
        "status": "pending",
        "tool_name": "exec",
        "tool_arguments": {"command": "echo ok"},
    })

    assert result["status"] == "ok"
    assert result["verification_candidate"]["status"] == "pending"
    assert result["warnings"]


@pytest.mark.asyncio
async def test_register_rejects_target_arguments_that_target_tool_cannot_execute():
    queue = VerificationQueue()
    registry = ToolRegistry()
    registry.register(ExecTool())
    registry.register(VerificationTool(
        queue,
        argument_normalizer=registry.normalized_arguments,
        argument_preparer=registry.prepare_call,
    ))

    result = await registry.execute("verification", {
        "action": "register",
        "candidate_id": "invalid-timeout",
        "claim": "command runs",
        "next_action": "run command",
        "tool_name": "exec",
        "tool_arguments": {"command": "echo ok", "timeout": 601},
    })

    assert result["failure_category"] == "invalid_bound_action"
    assert "must be <= 600" in result["summary"]
    assert queue.pending() == []


@pytest.mark.asyncio
async def test_register_returns_canonical_required_next_call():
    queue = VerificationQueue()
    registry = ToolRegistry()
    registry.register(ExecTool())
    registry.register(VerificationTool(
        queue,
        argument_normalizer=registry.normalized_arguments,
        argument_preparer=registry.prepare_call,
    ))

    result = await registry.execute("verification", {
        "action": "register",
        "candidate_id": "valid-run",
        "claim": "command runs",
        "next_action": "run command",
        "tool_name": "exec",
        "tool_arguments": {"command": "echo ok", "yield_time_ms": "20000"},
    })

    assert result["status"] == "ok"
    assert result["required_next_call"] == {
        "tool_name": "exec",
        "tool_arguments": {"command": "echo ok", "yield_time_ms": 20_000},
    }


def test_startup_revalidation_invalidates_persisted_unexecutable_candidate(tmp_path):
    state_path = tmp_path / "verification_candidates.json"
    stale_queue = VerificationQueue(state_path)
    stale_queue.register({
        "id": "stale-invalid",
        "claim": "command runs",
        "next_action": "run command",
        "tool_name": "exec",
        "tool_arguments": {"command": "echo ok", "timeout": 601},
    })

    restored_queue = VerificationQueue(state_path)
    registry = ToolRegistry()
    registry.register(ExecTool())
    tool = VerificationTool(
        restored_queue,
        argument_normalizer=registry.normalized_arguments,
        argument_preparer=registry.prepare_call,
    )

    assert restored_queue.pending() == []
    assert restored_queue.get("stale-invalid").status == "invalid"
    assert tool.startup_invalidations[0]["candidate_id"] == "stale-invalid"


@pytest.mark.asyncio
async def test_verification_tool_rejects_fabricated_evidence_references():
    queue = VerificationQueue()
    tool = VerificationTool(queue, evidence_verifier=lambda refs: ())
    registered = await tool.execute(
        action="register", claim="works", next_action="run verification",
        tool_name="probe", tool_arguments={},
    )
    candidate_id = registered["verification_candidate"]["candidate_id"]

    result = await tool.execute(
        action="resolve",
        candidate_id=candidate_id,
        status="rejected",
        resolution="claimed failure",
        evidence_refs=["step:999"],
    )

    assert result["failure_category"] == "unverified_evidence"
    assert queue.pending()


@pytest.mark.asyncio
async def test_verification_tool_rejects_future_source_reference():
    queue = VerificationQueue()
    tool = VerificationTool(queue, evidence_verifier=lambda refs: ())

    result = await tool.execute(
        action="register",
        claim="candidate works",
        next_action="run it",
        source_evidence=["step:999"],
        tool_name="exec",
        tool_arguments={"command": "run-it"},
    )

    assert result["failure_category"] == "unverified_source_evidence"
    assert queue.pending() == []


@pytest.mark.asyncio
async def test_verification_tool_reports_only_evidence_backed_negative_terminal():
    def verifier(refs, *, allow_failed=False, claim=None):
        if allow_failed and claim == "environment directory does not exist":
            return tuple(refs)
        return ()

    tool = VerificationTool(VerificationQueue(), evidence_verifier=verifier)

    fabricated = await tool.execute(
        action="report_terminal",
        terminal_outcome="blocked",
        resolution="made up blocker",
        evidence_refs=["step:4"],
    )
    assert fabricated["failure_category"] == "unverified_terminal_evidence"

    reported = await tool.execute(
        action="report_terminal",
        terminal_outcome="blocked",
        resolution="environment directory does not exist",
        evidence_refs=["step:4"],
    )
    assert reported["terminal_outcome"] == "blocked"
    assert reported["evidence_refs"] == ["step:4"]


@pytest.mark.asyncio
async def test_terminal_report_fails_closed_without_trace_verifier():
    tool = VerificationTool(VerificationQueue())

    result = await tool.execute(
        action="report_terminal",
        terminal_outcome="failure",
        resolution="claimed failure",
        evidence_refs=["step:1"],
    )

    assert result["failure_category"] == "unverified_terminal_evidence"


@pytest.mark.asyncio
async def test_observe_reports_state_from_prior_verbatim_trace_evidence():
    def verifier(refs, *, allow_failed=False, claim=None):
        if not allow_failed and claim == "欢迎光临，账号已经建立":
            return tuple(refs)
        return ()

    tool = VerificationTool(VerificationQueue(), evidence_verifier=verifier)
    observed = await tool.execute(
        action="observe",
        resolution="欢迎光临，账号已经建立",
        evidence_refs=["step:140"],
        observed_state={"account_created": True, "ignored": ["not scalar"]},
    )

    assert observed == {
        "status": "ok",
        "summary": "欢迎光临，账号已经建立",
        "state": {"account_created": True},
        "progress": 0.0,
        "confidence": 1.0,
        "evidence_refs": ["step:140"],
    }
    envelope = observation_envelope(observed)
    assert envelope.state == {"account_created": True}
    assert not envelope.trusted


@pytest.mark.asyncio
async def test_observe_fails_closed_for_unverified_or_incomplete_reports():
    tool = VerificationTool(
        VerificationQueue(), evidence_verifier=lambda refs, **kwargs: (),
    )

    missing_state = await tool.execute(
        action="observe",
        resolution="observed value",
        evidence_refs=["step:5"],
    )
    assert missing_state["failure_category"] == "invalid_observation_report"

    fabricated = await tool.execute(
        action="observe",
        resolution="made up value",
        evidence_refs=["step:999"],
        observed_state={"exp": 20000},
    )
    assert fabricated["failure_category"] == "unverified_observation_evidence"


@pytest.mark.asyncio
async def test_verified_observations_emit_domain_neutral_monotonic_progress():
    tool = VerificationTool(
        VerificationQueue(), evidence_verifier=lambda refs, **kwargs: tuple(refs),
    )

    baseline = await tool.execute(
        action="observe", resolution="exp=100", evidence_refs=["step:1"],
        observed_state={"exp": 100, "ready": False},
    )
    advanced = await tool.execute(
        action="observe", resolution="exp=120", evidence_refs=["step:2"],
        observed_state={"exp": 120, "ready": True},
    )
    regressed = await tool.execute(
        action="observe", resolution="exp=110", evidence_refs=["step:3"],
        observed_state={"exp": 110, "ready": False},
    )

    assert baseline["progress"] == 0.0
    assert advanced["progress"] == 1.0
    assert regressed["progress"] == 1.0


async def _bound_candidate(tool: VerificationTool, queue: VerificationQueue) -> str:
    """注册一个已绑定并已执行过的候选，返回 candidate_id。"""
    registered = await tool.execute(
        action="register",
        candidate_id="grind-cycle",
        claim="one grinding cycle raises exp",
        next_action="run one bounded grinding cycle",
        tool_name="probe",
        tool_arguments={},
    )
    candidate_id = registered["verification_candidate"]["candidate_id"]
    queue.record_execution(
        "probe", {}, observation_envelope("cycle finished"), step_ref="step:41",
    )
    return candidate_id


@pytest.mark.asyncio
async def test_resolved_observed_state_reaches_completion_criteria():
    """resolve 上报的观测值必须能回填契约判据——这是进度可见的唯一闭环。"""
    from sn_agent.runtime.completion_contract import CompletionContract

    queue = VerificationQueue()
    tool = VerificationTool(queue)
    candidate_id = await _bound_candidate(tool, queue)

    resolved = await tool.execute(
        action="resolve",
        candidate_id=candidate_id,
        status="verified",
        resolution="exp read back as 20000 after the cycle",
        observed_state={"exp": 20000, "account_created": True},
    )
    assert resolved["state"] == {"exp": 20000, "account_created": True}

    contract = CompletionContract.from_task_text(
        # 198.51.100.10 为 RFC 5737 测试占位 IP
        "登陆mud游戏服务 198.51.100.10 6666 新建一个账号，将经验积累到2万。"
    )
    assert contract is not None and contract.criteria
    assert not contract.succeeded

    envelope = observation_envelope(resolved)
    assert envelope.state == {"exp": 20000, "account_created": True}
    assert envelope.has_objective_evidence
    # 信任分层不变：模型上报的值不能宣布终局。
    assert not envelope.trusted

    contract.observe(envelope, step=41)
    assert {item.key: item.observed_value for item in contract.criteria} == {
        "account_created": True, "exp": 20000,
    }
    assert contract.succeeded
    assert contract.final_guard_message() is None


@pytest.mark.asyncio
async def test_abandon_cannot_smuggle_observed_state():
    """abandon 不要求执行证据，因此其上报的数值没有锚点，必须丢弃。"""
    queue = VerificationQueue()
    tool = VerificationTool(queue)
    await tool.execute(
        action="register",
        candidate_id="unexecuted",
        claim="claimed without running anything",
        next_action="do nothing",
        tool_name="probe", tool_arguments={},
    )
    resolved = await tool.execute(
        action="abandon",
        candidate_id="unexecuted",
        resolution="superseded by another route",
        observed_state={"exp": 20000},
    )
    assert resolved["status"] == "ok"
    assert "state" not in resolved
    assert observation_envelope(resolved).state is None


@pytest.mark.asyncio
async def test_rejected_resolution_still_records_the_measured_value():
    """未达标的观测同样是测量结果，必须记录，否则进度只有 0 和 1 两种取值。"""
    queue = VerificationQueue()
    tool = VerificationTool(queue)
    candidate_id = await _bound_candidate(tool, queue)

    resolved = await tool.execute(
        action="resolve",
        candidate_id=candidate_id,
        status="rejected",
        resolution="cycle only reached 1350 exp, far short of the target",
        observed_state={"exp": 1350},
    )
    assert resolved["state"] == {"exp": 1350}


@pytest.mark.asyncio
async def test_observed_state_is_sanitized_to_flat_scalars():
    """状态通道不得被用来把任意体积的内容灌进上下文。"""
    queue = VerificationQueue()
    tool = VerificationTool(queue)
    candidate_id = await _bound_candidate(tool, queue)

    resolved = await tool.execute(
        action="resolve",
        candidate_id=candidate_id,
        status="verified",
        resolution="observed a mixed payload",
        observed_state={
            "exp": 1350,
            "nested": {"deep": 1},
            "blob": "x" * 500,
            "": "no key",
            "missing": None,
        },
    )
    state = resolved["state"]
    assert state["exp"] == 1350
    assert "nested" not in state and "" not in state and "missing" not in state
    assert len(state["blob"]) == 120


@pytest.mark.asyncio
async def test_stringified_observed_state_is_repaired_by_the_schema_layer():
    """弱模型常把对象参数编码成字符串。静默丢值等于用新路径复现老故障，
    必须要么修复、要么报校验错误——不能悄悄记成空。"""
    queue = VerificationQueue()
    tool = VerificationTool(queue)
    candidate_id = await _bound_candidate(tool, queue)
    base = {
        "action": "resolve", "candidate_id": candidate_id, "status": "verified",
        "resolution": "read the value back",
    }

    repaired = tool.cast_params({**base, "observed_state": '{"exp": 1350}'})
    assert isinstance(repaired["observed_state"], dict)
    assert not tool.validate_params(repaired)
    assert (await tool.execute(**repaired))["state"] == {"exp": 1350}

    broken = tool.cast_params({**base, "observed_state": "definitely not json"})
    assert tool.validate_params(broken), "无法解析的状态必须报错，不能静默吞掉"


class TestEvidenceRefDiagnostics:
    """证据引用失败必须说清是哪一条、为什么。

    实证：一次 1023 步的 run 里，agent 写了 328 条引用，只有 26% 合法——58%
    引用了文件行/日志/子代理 run，16% 引用当前步。而全部失败都回同一句
    「do not resolve to prior successful observations」，听上去是语义问题，
    实际是语法问题，模型从中学不到正确格式，只能换措辞重试。
    """

    async def _tool_with_failing_verifier(self, horizon: int = 137):
        queue = VerificationQueue()
        tool = VerificationTool(
            queue,
            evidence_verifier=lambda refs, **kwargs: (),
            evidence_horizon=lambda: horizon,
        )
        await tool.execute(
            action="register", candidate_id="c", claim="c", next_action="n",
            tool_name="probe", tool_arguments={},
        )
        queue.record_execution(
            "probe", {}, observation_envelope("out"), step_ref=f"step:{horizon}",
        )
        return tool

    @pytest.mark.asyncio
    async def test_non_step_reference_is_named_and_explained(self):
        tool = await self._tool_with_failing_verifier()
        result = await tool.execute(
            action="resolve", candidate_id="c", status="verified", resolution="read it",
            evidence_refs=["session-20260820.log:878 实战经验：0"],
        )
        summary = result["summary"]
        assert "session-20260820.log" in summary, "必须指名道姓是哪一条"
        assert "is not a step reference" in summary
        assert 'like "step:137"' in summary, "必须给出正确格式"

    @pytest.mark.asyncio
    async def test_self_reference_is_called_out_with_the_horizon(self):
        tool = await self._tool_with_failing_verifier(horizon=137)
        result = await tool.execute(
            action="resolve", candidate_id="c", status="verified", resolution="read it",
            evidence_refs=["step:200"],
        )
        summary = result["summary"]
        assert "running right now" in summary
        assert "latest citable is step:137" in summary

    @pytest.mark.asyncio
    async def test_resolution_failure_offers_the_omit_shortcut(self):
        """候选已执行时，最简单的正确做法是干脆不传 evidence_refs。"""
        tool = await self._tool_with_failing_verifier()
        result = await tool.execute(
            action="resolve", candidate_id="c", status="verified", resolution="read it",
            evidence_refs=["step:1"],
        )
        assert "omit evidence_refs entirely" in result["summary"]
        assert "step:137" in result["summary"]

    @pytest.mark.asyncio
    async def test_source_evidence_failure_is_diagnosed_too(self):
        queue = VerificationQueue()
        tool = VerificationTool(
            queue,
            evidence_verifier=lambda refs, **kwargs: (),
            evidence_horizon=lambda: 50,
        )
        result = await tool.execute(
            action="register", candidate_id="c2", claim="c", next_action="n",
            tool_name="probe", tool_arguments={},
            source_evidence=["mud_account.txt: playeryeug/pwd"],
        )
        assert result["failure_category"] == "unverified_source_evidence"
        assert "is not a step reference" in result["summary"]

    @pytest.mark.asyncio
    async def test_diagnostics_survive_a_broken_horizon(self):
        """horizon 取不到时降级为不诊断自指，但不能把工具打挂。"""
        queue = VerificationQueue()

        def _boom():
            raise RuntimeError("recorder gone")

        tool = VerificationTool(
            queue, evidence_verifier=lambda refs, **kwargs: (), evidence_horizon=_boom,
        )
        result = await tool.execute(
            action="register", candidate_id="c3", claim="c", next_action="n",
            tool_name="probe", tool_arguments={},
            source_evidence=["not a step"],
        )
        assert result["failure_category"] == "unverified_source_evidence"
        assert "is not a step reference" in result["summary"]


def test_step_reference_parsing_tolerates_trailing_prose():
    """模型常在 step:N 后附一句说明；那条引用其实指对了步，不该被静默丢弃。"""
    from sn_agent.runtime.agent import _STEP_REF_RE

    real_inputs = {
        "step:35 (grep probe3_full.txt:65 实战经验：0 — playeryeug 可登录)": 35,
        "step:213 g19-web-route-extract resolved verified": 213,
        "step:44": 44,
        "step 44": 44,
    }
    for raw, expected in real_inputs.items():
        match = _STEP_REF_RE.search(raw)
        assert match is not None and int(match.group(1)) == expected, raw
    for raw in ("mud_account.txt: playeryeug/pwd", "run:20260820-abc/history.jsonl"):
        assert _STEP_REF_RE.search(raw) is None, raw


class TestUnbindableCommandsAreRejectedAtRegistration:
    """不能把逐字节重现不了的命令绑成候选。

    实证：一次 run 里绑定了一条 900 字符的 ``python3 -c``，内含嵌套引号与四重
    转义的正则 ``r'\\\\x1b\\\\[[0-9;]*[m'``。绑定要求随后的调用与候选精确相同，
    而转义层数取决于模型每次怎么序列化——它想合规也做不到。结果候选既执行不了
    （Bound action mismatch），又因为「已有活动候选」注册不了新的，卡在原地。
    """

    def _tool(self):
        return VerificationTool(
            VerificationQueue(),
            argument_preparer=lambda name, args: (name, dict(args), None),
        )

    async def _register(self, tool, command):
        return await tool.execute(
            action="register", candidate_id="c", claim="c", next_action="n",
            tool_name="exec", tool_arguments={"command": command},
        )

    @pytest.mark.asyncio
    async def test_inline_multiline_script_is_refused(self):
        result = await self._register(
            self._tool(),
            "python3 -c \"\nimport socket\nt = re.sub(r'\\\\x1b\\\\[[0-9;]*[m]', '', t)\n\"",
        )
        assert result["failure_category"] == "invalid_bound_action"
        assert "byte-for-byte" in result["summary"]
        assert "Write the script to a file" in result["summary"], "必须给出正确做法"

    @pytest.mark.asyncio
    async def test_an_overlong_single_line_is_refused(self):
        result = await self._register(self._tool(), 'python3 -c "' + "x" * 320 + '"')
        assert result["failure_category"] == "invalid_bound_action"
        assert "characters long" in result["summary"]

    @pytest.mark.asyncio
    async def test_a_file_invocation_binds_normally(self):
        result = await self._register(self._tool(), "python3 /w/scripts/probe.py")
        assert result["status"] == "ok"

    @pytest.mark.asyncio
    async def test_other_tools_are_unaffected(self):
        tool = self._tool()
        result = await tool.execute(
            action="register", candidate_id="c", claim="c", next_action="n",
            tool_name="write_file",
            tool_arguments={"path": "/w/a.py", "content": "line1\nline2\n" * 60},
        )
        assert result["status"] == "ok", "只有 exec 的命令需要逐字节重现"


@pytest.mark.asyncio
async def test_observe_names_the_field_that_is_missing():
    """真实故障 20260904-143448 step 25：模型只漏了 evidence_refs，
    却收到「需要引文、evidence_refs 和非空 observed_state」——三个条件合成一句，
    不告诉它缺的是哪一个。

    模型填得出 resolution（照抄刚看到的输出）和 observed_state（自己的判断），
    唯独填不出 evidence_refs——因为 step:N 的 N 是运行时内部主键，不在它的上下文里。
    报错至少要说清缺的是哪一项。
    """

    tool = VerificationTool(VerificationQueue())
    result = await tool.execute(
        action="observe",
        resolution="账号创建并登录成功：欢迎光临「炎黄群侠传」",
        observed_state={"account_created": True},
    )

    assert result["failure_category"] == "invalid_observation_report"
    summary = result["summary"]
    assert "evidence_refs" in summary
    assert "resolution" not in summary and "observed_state" not in summary, (
        f"只缺 evidence_refs，不该把另外两项也列出来：{summary!r}"
    )
