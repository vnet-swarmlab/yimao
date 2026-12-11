from sn_agent.runtime.observation import GENERIC_EXEC, observation_envelope


def test_reader_payload_is_not_current_state_or_a_terminal_event():
    envelope = observation_envelope(
        {"status": "failed", "state": {"metric": 99}, "terminal_outcome": "failed"},
        transport_status="ok", content_only=True,
    )
    assert envelope.status == "ok"
    assert envelope.state is None
    assert envelope.terminal_outcome is None
    assert envelope.raw_fingerprint
    assert not envelope.has_objective_evidence


def test_observation_envelope_preserves_explicit_protocol_without_domain_inference():
    envelope = observation_envelope({
        "status": "ok",
        "summary": "advanced one milestone",
        "state": {"opaque_domain_key": 4},
        "delta": {"opaque_domain_key": [3, 4]},
        "progress": {"value": 0.5, "confidence": 0.9},
        "terminal_outcome": "completed",
        "evidence_refs": ["trace:7"],
        "artifact_refs": ["artifact:recording"],
        "verification_candidate": {
            "claim": "candidate reaches terminal",
            "next_action": "replay artifact:recording",
        },
    })

    assert envelope.progress == 0.5
    assert envelope.confidence == 0.9
    assert envelope.terminal_kind == "success"
    assert envelope.has_objective_evidence
    assert envelope.state == {"opaque_domain_key": 4}
    assert envelope.verification_candidates[0]["claim"] == "candidate reaches terminal"


def test_plain_text_remains_opaque_and_non_terminal():
    envelope = observation_envelope("WIN levels_completed=6")

    assert envelope.summary == "WIN levels_completed=6"
    assert envelope.terminal_kind is None
    assert not envelope.has_objective_evidence


def test_exact_protocol_json_from_shell_stdout_is_decoded():
    envelope = observation_envelope(
        '{"terminal_outcome":"completed","state":{"opaque":"terminal"},'
        '"evidence_refs":["artifact:run"]}\n\nExit code: 0'
    )

    assert envelope.terminal_kind == "success"
    assert envelope.has_objective_evidence


def test_json_embedded_in_arbitrary_log_remains_opaque():
    envelope = observation_envelope(
        'debug: {"terminal_outcome":"completed","state":{"opaque":"terminal"}}'
    )

    assert envelope.terminal_kind is None


def test_exact_protocol_json_inside_finished_transport_is_decoded():
    envelope = observation_envelope({
        "process_id": "proc-1",
        "status": "exited",
        "exit_code": 0,
        "output": '{"state":{"opaque":2},"progress":0.5,"evidence_refs":["step:2"]}',
    })

    assert envelope.state == {"opaque": 2}
    assert envelope.progress == 0.5
    assert envelope.evidence_refs == ("step:2",)


def test_transport_does_not_decode_partial_or_failed_output():
    payload = '{"terminal_outcome":"completed","evidence_refs":["x"]}'

    assert observation_envelope({"status": "running", "output": payload}).terminal_kind is None
    assert observation_envelope({
        "status": "exited", "exit_code": 1, "output": payload,
    }).terminal_kind is None
    assert observation_envelope({
        "status": "exited", "exit_code": 0, "output": "debug: " + payload,
    }).terminal_kind is None


class TestImplicitStateFromFlatJson:
    """整份输出是一个不含协议键的 JSON 对象时按 state 收下。

    实证：一次 run 里模型正确地打印了 5 份单一 JSON（``{"logged_in": true,
    "exp": 0, ...}``），只因把领域键写在顶层而非套进 ``state``，全部被静默丢弃，
    其中第一份就已含目标指标。
    """

    def test_flat_scalar_object_becomes_state(self):
        envelope = observation_envelope(
            '{"logged_in": true, "exp": 0, "score_lines": []}\n\nExit code: 0',
            source=GENERIC_EXEC,
        )
        assert envelope.state == {"logged_in": True, "exp": 0, "score_lines": []}
        assert envelope.has_objective_evidence

    def test_explicit_protocol_shape_is_unchanged(self):
        envelope = observation_envelope(
            '{"state": {"exp": 1350}, "progress": 0.5}\n\nExit code: 0',
            source=GENERIC_EXEC,
        )
        assert envelope.state == {"exp": 1350}
        assert envelope.progress == 0.5

    def test_flat_object_still_cannot_declare_a_terminal(self):
        """终局仍受协议键 + 信任等级双重约束，这条新路径不得成为后门。"""
        envelope = observation_envelope(
            '{"done": "success", "finished": true}\n\nExit code: 0',
            source=GENERIC_EXEC,
        )
        assert envelope.state == {"done": "success", "finished": True}
        assert envelope.terminal_outcome is None
        assert not envelope.trusted

    def test_opaque_and_oversized_output_stays_opaque(self):
        for raw in (
            'starting up\n{"exp": 0}\nExit code: 0',      # 散文夹 JSON
            '[1, 2, 3]\n\nExit code: 0',                   # 数组
            '{}\n\nExit code: 0',                          # 空对象
            '{"a": {"b": 1}}\n\nExit code: 0',             # 无标量叶子
            '{"exp": 0}\n\nExit code: 1',                  # 非零退出
            '{"k": "' + "x" * 5000 + '"}\n\nExit code: 0',  # 超体积（如 cat 配置文件）
        ):
            envelope = observation_envelope(raw, source=GENERIC_EXEC)
            assert envelope.state is None, raw[:40]
            assert not envelope.has_objective_evidence

    def test_flat_state_feeds_completion_criteria(self):
        from sn_agent.runtime.completion_contract import CompletionContract

        contract = CompletionContract.from_task_text(
            # 198.51.100.10 为 RFC 5737 测试占位 IP
            "mud游戏服务 198.51.100.10  6666 创建一个账号，经验增长到10000"
        )
        assert contract is not None
        contract.observe(
            observation_envelope(
                '{"logged_in": true, "exp": 0}\n\nExit code: 0', source=GENERIC_EXEC,
            ),
            step=10,
        )
        exp = next(item for item in contract.criteria if item.key == "exp")
        assert exp.observed_value == 0, "测到 0 与从未测量必须可区分"
        assert not exp.satisfied
