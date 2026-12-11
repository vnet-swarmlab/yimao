from sn_agent.runtime.completion_contract import CompletionContract
from sn_agent.runtime.observation import GENERIC_EXEC, TRUSTED_ADAPTER, observation_envelope


def test_strong_execution_language_creates_strict_contract():
    contract = CompletionContract.from_task_text(
        "不要只分析思路，必须实际运行，并持续交互直到任务完成。"
    )

    assert contract is not None
    assert contract.requires_terminal_evidence
    assert contract.final_guard_message() is not None


def test_analysis_task_does_not_activate_execution_guard():
    assert CompletionContract.from_task_text("分析这段执行轨迹为什么失败") is None


def test_soft_imperative_execution_language_still_creates_contract():
    assert CompletionContract.from_task_text("请尝试完成这个任务并给出执行步数") is not None
    assert CompletionContract.from_task_text("try to run the workflow") is not None


def test_numeric_state_goal_creates_evidence_gated_contract():
    contract = CompletionContract.from_task_text(
        "测试服务创建一个账号，将积分积累到2万。"
    )

    assert contract is not None
    assert contract.requires_terminal_evidence
    assert [item.key for item in contract.criteria] == ["account_created", "score"]
    assert contract.criteria[1].target == 20_000
    assert "积分达到20000" in contract.success_criteria

    guidance = contract.execution_guidance()
    assert guidance is not None
    assert '"account_created": true' in guidance
    assert '"score": 20000.0' in guidance
    assert "ordinary stdout prose" in guidance


def test_numeric_state_goal_requires_every_criterion_and_evidence():
    contract = CompletionContract.from_task_text("创建一个账号，将经验积累到2万")
    assert contract is not None

    contract.observe(observation_envelope({
        "state": {"account_created": True, "exp": 0},
        "evidence_refs": ["step:23"],
    }), step=23)
    assert not contract.succeeded
    assert "当前：0" in str(contract.final_guard_message())

    contract.observe(observation_envelope({
        "state": {"account_created": True, "metrics": {"experience": 20_000}},
        "evidence_refs": ["step:81"],
    }), step=81)
    assert contract.succeeded
    assert contract.final_guard_message() is None


def test_generic_progress_cannot_impersonate_a_named_numeric_metric():
    contract = CompletionContract.from_task_text("将等级提升到1")
    assert contract is not None

    contract.observe(observation_envelope({
        "progress": 1.0,
        "evidence_refs": ["step:1"],
    }))

    assert contract.criteria[0].observed_value is None
    assert not contract.succeeded


def test_retrospective_failure_analysis_does_not_create_contract():
    assert CompletionContract.from_task_text("为什么上次没有完成运行任务") is None
    assert CompletionContract.from_task_text("请分析为什么上次没有完成运行任务") is None
    assert CompletionContract.from_task_text(
        "请分析创建账号并把经验升到2万为什么失败"
    ) is None
    assert CompletionContract.from_task_text("please analyze why the run did not complete") is None


def test_success_requires_terminal_and_objective_evidence():
    contract = CompletionContract(requires_terminal_evidence=True)
    contract.observe(observation_envelope(
        {"terminal_outcome": "completed"}, source=TRUSTED_ADAPTER,
    ))

    assert not contract.succeeded
    assert "没有附带状态" in str(contract.final_guard_message())

    contract.observe(observation_envelope({
        "terminal_outcome": "completed",
        "state": {"opaque": "terminal"},
    }, source=TRUSTED_ADAPTER))
    assert contract.succeeded
    assert contract.final_guard_message() is None


def test_explicit_stop_releases_contract():
    assert CompletionContract.release_requested("停止")
    assert not CompletionContract.release_requested("停止分析并开始执行")


def test_completion_contract_round_trip_preserves_evidence():
    contract = CompletionContract(requires_terminal_evidence=True)
    contract.observe(observation_envelope({
        "terminal_outcome": "completed",
        "evidence_refs": ["trace:4"],
        "artifact_refs": ["artifact:run"],
    }, source=TRUSTED_ADAPTER))

    restored = CompletionContract.from_dict(contract.to_dict())

    assert restored is not None and restored.succeeded
    assert restored.evidence_refs == {"trace:4"}


def test_numeric_contract_round_trip_preserves_observed_criteria():
    contract = CompletionContract.from_task_text("reach 20k exp")
    assert contract is not None
    contract.observe(observation_envelope({
        "state": {"exp": 20_000}, "evidence_refs": ["trace:exp"],
    }), step=4)

    restored = CompletionContract.from_dict(contract.to_dict())

    assert restored is not None and restored.succeeded
    assert restored.criteria[0].observed_value == 20_000


class TestMeasurementLiveness:
    """逐键跟踪测量活性。

    架构缺陷：运行时对整个 ``state`` 字典做指纹，于是 ``{"exp": 0}``、
    ``{"exp": 0.0}``、``{"account_created": true, "exp": 0.0}`` 是三份互不相同的
    「新证据」——任何无关键位的变动都能让一条死掉的测量管道看起来在推进。真正
    要盯的是任务被度量的那个指标本身，而这是逐键的。

    实证：一次 16 小时、1149 步的 run 里，角色卡在 MUD 分页器中、每条指令都是
    空操作，exp 被如实上报十几次 0，与「测了，确实还没涨」完全无法区分。
    """

    def _contract(self):
        contract = CompletionContract.from_task_text(
            # 198.51.100.10 为 RFC 5737 测试占位 IP
            "mud游戏服务 198.51.100.10  6666 创建一个账号，经验增长到10000"
        )
        assert contract is not None
        return contract, next(i for i in contract.criteria if i.key == "exp")

    def _observe(self, contract, raw: str) -> None:
        contract.observe(
            observation_envelope(raw + "\n\nExit code: 0", source=GENERIC_EXEC), step=1,
        )

    def test_differently_shaped_reports_of_the_same_value_are_still_stagnant(self):
        """复现真实上报序列：整体指纹每次都不同，但 exp 一直没动。"""
        contract, exp = self._contract()
        for raw in (
            '{"exp": 0}',
            '{"exp": 0.0}',
            '{"account_created": true, "exp": 0.0}',
            '{"exp": 0, "account_created": false}',
        ):
            self._observe(contract, raw)
        assert exp.observation_count == 4
        assert exp.stagnant_observations == 3

    def test_any_movement_resets_the_counter(self):
        """检测的是测量是否失效，不是评判进展好坏——倒退也算管道还活着。"""
        contract, exp = self._contract()
        for raw in ('{"exp": 0}', '{"exp": 0}', '{"exp": 0}', '{"exp": 120}'):
            self._observe(contract, raw)
        assert exp.observed_value == 120
        assert exp.stagnant_observations == 0
        self._observe(contract, '{"exp": 40}')
        assert exp.stagnant_observations == 0, "回退同样说明管道是活的"

    def test_never_measured_is_distinct_from_measured_and_unchanged(self):
        contract, exp = self._contract()
        assert exp.observation_count == 0 and exp.observed_value is None
        self._observe(contract, '{"exp": 0}')
        assert exp.observation_count == 1 and exp.stagnant_observations == 0

    def test_counters_round_trip_through_serialization(self):
        contract, exp = self._contract()
        for _ in range(3):
            self._observe(contract, '{"exp": 0}')
        restored = CompletionContract.from_dict(contract.to_dict())
        assert restored is not None
        exp_again = next(i for i in restored.criteria if i.key == "exp")
        assert exp_again.observation_count == 3
        assert exp_again.stagnant_observations == 2
