"""观测信任分层（S2.1–S2.3）。

背景：``terminal_outcome`` 的唯一来源是协议 JSON，而协议 JSON 谁都能打印。
于是同一个缺陷有两面——任意进程打印 {"terminal_outcome":"success"} 就能把任务
判成完成（自报易过），而没有适配器的普通任务永远拿不到终局（真跑难过、锁死）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.agent import _register_tools
from sn_agent.runtime.completion_contract import CompletionContract
from sn_agent.runtime.observation import (
    GENERIC_EXEC,
    MODEL_REPORT,
    TRUSTED_ADAPTER,
    observation_envelope,
    observation_source,
)
from sn_agent.tools.base import Tool
from sn_agent.tools.registry import ToolRegistry


class _Adapter(Tool):
    """拥有环境真相的适配器：自行声明可信。"""

    @property
    def name(self) -> str:
        return "env_adapter"

    @property
    def description(self) -> str:
        return "fake adapter"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    @property
    def trusted_observer(self) -> bool:
        return True

    async def execute(self, **_):
        return {"status": "ok"}


class _Plain(Tool):
    @property
    def name(self) -> str:
        return "plain_tool"

    @property
    def description(self) -> str:
        return "fake"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self, **_):
        return {"status": "ok"}


class TestSourceResolution:
    def test_adapter_declares_itself_trusted(self):
        assert observation_source(_Adapter(), "env_adapter") == TRUSTED_ADAPTER

    def test_exec_is_generic(self):
        assert observation_source(None, "exec") == GENERIC_EXEC
        assert observation_source(None, "write_stdin") == GENERIC_EXEC

    def test_everything_else_is_model_report(self):
        assert observation_source(_Plain(), "plain_tool") == MODEL_REPORT
        assert observation_source(None, "read_file") == MODEL_REPORT

    def test_builtin_tools_are_not_trusted_observers(self, tmp_path):
        """内置工具一律不可信：exec 里跑什么完全由模型决定。"""
        registry = ToolRegistry()
        config = Config()
        config.tools.web.enable = True
        _register_tools(
            registry, config,
            project_dir=Path(tmp_path) / "p", workspace=Path(tmp_path) / "w",
            data_root=Path(tmp_path) / "d", session_id="s",
        )
        assert not registry.has_trusted_observer()
        for name in registry.tool_names:
            assert registry.get(name).trusted_observer is False, name


class TestSelfReportedSuccessIsRejected:
    def test_exec_stdout_cannot_declare_success(self):
        """核心用例：脚本自报成功不再能改变终局。"""
        contract = CompletionContract(requires_terminal_evidence=True)
        contract.observe(observation_envelope(
            '{"terminal_outcome":"success","state":{"done":true}}',
            source=GENERIC_EXEC,
        ))
        assert contract.terminal_outcome is None
        assert not contract.succeeded
        assert contract.final_guard_message() is not None

    def test_unlabelled_observation_defaults_to_untrusted(self):
        """未标注来源 ⇒ 取最低等级，不得改变终局。"""
        envelope = observation_envelope({"terminal_outcome": "success"})
        assert envelope.source == MODEL_REPORT
        assert envelope.trusted is False

    def test_adapter_with_the_same_payload_does_succeed(self):
        contract = CompletionContract(requires_terminal_evidence=True)
        contract.observe(observation_envelope(
            '{"terminal_outcome":"success","state":{"done":true}}',
            source=TRUSTED_ADAPTER,
        ))
        assert contract.terminal_outcome == "success"
        assert contract.succeeded


class TestCriterionEvidenceIsVerifiable:
    def test_evidence_falls_back_to_a_trace_step_not_a_self_fingerprint(self):
        """指纹只能证明「我见过这段输出」，证明不了它发生过——等于自我满足。"""
        contract = CompletionContract.from_task_text("把积分积累到2万")
        assert contract is not None
        contract.observe(
            observation_envelope({"state": {"score": 25_000}}, source=GENERIC_EXEC),
            step=7,
        )
        criterion = next(item for item in contract.criteria if item.key == "score")
        assert criterion.satisfied
        assert criterion.evidence_refs == {"step:7"}
        assert not any(ref.startswith("observation:") for ref in criterion.evidence_refs)

    def test_adapter_supplied_refs_win_over_the_synthesized_one(self):
        contract = CompletionContract.from_task_text("把积分积累到2万")
        assert contract is not None
        contract.observe(
            observation_envelope(
                {"state": {"score": 25_000}, "evidence_refs": ["step:3"]},
                source=TRUSTED_ADAPTER,
            ),
            step=9,
        )
        criterion = next(item for item in contract.criteria if item.key == "score")
        assert criterion.evidence_refs == {"step:3"}

    def test_generic_exec_cannot_choose_its_own_evidence_reference(self):
        contract = CompletionContract.from_task_text("把积分积累到2万")
        assert contract is not None
        contract.observe(
            observation_envelope(
                {"state": {"score": 25_000}, "evidence_refs": ["artifact:invented"]},
                source=GENERIC_EXEC,
            ),
            step=7,
        )
        criterion = next(item for item in contract.criteria if item.key == "score")
        assert criterion.evidence_refs == {"step:7"}
        assert contract.evidence_refs == set()

    def test_generic_exec_can_still_satisfy_criteria(self):
        """收紧的是「宣布终局」，不是「推进指标」——普通工具照常有用。"""
        contract = CompletionContract.from_task_text("把积分积累到2万")
        assert contract is not None
        contract.observe(
            observation_envelope({"state": {"score": 30_000}}, source=GENERIC_EXEC),
            step=2,
        )
        assert contract.succeeded


class TestContractDowngrade:
    def test_relaxed_keeps_the_audit_trail_but_stops_blocking(self):
        contract = CompletionContract(requires_terminal_evidence=True)
        relaxed = contract.relaxed("no_adapter")
        assert relaxed.requires_terminal_evidence is False
        assert relaxed.final_guard_message() is None
        assert relaxed.source == "relaxed:no_adapter"

    def test_criteria_bearing_contract_is_never_relaxed_by_the_helper(self):
        """有可解析验收条件 ⇒ 普通工具的 state 就能满足，无需降级。"""
        contract = CompletionContract.from_task_text("把积分积累到2万")
        assert contract is not None and contract.criteria
        assert contract.requires_terminal_evidence


@pytest.mark.asyncio
async def test_session_downgrades_unsatisfiable_contract(tmp_path, monkeypatch):
    """「请执行现有测试」不再被锁死：无适配器时严格契约自动降级。"""
    from unittest.mock import MagicMock

    from sn_agent.runtime.providers import factory as provider_factory
    from sn_agent.runtime.providers.base import LLMResponse

    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(content="ok", tool_calls=[], usage={})

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)

    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")

    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=config, session_id="relax-1")
    try:
        assert not session.registry.has_trusted_observer()
        contract = session._relax_unsatisfiable_contract(
            CompletionContract.from_task_text("请执行现有测试")
        )
        assert contract is not None
        assert contract.requires_terminal_evidence is False
        assert contract.final_guard_message() is None
    finally:
        await session.close()
