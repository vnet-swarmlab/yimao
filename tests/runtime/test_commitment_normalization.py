"""门禁与执行器读取同一个规范化对象（S1.1）+ 承诺匹配的约束语义（S1.2）。

背景：承诺门禁此前读的是模型原样吐出的参数，而畸形写法（双重编码的 JSON、
字符串化的数字）要到 _run_tool 里的 prepare_call 才会被修复——能被修好的调用
先被门禁拒掉，弱模型反复撞 "tool_arguments must be a JSON object"。
"""

from __future__ import annotations

import pytest

from sn_agent.runtime.providers.base import ToolCallRequest
from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
from sn_agent.runtime.verification import VerificationQueue
from sn_agent.tools.base import Tool, tool_parameters
from sn_agent.tools.implementations.verification import VerificationTool
from sn_agent.tools.registry import ToolRegistry


@tool_parameters({
    "type": "object",
    "properties": {
        "process_id": {"type": "string"},
        "wait_ms": {"type": "integer"},
        "payload": {"type": "object"},
    },
    "required": ["process_id"],
})
class _FakeStdinTool(Tool):
    @property
    def name(self) -> str:
        return "write_stdin"

    @property
    def description(self) -> str:
        return "fake"

    async def execute(self, process_id: str, wait_ms: int = 3000, payload=None, **_):
        return {"status": "ok", "process_id": process_id, "wait_ms": wait_ms}


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_FakeStdinTool())
    return registry


def _spec(registry: ToolRegistry) -> AgentRunSpec:
    return AgentRunSpec(
        initial_messages=[],
        tools=registry,
        model="test",
        max_iterations=1,
        max_tool_result_chars=1000,
    )


class TestNormalizedArguments:
    def test_casts_stringified_scalars(self):
        registry = _registry()
        result = registry.normalized_arguments("write_stdin", {"process_id": "p1", "wait_ms": "3000"})
        assert result == {"process_id": "p1", "wait_ms": 3000}

    def test_repairs_double_encoded_object(self):
        registry = _registry()
        result = registry.normalized_arguments(
            "write_stdin", {"process_id": "p1", "payload": '{"a": 1}'}
        )
        assert result["payload"] == {"a": 1}

    def test_unknown_tool_returns_input_unchanged(self):
        registry = _registry()
        original = {"anything": 1}
        assert registry.normalized_arguments("nope", original) == original

    def test_invalid_params_are_left_alone_for_prepare_call_to_report(self):
        """校验不通过时保留原参数，错误语义完全交给 prepare_call。"""
        registry = _registry()
        original = {"wait_ms": 5}  # 缺 required process_id
        assert registry.normalized_arguments("write_stdin", original) == original


class TestRunnerNormalizesBeforeGate:
    def test_tool_call_arguments_are_normalized_in_place(self):
        registry = _registry()
        calls = [
            ToolCallRequest(id="c1", name="write_stdin",
                            arguments={"process_id": "p1", "wait_ms": "3000"}),
        ]
        AgentRunner._normalize_tool_arguments(_spec(registry), calls)
        assert calls[0].arguments == {"process_id": "p1", "wait_ms": 3000}

    def test_non_dict_arguments_survive_untouched(self):
        registry = _registry()
        calls = [ToolCallRequest(id="c1", name="write_stdin", arguments="not-a-dict")]
        AgentRunner._normalize_tool_arguments(_spec(registry), calls)
        assert calls[0].arguments == "not-a-dict"

    def test_non_dict_normalizer_result_is_ignored(self):
        """spec.tools 可以是任意实现；拿回非 dict 时必须保留原参数。"""
        class _Weird:
            def normalized_arguments(self, name, params):
                return object()

        calls = [ToolCallRequest(id="c1", name="write_stdin", arguments={"process_id": "p1"})]
        AgentRunner._normalize_tool_arguments(_spec(_Weird()), calls)
        assert calls[0].arguments == {"process_id": "p1"}


class TestCandidateBindingSurvivesNormalization:
    @pytest.mark.asyncio
    async def test_registered_candidate_matches_the_normalized_call(self):
        """注册写 "3000"、实际调用被规范化成 3000 —— 两端必须仍然匹配。"""
        registry = _registry()
        queue = VerificationQueue()
        tool = VerificationTool(queue, argument_normalizer=registry.normalized_arguments)

        await tool.execute(
            action="register",
            candidate_id="v1",
            claim="poll the live process",
            next_action="poll once",
            tool_name="write_stdin",
            tool_arguments={"process_id": "p1", "wait_ms": "3000"},
        )

        calls = [
            ToolCallRequest(id="c1", name="write_stdin",
                            arguments={"process_id": "p1", "wait_ms": 3000}),
        ]
        AgentRunner._normalize_tool_arguments(_spec(registry), calls)
        assert queue.matching_pending("write_stdin", calls[0].arguments) is not None

    @pytest.mark.asyncio
    async def test_optional_argument_added_at_call_time_still_matches(self):
        registry = _registry()
        queue = VerificationQueue()
        tool = VerificationTool(queue, argument_normalizer=registry.normalized_arguments)

        await tool.execute(
            action="register", candidate_id="v2", claim="c", next_action="n",
            tool_name="write_stdin", tool_arguments={"process_id": "p1"},
        )
        assert queue.matching_pending("write_stdin", {"process_id": "p1", "wait_ms": 3000})

    @pytest.mark.asyncio
    async def test_different_target_still_rejected(self):
        registry = _registry()
        queue = VerificationQueue()
        tool = VerificationTool(queue, argument_normalizer=registry.normalized_arguments)

        await tool.execute(
            action="register", candidate_id="v3", claim="c", next_action="n",
            tool_name="write_stdin", tool_arguments={"process_id": "p1"},
        )
        assert queue.matching_pending("write_stdin", {"process_id": "p2"}) is None


class TestExecKeepsStrictMatching:
    def test_exec_rejects_extra_arguments(self):
        """广谱执行器保留严格相等：欠指定的候选不得授权无关调用。"""
        queue = VerificationQueue()
        queue.register({
            "id": "e1", "claim": "c", "next_action": "n",
            "tool_name": "exec", "tool_arguments": {"command": "pytest"},
        })
        assert queue.matching_pending("exec", {"command": "pytest"}) is not None
        assert queue.matching_pending("exec", {"command": "pytest", "timeout": 5}) is None

    def test_exec_ignores_initial_wait_when_matching_identity(self):
        """yield_time_ms only changes when control returns, not which command runs."""
        queue = VerificationQueue()
        queue.register({
            "id": "e2", "claim": "c", "next_action": "n",
            "tool_name": "exec",
            "tool_arguments": {"command": "python3 worker.py", "yield_time_ms": 20_000},
        })

        assert queue.matching_pending(
            "exec", {"command": "python3 worker.py", "yield_time_ms": 30_000},
        ) is not None
        assert queue.matching_pending(
            "exec", {"command": "python3 other.py", "yield_time_ms": 30_000},
        ) is None
