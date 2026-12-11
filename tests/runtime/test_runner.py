"""Tests for the shared agent runner and its integration contracts."""

from __future__ import annotations

import asyncio
import base64
import os
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sn_agent.config.schema import AgentDefaults
from sn_agent.tools.base import Tool
from sn_agent.tools.registry import ToolRegistry
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.runner import _split_tool_step_label

_MAX_TOOL_RESULT_CHARS = AgentDefaults().max_tool_result_chars

from dataclasses import dataclass


@dataclass
class InboundMessage:
    """本地替身：原 bus.events.InboundMessage 已随 bus 模块删除，runner 注入仅读取 .content。"""

    channel: str = "cli"
    sender_id: str = "u"
    chat_id: str = "c"
    content: str = ""



def _make_injection_callback(queue: asyncio.Queue):
    """Return an async callback that drains *queue* into a list of dicts."""
    async def inject_cb():
        items = []
        while not queue.empty():
            items.append(await queue.get())
        return items
    return inject_cb


def _provider_saw_text(provider: MagicMock, text: str) -> bool:
    """Whether a runtime overlay reached any provider request."""
    return any(
        text in str(message.get("content", ""))
        for call in provider.chat_with_retry.await_args_list
        for message in call.kwargs.get("messages", [])
    )


def test_fixed_rules_join_prefix_and_data_stays_before_focus():
    from sn_agent.runtime.runner import AgentRunner

    view = [
        {"role": "system", "content": "base system"},
        {"role": "user", "content": "[PROJECT INSTRUCTIONS]..."},
        {"role": "tool", "name": "mem_query", "tool_call_id": "m1", "content": "full raw memory result"},
        {"role": "user", "content": "[TASK STATE]...[FOCUS]...[/FOCUS]"},
    ]
    rendered = AgentRunner._with_fixed_context_messages(view, [
        {"role": "system", "content": "fixed rules"},
        {"role": "user", "content": "fixed plan data"},
    ])
    assert [m["content"] for m in rendered[:2]] == ["base system", "fixed rules"]
    assert rendered[-2]["content"] == "fixed plan data"
    assert rendered[-1]["content"].startswith("[TASK STATE]")  # focus card stays last
    assert "full raw memory result" in str(rendered)  # receipts are no longer replaced


@pytest.mark.asyncio
async def test_runner_preserves_reasoning_fields_and_tool_results():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    captured_second_call: list[dict] = []
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(
                content="thinking",
                tool_calls=[ToolCallRequest(id="call_1", name="list_dir", arguments={"path": "."})],
                reasoning_content="hidden reasoning",
                thinking_blocks=[{"type": "thinking", "thinking": "step"}],
                provider_state={"openai_responses_items": [{
                    "type": "reasoning",
                    "encrypted_content": "opaque",
                }]},
                usage={"prompt_tokens": 5, "completion_tokens": 3},
            )
        captured_second_call[:] = messages
        return LLMResponse(content="done", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="tool result")

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "do task"},
        ],
        tools=tools,
        model="test-model",
        max_iterations=None,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert result.final_content == "done"
    assert result.tools_used == ["list_dir"]
    assert result.tool_events == [
        {"name": "list_dir", "status": "ok", "detail": "tool result"}
    ]

    assistant_messages = [
        msg for msg in captured_second_call
        if msg.get("role") == "assistant" and msg.get("tool_calls")
    ]
    assert len(assistant_messages) == 1
    assert assistant_messages[0]["reasoning_content"] == "hidden reasoning"
    assert assistant_messages[0]["thinking_blocks"] == [{"type": "thinking", "thinking": "step"}]
    assert assistant_messages[0]["provider_state"] == {
        "openai_responses_items": [{
            "type": "reasoning",
            "encrypted_content": "opaque",
        }],
    }
    assert any(
        msg.get("role") == "tool"
        and _split_tool_step_label(msg.get("content"))[1] == "tool result"
        for msg in captured_second_call
    )


@pytest.mark.asyncio
async def test_evaluation_completion_probe_stops_after_verified_tool_turn():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(return_value=LLMResponse(
        content="update plan",
        tool_calls=[ToolCallRequest(id="c1", name="task_plan", arguments={})],
    ))
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="plan updated")

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "evaluate"}],
        tools=tools,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        evaluation_completion_probe=lambda: "Declared evaluation plan completed.",
    ))

    assert result.stop_reason == "objective_completed"
    assert result.final_content == "Declared evaluation plan completed."
    assert provider.chat_with_retry.await_count == 1


@pytest.mark.asyncio
async def test_runner_projects_semantic_failure_without_rewriting_raw_result():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="trying",
            tool_calls=[ToolCallRequest(id="c1", name="environment_step", arguments={})],
        ),
        LLMResponse(content="stopping", tool_calls=[], usage={}),
    ])
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="指令错误：没有这个命令")

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "perform the task"}],
        tools=tools,
        model="test-model",
        max_iterations=2,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    tool_message = next(message for message in result.messages if message.get("role") == "tool")
    assert _split_tool_step_label(tool_message["content"])[1] == "指令错误：没有这个命令"
    assert result.tool_events[0]["status"] == "error"
    assert result.run_state is not None
    assert result.run_state.last_failure_kind == "invalid_action"
    assert result.task_outcome == "unverified"


@pytest.mark.asyncio
async def test_runner_requires_terminal_evidence_for_succeeded_task_outcome():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="verifying",
            tool_calls=[ToolCallRequest(id="c1", name="verify", arguments={})],
        ),
        LLMResponse(content="verified", tool_calls=[], usage={}),
    ])
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value={
        "status": "ok",
        "terminal_outcome": "completed",
        "evidence_refs": ["artifact:result"],
    })

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "perform the task"}],
        tools=tools,
        model="test-model",
        max_iterations=2,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert result.task_outcome == "succeeded"
    assert result.run_state is not None
    assert result.run_state.task_outcome == "succeeded"


@pytest.mark.asyncio
async def test_completion_contract_defers_final_until_structured_terminal_evidence():
    from sn_agent.runtime.completion_contract import CompletionContract
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="analysis complete", tool_calls=[], usage={}),
        LLMResponse(
            content="verifying",
            tool_calls=[ToolCallRequest(id="c1", name="verify", arguments={})],
        ),
        LLMResponse(content="verified result", tool_calls=[], usage={}),
    ])
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value={
        "status": "ok",
        "terminal_outcome": "completed",
        "state": {"opaque": "terminal"},
        "evidence_refs": ["artifact:result"],
    })
    contract = CompletionContract(requires_terminal_evidence=True)

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "continue until done"}],
        tools=tools,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        completion_contract=contract,
    ))

    assert provider.chat_with_retry.await_count == 3
    assert tools.execute.await_count == 1
    assert result.final_content == "verified result"
    assert result.task_outcome == "succeeded"
    assert _provider_saw_text(provider, "[Completion contract]")
    assert not any(
        "[Completion contract]" in str(message.get("content", ""))
        for message in result.messages
    )


@pytest.mark.asyncio
async def test_runner_projects_observed_objective_state_through_callback():
    from sn_agent.runtime.completion_contract import CompletionContract
    from sn_agent.runtime.runner import AgentRunner, AgentRunSpec

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="execute",
            tool_calls=[ToolCallRequest(id="c1", name="environment_step", arguments={})],
        ),
        LLMResponse(content="verified", tool_calls=[], usage={}),
    ])
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value={
        "status": "ok",
        "state": {"account_created": True, "exp": 20_000},
        "evidence_refs": ["step:1"],
    })
    contract = CompletionContract.from_task_text("创建一个账号，将经验积累到2万")
    assert contract is not None
    snapshots: list[list[dict]] = []

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "创建一个账号，将经验积累到2万"}],
        tools=tools,
        model="test-model",
        max_iterations=2,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        completion_contract=contract,
        objective_update_callback=lambda current: snapshots.append(
            [item.to_dict() for item in current.criteria]
        ),
    ))

    assert result.task_outcome == "succeeded"
    assert len(snapshots) == 1
    assert all(item["satisfied"] for item in snapshots[0])
    assert all(item["evidence_refs"] == ["step:1"] for item in snapshots[0])


@pytest.mark.asyncio
async def test_unparsed_tool_markup_is_repaired_instead_of_accepted_as_final():
    from sn_agent.runtime.completion_contract import CompletionContract
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content=(
                '<function=read_file>\n<parameter=path>x.py</parameter>\n</function>'
            ),
            tool_calls=[],
            usage={},
        ),
        LLMResponse(
            content="verify",
            tool_calls=[ToolCallRequest(id="v1", name="verify", arguments={})],
        ),
        LLMResponse(content="verified result", tool_calls=[], usage={}),
    ])
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value={
        "status": "ok",
        "terminal_outcome": "completed",
        "state": {"phase": "terminal"},
        "evidence_refs": ["artifact:result"],
    })
    contract = CompletionContract(requires_terminal_evidence=True)

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "complete it"}],
        tools=tools,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        completion_contract=contract,
    ))

    assert result.final_content == "verified result"
    assert tools.execute.await_count == 1
    assert _provider_saw_text(provider, "[Tool call format repair]")


@pytest.mark.asyncio
async def test_runner_drops_empty_tool_name_but_executes_valid_sibling():
    from sn_agent.runtime.runner import AgentRunner, AgentRunSpec

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="run", tool_calls=[
            ToolCallRequest(id="bad", name="", arguments={}),
            ToolCallRequest(id="good", name="exec", arguments={"command": "check"}),
        ]),
        LLMResponse(content="done", tool_calls=[], usage={}),
    ])
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="checked")

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "run check"}],
        tools=tools,
        model="test-model",
        max_iterations=2,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    tools.execute.assert_awaited_once_with("exec", {"command": "check"})
    assert result.tools_used == ["exec"]
    assert all(event["name"] for event in result.tool_events)


@pytest.mark.asyncio
async def test_runner_repairs_response_containing_only_empty_tool_name():
    from sn_agent.runtime.runner import AgentRunner, AgentRunSpec

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="",
            tool_calls=[ToolCallRequest(id="bad", name="", arguments={})],
        ),
        LLMResponse(content="recovered", tool_calls=[], usage={}),
    ])
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock()

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "do task"}],
        tools=tools,
        model="test-model",
        max_iterations=2,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    tools.execute.assert_not_awaited()
    assert result.final_content == "recovered"
    assert _provider_saw_text(provider, "empty tool name")


@pytest.mark.asyncio
async def test_pending_verification_candidate_defers_final_and_requests_execution():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner
    from sn_agent.runtime.verification import VerificationQueue

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="found candidate",
            tool_calls=[ToolCallRequest(id="c1", name="inspect", arguments={})],
        ),
        LLMResponse(content="done without replay", tool_calls=[], usage={}),
        LLMResponse(
            content="replaying",
            tool_calls=[ToolCallRequest(id="c2", name="replay", arguments={})],
        ),
        LLMResponse(content="verified", tool_calls=[], usage={}),
    ])
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=[
        {
            "status": "ok",
            "verification_candidate": {
                "id": "known-good",
                "claim": "recording reaches terminal",
                "next_action": "replay recording in fresh environment",
                "estimated_cost": 1,
            },
        },
        {
            "status": "ok",
            "terminal_outcome": "completed",
            "evidence_refs": ["artifact:fresh-replay"],
        },
    ])
    queue = VerificationQueue()

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "perform task"}],
        tools=tools,
        model="test-model",
        max_iterations=4,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        verification_queue=queue,
    ))

    assert provider.chat_with_retry.await_count == 4
    assert tools.execute.await_count == 2
    assert queue.pending() == []
    assert result.final_content == "verified"
    assert _provider_saw_text(provider, "[Verification priority]")


@pytest.mark.asyncio
async def test_execute_to_completion_task_blocks_unbound_exploration_then_allows_bound_action():
    from sn_agent.runtime.completion_contract import CompletionContract
    from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
    from sn_agent.runtime.verification import VerificationQueue

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="inspect", tool_calls=[ToolCallRequest(
            id="r1", name="read_file", arguments={"path": "a.py"},
        )]),
        LLMResponse(content="inspect", tool_calls=[ToolCallRequest(
            id="r2", name="read_file", arguments={"path": "b.py"},
        )]),
        # This would previously keep the investigation alive indefinitely.
        LLMResponse(content="inspect", tool_calls=[ToolCallRequest(
            id="r3", name="exec", arguments={"command": "inspect-more"},
        )]),
        LLMResponse(content="commit", tool_calls=[ToolCallRequest(
            id="v1", name="verification", arguments={
                "action": "register",
                "candidate_id": "run-check",
                "claim": "the concrete action reaches the target",
                "next_action": "run the concrete check",
                "tool_name": "exec",
                "tool_arguments": {"command": "run-check"},
            },
        )]),
        LLMResponse(content="execute", tool_calls=[ToolCallRequest(
            id="e1", name="exec", arguments={"command": "run-check"},
        )]),
        LLMResponse(content="verified completion", tool_calls=[]),
    ])
    queue = VerificationQueue()

    async def execute(name, arguments):
        if name == "verification":
            candidate = queue.register(arguments)
            return {
                "status": "ok",
                "verification_candidate": candidate.to_dict(),
            }
        if name == "exec" and arguments.get("command") == "run-check":
            return {
                "status": "ok",
                "terminal_outcome": "completed",
                "state": {"phase": "terminal"},
                "evidence_refs": ["trace:run-check"],
            }
        return f"opaque result from {arguments}"

    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=execute)
    contract = CompletionContract(requires_terminal_evidence=True)

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "please complete the task"}],
        tools=tools,
        model="test-model",
        max_iterations=6,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        completion_contract=contract,
        verification_queue=queue,
        execution_commitment_threshold=2,
    ))

    # 纪律降级为提醒后，此前被拦下的探索照常执行（多出一次调用），
    # 提醒随结果一起注入而不是替换结果。
    assert tools.execute.await_count == 5
    assert any(
        call.args == ("exec", {"command": "inspect-more"})
        for call in tools.execute.await_args_list
    )
    assert result.final_content == "verified completion"
    assert result.task_outcome == "succeeded"
    assert _provider_saw_text(
        provider,
        "[Open-task progress checkpoint]",
    ), "the evidence-bearing progress diagnosis should outrank generic advice"


@pytest.mark.asyncio
async def test_armed_commitment_gate_executes_live_poll_and_rejects_sibling_exploration():
    from sn_agent.runtime.completion_contract import CompletionContract
    from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
    from sn_agent.runtime.verification import VerificationQueue

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="start", tool_calls=[ToolCallRequest(
            id="start", name="exec", arguments={"command": "python3 -u worker.py"},
        )]),
        LLMResponse(content="poll and reread", tool_calls=[
            ToolCallRequest(
                id="poll", name="write_stdin",
                arguments={"process_id": "proc-live", "wait_ms": 3000},
            ),
            ToolCallRequest(id="read", name="read_file", arguments={"path": "worker.py"}),
        ]),
        LLMResponse(content="verified", tool_calls=[]),
    ])

    async def execute(name, arguments):
        if name == "exec":
            return {
                "process_id": "proc-live", "status": "running",
                "output": "(no new output)",
            }
        if name == "write_stdin":
            return {
                "process_id": "proc-live", "status": "exited", "exit_code": 0,
                "state": {"phase": "terminal"},
                "terminal_outcome": "completed",
                "evidence_refs": ["step:2"],
            }
        raise AssertionError(f"unexpected execution: {name} {arguments}")

    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=execute)

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "complete it"}],
        tools=tools,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        completion_contract=CompletionContract(requires_terminal_evidence=True),
        verification_queue=VerificationQueue(),
        execution_commitment_threshold=1,
    ))

    # 同批里的无关探索不再被替换成拒发文本，而是照常执行；纪律以 user 提醒注入。
    assert [call.args[0] for call in tools.execute.await_args_list] == [
        "exec", "write_stdin", "read_file",
    ]
    assert result.final_content == "verified"
    assert any(
        event["name"] == "execution_commitment_gate" and event["status"] == "advisory"
        for event in result.tool_events
    )
    assert _provider_saw_text(provider, "[Execution advisory]")


@pytest.mark.asyncio
async def test_finished_execution_allows_bounded_read_edit_retry_recovery():
    from sn_agent.runtime.completion_contract import CompletionContract
    from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
    from sn_agent.runtime.verification import VerificationQueue

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="run", tool_calls=[ToolCallRequest(
            id="run1", name="exec", arguments={"command": "python3 -u worker.py"},
        )]),
        LLMResponse(content="diagnose", tool_calls=[ToolCallRequest(
            id="read", name="read_file", arguments={"path": "worker.py"},
        )]),
        LLMResponse(content="repair", tool_calls=[ToolCallRequest(
            id="edit", name="edit_file",
            arguments={"path": "worker.py", "old_text": "bad", "new_text": "good"},
        )]),
        LLMResponse(content="retry", tool_calls=[ToolCallRequest(
            id="run2", name="exec", arguments={"command": "python3 -u worker.py"},
        )]),
        LLMResponse(content="verified", tool_calls=[]),
    ])
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=[
        {
            "process_id": "proc-failed", "status": "exited", "exit_code": 0,
            "output": "password prompt was not handled",
        },
        "source with bad password handler",
        "updated worker.py",
        {
            "status": "exited", "exit_code": 0,
            "output": '{"terminal_outcome":"completed","state":{"phase":"terminal"},'
            '"evidence_refs":["step:4"]}',
        },
    ])

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "complete it"}],
        tools=tools,
        model="test-model",
        max_iterations=5,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        completion_contract=CompletionContract(requires_terminal_evidence=True),
        verification_queue=VerificationQueue(),
        execution_commitment_threshold=1,
    ))

    assert tools.execute.await_count == 4
    assert result.task_outcome == "succeeded"
    assert result.final_content == "verified"
    assert not any(
        "Execution commitment required" in str(message.get("content", ""))
        for message in result.messages
    )


@pytest.mark.asyncio
async def test_failed_bound_edit_allows_read_for_corrected_retry():
    """Regression for register -> old_text mismatch -> blocked read livelock."""

    from sn_agent.runtime.completion_contract import CompletionContract
    from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
    from sn_agent.runtime.verification import VerificationQueue

    queue = VerificationQueue()
    edit_arguments = {
        "path": "worker.py", "old_text": "stale block", "new_text": "fixed block",
    }
    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="inspect", tool_calls=[ToolCallRequest(
            id="r1", name="read_file", arguments={"path": "other.py"},
        )]),
        LLMResponse(content="bind edit", tool_calls=[ToolCallRequest(
            id="v1", name="verification", arguments={
                "action": "register", "candidate_id": "fix-password",
                "claim": "the edit fixes password handling",
                "next_action": "apply the exact edit",
                "tool_name": "edit_file", "tool_arguments": edit_arguments,
            },
        )]),
        LLMResponse(content="edit", tool_calls=[ToolCallRequest(
            id="e1", name="edit_file", arguments=edit_arguments,
        )]),
        LLMResponse(content="read current source", tool_calls=[ToolCallRequest(
            id="r2", name="read_file", arguments={"path": "worker.py"},
        )]),
    ])

    async def execute(name, arguments):
        if name == "verification":
            candidate = queue.register(arguments)
            return {"status": "ok", "verification_candidate": candidate.to_dict()}
        if name == "edit_file":
            return "Error: old_text not found in worker.py. Copy exact text and retry."
        if arguments.get("path") == "worker.py":
            return "current source with the actual password handler"
        return "opaque inspection"

    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=execute)

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "fix the task"}],
        tools=tools,
        model="test-model",
        max_iterations=4,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        completion_contract=CompletionContract(requires_terminal_evidence=True),
        verification_queue=queue,
        execution_commitment_threshold=1,
    ))

    assert [call.args[0] for call in tools.execute.await_args_list] == [
        "read_file", "verification", "edit_file", "read_file",
    ]
    assert queue.pending() == []
    read_event = [event for event in result.tool_events if event["name"] == "read_file"][-1]
    assert read_event["status"] == "ok"
    assert not any(
        message.get("name") == "read_file"
        and "Execution commitment required" in str(message.get("content", ""))
        for message in result.messages
    )
    assert any(
        "automatically rejected" in str(message.get("content", ""))
        and "bounded recovery window" in str(message.get("content", ""))
        for call in provider.chat_with_retry.await_args_list
        for message in call.kwargs.get("messages", [])
    )


@pytest.mark.asyncio
async def test_runner_normalizes_nested_object_before_commitment_gate():
    from sn_agent.runtime.completion_contract import CompletionContract
    from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
    from sn_agent.runtime.verification import VerificationQueue
    from sn_agent.tools.implementations.verification import VerificationTool

    class ProbeTool(Tool):
        @property
        def name(self):
            return "probe"

        @property
        def description(self):
            return "probe"

        @property
        def parameters(self):
            return {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            return "opaque probe"

    queue = VerificationQueue()
    tools = ToolRegistry()
    tools.register(ProbeTool())
    tools.register(VerificationTool(queue))
    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="inspect", tool_calls=[
            ToolCallRequest(id="p1", name="probe", arguments={}),
        ]),
        LLMResponse(content="bind", tool_calls=[ToolCallRequest(
            id="v1", name="verification", arguments={
                "action": "register",
                "claim": "read source reveals defect",
                "next_action": "read the source",
                "tool_name": "read_file",
                "tool_arguments": '{"path":"worker.py"}',
            },
        )]),
    ])

    await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "complete it"}],
        tools=tools,
        model="test-model",
        max_iterations=2,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        completion_contract=CompletionContract(requires_terminal_evidence=True),
        verification_queue=queue,
        execution_commitment_threshold=1,
    ))

    candidate = queue.pending()[0]
    assert candidate.tool_name == "read_file"
    assert candidate.tool_arguments == {"path": "worker.py"}


@pytest.mark.asyncio
async def test_failed_commitment_can_end_with_evidence_backed_negative_terminal():
    from sn_agent.runtime.completion_contract import CompletionContract
    from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
    from sn_agent.runtime.verification import VerificationQueue

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="inspect", tool_calls=[ToolCallRequest(
            id="r1", name="read_file", arguments={"path": "config"},
        )]),
        LLMResponse(content="commit", tool_calls=[ToolCallRequest(
            id="v1", name="verification", arguments={
                "action": "register", "candidate_id": "run",
                "claim": "runtime can start", "next_action": "run runtime",
                "tool_name": "exec", "tool_arguments": {"command": "run"},
            },
        )]),
        LLMResponse(content="execute", tool_calls=[ToolCallRequest(
            id="e1", name="exec", arguments={"command": "run"},
        )]),
        LLMResponse(content="report blocker", tool_calls=[ToolCallRequest(
            id="t1", name="verification", arguments={
                "action": "report_terminal", "terminal_outcome": "blocked",
                "resolution": "required runtime resource is missing",
                "evidence_refs": ["step:3"],
            },
        )]),
        LLMResponse(content="task blocked by missing runtime resource", tool_calls=[]),
    ])
    queue = VerificationQueue()

    async def execute(name, arguments):
        if name == "verification" and arguments.get("action") == "register":
            candidate = queue.register(arguments)
            return {"status": "ok", "verification_candidate": candidate.to_dict()}
        if name == "verification":
            return {
                "status": "ok", "terminal_outcome": "blocked",
                "summary": arguments["resolution"],
                "evidence_refs": arguments["evidence_refs"],
            }
        if name == "exec":
            return {
                "status": "exited", "exit_code": 2,
                "output": "required runtime resource is missing",
            }
        return "opaque configuration"

    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=execute)
    contract = CompletionContract(requires_terminal_evidence=True)

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "complete the action task"}],
        tools=tools,
        model="test-model",
        max_iterations=5,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        completion_contract=contract,
        verification_queue=queue,
        execution_commitment_threshold=1,
        execution_failure_budget=1,
    ))

    assert contract.terminal_failure
    assert result.task_outcome == "failed"
    assert result.final_content == "task blocked by missing runtime resource"


@pytest.mark.asyncio
async def test_runner_calls_hooks_in_order():
    from sn_agent.runtime.hook import AgentHook, AgentHookContext
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = {"n": 0}
    events: list[tuple] = []

    async def chat_with_retry(**kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(
                content="thinking",
                tool_calls=[ToolCallRequest(id="call_1", name="list_dir", arguments={"path": "."})],
            )
        return LLMResponse(content="done", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="tool result")

    class RecordingHook(AgentHook):
        async def before_iteration(self, context: AgentHookContext) -> None:
            events.append(("before_iteration", context.iteration))

        async def before_execute_tools(self, context: AgentHookContext) -> None:
            events.append((
                "before_execute_tools",
                context.iteration,
                [tc.name for tc in context.tool_calls],
            ))

        async def after_iteration(self, context: AgentHookContext) -> None:
            events.append((
                "after_iteration",
                context.iteration,
                context.final_content,
                list(context.tool_results),
                list(context.tool_events),
                context.stop_reason,
            ))

        def finalize_content(self, context: AgentHookContext, content: str | None) -> str | None:
            events.append(("finalize_content", context.iteration, content))
            return content.upper() if content else content

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[],
        tools=tools,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        hook=RecordingHook(),
    ))

    assert result.final_content == "DONE"
    assert events == [
        ("before_iteration", 0),
        ("before_execute_tools", 0, ["list_dir"]),
        (
            "after_iteration",
            0,
            None,
            ["tool result"],
            [{"name": "list_dir", "status": "ok", "detail": "tool result"}],
            None,
        ),
        ("before_iteration", 1),
        ("finalize_content", 1, "done"),
        ("after_iteration", 1, "DONE", [], [], "completed"),
    ]


@pytest.mark.asyncio
async def test_runner_streaming_hook_receives_deltas_and_end_signal():
    from sn_agent.runtime.hook import AgentHook, AgentHookContext
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    streamed: list[str] = []
    endings: list[bool] = []

    async def chat_stream_with_retry(*, on_content_delta, **kwargs):
        await on_content_delta("he")
        await on_content_delta("llo")
        return LLMResponse(content="hello", tool_calls=[], usage={})

    provider.chat_stream_with_retry = chat_stream_with_retry
    provider.chat_with_retry = AsyncMock()
    tools = MagicMock()
    tools.get_definitions.return_value = []

    class StreamingHook(AgentHook):
        def wants_streaming(self) -> bool:
            return True

        async def on_stream(self, context: AgentHookContext, delta: str) -> None:
            streamed.append(delta)

        async def on_stream_end(self, context: AgentHookContext, *, resuming: bool) -> None:
            endings.append(resuming)

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[],
        tools=tools,
        model="test-model",
        max_iterations=1,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        hook=StreamingHook(),
    ))

    assert result.final_content == "hello"
    assert streamed == ["he", "llo"]
    assert endings == [False]
    provider.chat_with_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_runner_returns_max_iterations_fallback():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(return_value=LLMResponse(
        content="still working",
        tool_calls=[ToolCallRequest(id="call_1", name="list_dir", arguments={"path": "."})],
    ))
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="tool result")

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[],
        tools=tools,
        model="test-model",
        max_iterations=2,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert result.stop_reason == "max_iterations"
    assert result.final_content == (
        "I reached the maximum number of tool call iterations (2) "
        "without completing the task. You can try breaking the task into smaller steps."
    )
    assert result.messages[-1]["role"] == "assistant"
    assert result.messages[-1]["content"] == result.final_content

@pytest.mark.asyncio
async def test_runner_returns_structured_tool_error():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(return_value=LLMResponse(
        content="working",
        tool_calls=[ToolCallRequest(id="call_1", name="list_dir", arguments={})],
    ))
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=RuntimeError("boom"))

    runner = AgentRunner(provider)

    result = await runner.run(AgentRunSpec(
        initial_messages=[],
        tools=tools,
        model="test-model",
        max_iterations=2,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        fail_on_tool_error=True,
    ))

    assert result.stop_reason == "tool_error"
    assert result.error == "Error: RuntimeError: boom"
    assert result.tool_events == [
        {"name": "list_dir", "status": "error", "detail": "boom"}
    ]


@pytest.mark.asyncio
async def test_runner_persists_large_tool_results_for_follow_up_calls(tmp_path):
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    captured_second_call: list[dict] = []
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(
                content="working",
                tool_calls=[ToolCallRequest(id="call_big", name="list_dir", arguments={"path": "."})],
                usage={"prompt_tokens": 5, "completion_tokens": 3},
            )
        captured_second_call[:] = messages
        return LLMResponse(content="done", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="x" * 20_000)

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "do task"}],
        tools=tools,
        model="test-model",
        max_iterations=2,
        workspace=tmp_path,
        session_key="test:runner",
        max_tool_result_chars=2048,
    ))

    assert result.final_content == "done"
    tool_message = next(msg for msg in captured_second_call if msg.get("role") == "tool")
    assert "[tool output persisted]" in tool_message["content"]
    assert "tool-results" in tool_message["content"]
    assert (tmp_path / ".sn_agent" / "tool-results" / "test_runner" / "call_big.txt").exists()


@pytest.mark.asyncio
async def test_runner_keeps_unbounded_tool_results_in_memory_without_spill_files(tmp_path):
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    captured_second_call: list[dict] = []
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(
                content="working",
                tool_calls=[ToolCallRequest(id="call_big", name="list_dir", arguments={"path": "."})],
            )
        captured_second_call[:] = messages
        return LLMResponse(content="done", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    payload = "x" * 20_000
    tools.execute = AsyncMock(return_value=payload)

    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "do task"}],
        tools=tools,
        model="test-model",
        max_iterations=2,
        workspace=tmp_path,
        session_key="task-memory:test",
        max_tool_result_chars=None,
    ))

    assert result.final_content == "done"
    tool_message = next(msg for msg in captured_second_call if msg.get("role") == "tool")
    assert tool_message["content"].endswith(payload)
    assert not (tmp_path / ".sn_agent" / "tool-results").exists()


def test_persist_tool_result_prunes_old_session_buckets(tmp_path):
    from sn_agent.utils.helpers import maybe_persist_tool_result

    root = tmp_path / ".sn_agent" / "tool-results"
    old_bucket = root / "old_session"
    recent_bucket = root / "recent_session"
    old_bucket.mkdir(parents=True)
    recent_bucket.mkdir(parents=True)
    (old_bucket / "old.txt").write_text("old", encoding="utf-8")
    (recent_bucket / "recent.txt").write_text("recent", encoding="utf-8")

    stale = time.time() - (8 * 24 * 60 * 60)
    os.utime(old_bucket, (stale, stale))
    os.utime(old_bucket / "old.txt", (stale, stale))

    persisted = maybe_persist_tool_result(
        tmp_path,
        "current:session",
        "call_big",
        "x" * 5000,
        max_chars=64,
    )

    assert "[tool output persisted]" in persisted
    assert not old_bucket.exists()
    assert recent_bucket.exists()
    assert (root / "current_session" / "call_big.txt").exists()


def test_persist_tool_result_leaves_no_temp_files(tmp_path):
    from sn_agent.utils.helpers import maybe_persist_tool_result

    root = tmp_path / ".sn_agent" / "tool-results"
    maybe_persist_tool_result(
        tmp_path,
        "current:session",
        "call_big",
        "x" * 5000,
        max_chars=64,
    )

    assert (root / "current_session" / "call_big.txt").exists()
    assert list((root / "current_session").glob("*.tmp")) == []


def test_persist_tool_result_logs_cleanup_failures(monkeypatch, tmp_path):
    from sn_agent.utils.helpers import maybe_persist_tool_result

    warnings: list[str] = []

    monkeypatch.setattr(
        "sn_agent.utils.helpers._cleanup_tool_result_buckets",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("busy")),
    )
    monkeypatch.setattr(
        "sn_agent.utils.helpers.logger.warning",
        lambda message, *args: warnings.append(message.format(*args)),
    )

    persisted = maybe_persist_tool_result(
        tmp_path,
        "current:session",
        "call_big",
        "x" * 5000,
        max_chars=64,
    )

    assert "[tool output persisted]" in persisted
    assert warnings and "Failed to clean stale tool result buckets" in warnings[0]


@pytest.mark.asyncio
async def test_runner_replaces_empty_tool_result_with_marker():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    captured_second_call: list[dict] = []
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(
                content="working",
                tool_calls=[ToolCallRequest(id="call_1", name="noop", arguments={})],
                usage={},
            )
        captured_second_call[:] = messages
        return LLMResponse(content="done", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="")

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "do task"}],
        tools=tools,
        model="test-model",
        max_iterations=2,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert result.final_content == "done"
    tool_message = next(msg for msg in captured_second_call if msg.get("role") == "tool")
    assert _split_tool_step_label(tool_message["content"])[1] == "(noop completed with no output)"


@pytest.mark.asyncio
async def test_runner_uses_raw_messages_when_context_governance_fails():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    captured_messages: list[dict] = []

    async def chat_with_retry(*, messages, **kwargs):
        captured_messages[:] = messages
        return LLMResponse(content="done", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    initial_messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "hello"},
    ]

    runner = AgentRunner(provider)
    runner._snip_history = MagicMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
    result = await runner.run(AgentRunSpec(
        initial_messages=initial_messages,
        tools=tools,
        model="test-model",
        max_iterations=1,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert result.final_content == "done"
    assert captured_messages == initial_messages


@pytest.mark.asyncio
async def test_runner_retries_empty_final_response_with_summary_prompt():
    """Empty responses get 2 silent retries before finalization kicks in."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    calls: list[dict] = []

    async def chat_with_retry(*, messages, tools=None, **kwargs):
        calls.append({"messages": messages, "tools": tools})
        if len(calls) <= 2:
            return LLMResponse(
                content=None,
                tool_calls=[],
                usage={"prompt_tokens": 5, "completion_tokens": 1},
            )
        return LLMResponse(
            content="final answer",
            tool_calls=[],
            usage={"prompt_tokens": 3, "completion_tokens": 7},
        )

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "do task"}],
        tools=tools,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert result.final_content == "final answer"
    # 2 silent retries (iterations 0,1) + finalization on iteration 1
    assert len(calls) == 3
    assert calls[0]["tools"] is not None
    assert calls[1]["tools"] is not None
    assert calls[2]["tools"] is None
    assert result.usage["prompt_tokens"] == 13
    assert result.usage["completion_tokens"] == 9


@pytest.mark.asyncio
async def test_runner_uses_specific_message_after_empty_finalization_retry():
    """After silent retries + finalization all return empty, stop_reason is empty_final_response."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner
    from sn_agent.utils.runtime import EMPTY_FINAL_RESPONSE_MESSAGE

    provider = MagicMock()

    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(content=None, tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "do task"}],
        tools=tools,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert result.final_content == EMPTY_FINAL_RESPONSE_MESSAGE
    assert result.stop_reason == "empty_final_response"


@pytest.mark.asyncio
async def test_runner_empty_response_does_not_break_tool_chain():
    """An empty intermediate response must not kill an ongoing tool chain.

    Sequence: tool_call → empty → tool_call → final text.
    The runner should recover via silent retry and complete normally.
    """
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = 0

    async def chat_with_retry(*, messages, tools=None, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return LLMResponse(
                content=None,
                tool_calls=[ToolCallRequest(id="tc1", name="read_file", arguments={"path": "a.txt"})],
                usage={"prompt_tokens": 10, "completion_tokens": 5},
            )
        if call_count == 2:
            return LLMResponse(content=None, tool_calls=[], usage={"prompt_tokens": 10, "completion_tokens": 1})
        if call_count == 3:
            return LLMResponse(
                content=None,
                tool_calls=[ToolCallRequest(id="tc2", name="read_file", arguments={"path": "b.txt"})],
                usage={"prompt_tokens": 10, "completion_tokens": 5},
            )
        return LLMResponse(
            content="Here are the results.",
            tool_calls=[],
            usage={"prompt_tokens": 10, "completion_tokens": 10},
        )

    provider.chat_with_retry = chat_with_retry
    provider.chat_stream_with_retry = chat_with_retry

    async def fake_tool(name, args, **kw):
        return "file content"

    tool_registry = MagicMock()
    tool_registry.get_definitions.return_value = [{"type": "function", "function": {"name": "read_file"}}]
    tool_registry.execute = AsyncMock(side_effect=fake_tool)

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "read both files"}],
        tools=tool_registry,
        model="test-model",
        max_iterations=10,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert result.final_content == "Here are the results."
    assert result.stop_reason == "completed"
    assert call_count == 4
    assert "read_file" in result.tools_used


def test_snip_history_drops_orphaned_tool_results_from_trimmed_slice(monkeypatch):
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    tools = MagicMock()
    tools.get_definitions.return_value = []
    runner = AgentRunner(provider)
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "old user"},
        {
            "role": "assistant",
            "content": "tool call",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "tool output"},
        {"role": "assistant", "content": "after tool"},
    ]
    spec = AgentRunSpec(
        initial_messages=messages,
        tools=tools,
        model="test-model",
        max_iterations=1,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        context_window_tokens=2000,
        context_block_limit=100,
    )

    monkeypatch.setattr(
        "sn_agent.runtime.context_budget.estimate_context_tokens",
        lambda _provider, _model, prompt_messages, _tools: (
            500 if prompt_messages else 0,
            None,
        ),
    )
    token_sizes = {
        "old user": 120,
        "tool call": 120,
        "tool output": 40,
        "after tool": 40,
        "system": 0,
    }
    monkeypatch.setattr(
        "sn_agent.runtime.runner.estimate_message_tokens",
        lambda msg: token_sizes.get(str(msg.get("content")), 40),
    )

    trimmed = runner._snip_history(spec, messages)

    assert [message["role"] for message in trimmed] == [
        "system",
        "user",
        "assistant",
    ]
    assert trimmed[-1]["content"] == "after tool"
    assert all(message.get("role") != "tool" for message in trimmed)


def test_snip_history_fails_closed_when_output_equals_context_window(monkeypatch):
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    tools = MagicMock()
    tools.get_definitions.return_value = []
    runner = AgentRunner(provider)
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        *[
            {"role": "assistant", "content": f"old-{idx}"}
            for idx in range(20)
        ],
    ]
    spec = AgentRunSpec(
        initial_messages=messages,
        tools=tools,
        model="test-model",
        max_iterations=1,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        context_window_tokens=65_536,
        context_block_limit=None,
        max_tokens=65_536,
    )
    monkeypatch.setattr(
        "sn_agent.runtime.context_budget.estimate_context_tokens",
        lambda _provider, _model, prompt_messages, _tools: (
            100_000 if prompt_messages else 0,
            None,
        ),
    )
    monkeypatch.setattr(
        "sn_agent.runtime.runner.estimate_message_tokens",
        lambda _message: 5000,
    )

    trimmed = runner._snip_history(spec, messages)

    assert 1 < len(trimmed) < len(messages)
    assert any(message.get("role") == "user" for message in trimmed)


def test_context_governance_preserves_provider_replay_state():
    from sn_agent.runtime.runner import AgentRunner, AgentRunSpec

    provider = MagicMock()
    tools = MagicMock()
    tools.get_definitions.return_value = []
    runner = AgentRunner(provider)
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "opaque-replay-state",
            "thinking_blocks": [{"type": "thinking", "signature": "sig"}],
            "tool_calls": [{"id": "c1"}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    spec = AgentRunSpec(
        initial_messages=messages,
        tools=tools,
        model="test",
        max_iterations=1,
        max_tool_result_chars=10_000,
        context_window_tokens=100_000,
    )

    governed = runner._snip_history(spec, messages)

    assert governed[2]["reasoning_content"] == "opaque-replay-state"
    assert governed[2]["thinking_blocks"] == [
        {"type": "thinking", "signature": "sig"}
    ]


def test_request_output_is_clamped_to_remaining_context(monkeypatch):
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    tools = MagicMock()
    tools.get_definitions.return_value = []
    runner = AgentRunner(provider)
    spec = AgentRunSpec(
        initial_messages=[],
        tools=tools,
        model="test-model",
        max_iterations=1,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        context_window_tokens=65_536,
        max_tokens=65_536,
    )
    monkeypatch.setattr(
        "sn_agent.runtime.context_budget.estimate_context_tokens",
        lambda *_args, **_kwargs: (40_000, "test"),
    )

    kwargs = runner._build_request_kwargs(
        spec,
        [{"role": "user", "content": "task"}],
        tools=[],
    )

    assert kwargs["max_tokens"] == 16_384
    assert runner._context_output_reserve(spec) == 16_384
    assert runner._context_input_budget(spec) == 47_842  # output reserve + shared 2% margin


@pytest.mark.parametrize("large_field", ["content", "provider_state", "reasoning_content"])
def test_request_budget_counts_provider_view_for_memory_runs(large_field):
    from copy import deepcopy

    from sn_agent.runtime.context_budget import estimate_context_tokens
    from sn_agent.runtime.providers.openai_compat_provider import OpenAICompatProvider
    from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
    from sn_agent.utils.helpers import estimate_prompt_tokens

    provider = OpenAICompatProvider(api_key="offline", api_base="http://localhost:1/v1")
    runner = AgentRunner(provider)
    assistant = {
        "role": "assistant", "content": "",
        "tool_calls": [{"id": "call1", "type": "function", "function": {
            "name": "write_file", "arguments": '{"path":"memory.md","content":"fact"}',
        }}],
    }
    payload = "omitted " * 70_000
    assistant[large_field] = {"opaque": payload} if large_field == "provider_state" else payload
    messages = [
        {"role": "system", "content": "Curate task memory."},
        {"role": "user", "content": "Remember a short fact."},
        assistant,
        {"role": "tool", "tool_call_id": "call1", "name": "write_file", "content": "ok"},
    ]
    original = deepcopy(messages)
    spec = AgentRunSpec(
        initial_messages=messages, tools=ToolRegistry(), model="glm5.3-flash-b30t",
        max_iterations=None, max_tool_result_chars=None,
        max_tokens=128_000, context_window_tokens=65_536,
    )
    assert estimate_prompt_tokens(messages, []) > spec.context_window_tokens
    if large_field == "reasoning_content":
        # Replay reasoning is transmitted and must still count against the window.
        with pytest.raises(ValueError, match="could not fit"):
            runner._build_request_kwargs(spec, messages, tools=[])
    else:
        governed = runner._snip_history(spec, messages, tools=[])
        assert governed == original
        assert estimate_context_tokens(provider, spec.model, governed, [])[0] < 1000
        kwargs = runner._build_request_kwargs(spec, governed, tools=[])
        assert kwargs["max_tokens"] == 16_384
    assert messages == original


@pytest.mark.asyncio
async def test_runner_keeps_going_when_tool_result_persistence_fails():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    captured_second_call: list[dict] = []
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(
                content="working",
                tool_calls=[ToolCallRequest(id="call_1", name="list_dir", arguments={"path": "."})],
                usage={"prompt_tokens": 5, "completion_tokens": 3},
            )
        captured_second_call[:] = messages
        return LLMResponse(content="done", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="tool result")

    runner = AgentRunner(provider)
    with patch("sn_agent.runtime.runner.maybe_persist_tool_result", side_effect=RuntimeError("disk full")):
        result = await runner.run(AgentRunSpec(
            initial_messages=[{"role": "user", "content": "do task"}],
            tools=tools,
            model="test-model",
            max_iterations=2,
            max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        ))

    assert result.final_content == "done"
    tool_message = next(msg for msg in captured_second_call if msg.get("role") == "tool")
    assert _split_tool_step_label(tool_message["content"])[1] == "tool result"


class _DelayTool(Tool):
    def __init__(
        self,
        name: str,
        *,
        delay: float,
        read_only: bool,
        shared_events: list[str],
        exclusive: bool = False,
    ):
        self._name = name
        self._delay = delay
        self._read_only = read_only
        self._shared_events = shared_events
        self._exclusive = exclusive

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._name

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}, "required": []}

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def exclusive(self) -> bool:
        return self._exclusive

    async def execute(self, **kwargs):
        self._shared_events.append(f"start:{self._name}")
        await asyncio.sleep(self._delay)
        self._shared_events.append(f"end:{self._name}")
        return self._name


@pytest.mark.asyncio
async def test_runner_batches_read_only_tools_before_exclusive_work():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    tools = ToolRegistry()
    shared_events: list[str] = []
    read_a = _DelayTool("read_a", delay=0.05, read_only=True, shared_events=shared_events)
    read_b = _DelayTool("read_b", delay=0.05, read_only=True, shared_events=shared_events)
    write_a = _DelayTool("write_a", delay=0.01, read_only=False, shared_events=shared_events)
    tools.register(read_a)
    tools.register(read_b)
    tools.register(write_a)

    runner = AgentRunner(MagicMock())
    await runner._execute_tools(
        AgentRunSpec(
            initial_messages=[],
            tools=tools,
            model="test-model",
            max_iterations=1,
            max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
            concurrent_tools=True,
        ),
        [
            ToolCallRequest(id="ro1", name="read_a", arguments={}),
            ToolCallRequest(id="ro2", name="read_b", arguments={}),
            ToolCallRequest(id="rw1", name="write_a", arguments={}),
        ],
        {},
    )

    assert shared_events[0:2] == ["start:read_a", "start:read_b"]
    assert "end:read_a" in shared_events and "end:read_b" in shared_events
    assert shared_events.index("end:read_a") < shared_events.index("start:write_a")
    assert shared_events.index("end:read_b") < shared_events.index("start:write_a")
    assert shared_events[-2:] == ["start:write_a", "end:write_a"]


@pytest.mark.asyncio
async def test_runner_does_not_batch_exclusive_read_only_tools():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    tools = ToolRegistry()
    shared_events: list[str] = []
    read_a = _DelayTool("read_a", delay=0.03, read_only=True, shared_events=shared_events)
    read_b = _DelayTool("read_b", delay=0.03, read_only=True, shared_events=shared_events)
    ddg_like = _DelayTool(
        "ddg_like",
        delay=0.01,
        read_only=True,
        shared_events=shared_events,
        exclusive=True,
    )
    tools.register(read_a)
    tools.register(ddg_like)
    tools.register(read_b)

    runner = AgentRunner(MagicMock())
    await runner._execute_tools(
        AgentRunSpec(
            initial_messages=[],
            tools=tools,
            model="test-model",
            max_iterations=1,
            max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
            concurrent_tools=True,
        ),
        [
            ToolCallRequest(id="ro1", name="read_a", arguments={}),
            ToolCallRequest(id="ddg1", name="ddg_like", arguments={}),
            ToolCallRequest(id="ro2", name="read_b", arguments={}),
        ],
        {},
    )

    assert shared_events[0] == "start:read_a"
    assert shared_events.index("end:read_a") < shared_events.index("start:ddg_like")
    assert shared_events.index("end:ddg_like") < shared_events.index("start:read_b")


@pytest.mark.asyncio
async def test_runner_blocks_repeated_external_fetches():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    captured_final_call: list[dict] = []
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        if call_count["n"] <= 3:
            return LLMResponse(
                content="working",
                tool_calls=[ToolCallRequest(id=f"call_{call_count['n']}", name="web_fetch", arguments={"url": "https://example.com"})],
                usage={},
            )
        captured_final_call[:] = messages
        return LLMResponse(content="done", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="page content")

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "research task"}],
        tools=tools,
        model="test-model",
        max_iterations=4,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert result.final_content == "done"
    assert tools.execute.await_count == 2
    blocked_tool_message = [
        msg for msg in captured_final_call
        if msg.get("role") == "tool" and msg.get("tool_call_id") == "call_3"
    ][0]
    assert "repeated external lookup blocked" in blocked_tool_message["content"]


@pytest.mark.asyncio
async def test_llm_error_does_not_terminate_and_degrades(monkeypatch):
    """当 LLM 持续返回 finish_reason='error' 时，runner 不得直接终止任务：
    先原样重试若干次，仍失败则降级（注入恢复提示）并继续，直到 max_iterations。
    原始错误内容绝不能污染会话 assistant 消息，只保留安全占位符。"""
    from sn_agent.runtime.runner import (
        AgentRunSpec,
        AgentRunner,
    )

    async def _fake_sleep(_delay):
        return None

    monkeypatch.setattr("sn_agent.runtime.runner.asyncio.sleep", _fake_sleep)

    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(return_value=LLMResponse(
        content="429 rate limit exceeded", finish_reason="error", tool_calls=[], usage={},
    ))
    tools = MagicMock()
    tools.get_definitions.return_value = []

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "hello"}],
        tools=tools,
        model="test-model",
        max_iterations=8,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    # 不再因 LLM error 直接终止：跑到 max_iterations 才停。
    assert result.stop_reason == "max_iterations"
    # 原始错误内容不得进入会话 assistant 消息，只保留占位符。
    assistant_msgs = [m for m in result.messages if m.get("role") == "assistant"]
    assert all("429" not in (m.get("content") or "") for m in assistant_msgs), \
        "Error content should not appear in session messages"
    # 降级分支确实执行过：恢复提示到达 provider，但不会永久污染历史。
    assert _provider_saw_text(provider, "[Recovery checkpoint]")
    assert all(
        "[Recovery checkpoint]" not in str(message.get("content", ""))
        for message in result.messages
    )


@pytest.mark.asyncio
async def test_runner_tool_error_sets_final_content():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()

    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(
            content="working",
            tool_calls=[ToolCallRequest(id="call_1", name="read_file", arguments={"path": "x"})],
            usage={},
        )

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=RuntimeError("boom"))

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "do task"}],
        tools=tools,
        model="test-model",
        max_iterations=1,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        fail_on_tool_error=True,
    ))

    assert result.final_content == "Error: RuntimeError: boom"
    assert result.stop_reason == "tool_error"


@pytest.mark.asyncio
async def test_runner_accumulates_usage_and_preserves_cached_tokens():
    """Runner should accumulate prompt/completion tokens across iterations
    and preserve cached_tokens from provider responses."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(
                content="thinking",
                tool_calls=[ToolCallRequest(id="call_1", name="read_file", arguments={"path": "x"})],
                usage={"prompt_tokens": 100, "completion_tokens": 10, "cached_tokens": 80},
            )
        return LLMResponse(
            content="done",
            tool_calls=[],
            usage={"prompt_tokens": 200, "completion_tokens": 20, "cached_tokens": 150},
        )

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="file content")

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "do task"}],
        tools=tools,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    # Usage should be accumulated across iterations
    assert result.usage["prompt_tokens"] == 300  # 100 + 200
    assert result.usage["completion_tokens"] == 30  # 10 + 20
    assert result.usage["cached_tokens"] == 230  # 80 + 150


@pytest.mark.asyncio
async def test_runner_passes_cached_tokens_to_hook_context():
    """Hook context.usage should contain cached_tokens."""
    from sn_agent.runtime.hook import AgentHook, AgentHookContext
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    captured_usage: list[dict] = []

    class UsageHook(AgentHook):
        async def after_iteration(self, context: AgentHookContext) -> None:
            captured_usage.append(dict(context.usage))

    async def chat_with_retry(**kwargs):
        return LLMResponse(
            content="done",
            tool_calls=[],
            usage={"prompt_tokens": 200, "completion_tokens": 20, "cached_tokens": 150},
        )

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    runner = AgentRunner(provider)
    await runner.run(AgentRunSpec(
        initial_messages=[],
        tools=tools,
        model="test-model",
        max_iterations=1,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        hook=UsageHook(),
    ))

    assert len(captured_usage) == 1
    assert captured_usage[0]["cached_tokens"] == 150


# ---------------------------------------------------------------------------
# Length recovery (auto-continue on finish_reason == "length")
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_length_recovery_continues_from_truncated_output():
    """When finish_reason is 'length', runner should insert a continuation
    prompt and retry, stitching partial outputs into the final result."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = {"n": 0}
    seen_messages: list[list[dict]] = []

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        seen_messages.append([dict(message) for message in messages])
        if call_count["n"] <= 2:
            return LLMResponse(
                content=f"part{call_count['n']} ",
                finish_reason="length",
                usage={},
            )
        return LLMResponse(content="final", finish_reason="stop", usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "write a long essay"}],
        tools=tools,
        model="test-model",
        max_iterations=10,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert result.stop_reason == "completed"
    assert result.final_content == "final"
    assert call_count["n"] == 3
    assert sum(
        "Output limit reached." in str(message.get("content", ""))
        for batch in seen_messages
        for message in batch
    ) == 2
    assert not any(
        "Output limit reached." in str(message.get("content", ""))
        for message in result.messages
    )


@pytest.mark.asyncio
async def test_length_recovery_streaming_calls_on_stream_end_with_resuming():
    """During length recovery with streaming, on_stream_end should be called
    with resuming=True so the hook knows the conversation is continuing."""
    from sn_agent.runtime.hook import AgentHook, AgentHookContext
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = {"n": 0}
    stream_end_calls: list[bool] = []

    class StreamHook(AgentHook):
        def wants_streaming(self) -> bool:
            return True

        async def on_stream(self, context: AgentHookContext, delta: str) -> None:
            pass

        async def on_stream_end(self, context: AgentHookContext, resuming: bool = False) -> None:
            stream_end_calls.append(resuming)

    async def chat_stream_with_retry(*, messages, on_content_delta=None, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(content="partial ", finish_reason="length", usage={})
        return LLMResponse(content="done", finish_reason="stop", usage={})

    provider.chat_stream_with_retry = chat_stream_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    runner = AgentRunner(provider)
    await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "go"}],
        tools=tools,
        model="test-model",
        max_iterations=10,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        hook=StreamHook(),
    ))

    assert len(stream_end_calls) == 2
    assert stream_end_calls[0] is True   # length recovery: resuming
    assert stream_end_calls[1] is False  # final response: done


@pytest.mark.asyncio
async def test_length_recovery_gives_up_after_max_retries():
    """After _MAX_LENGTH_RECOVERIES attempts the runner should stop retrying."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner, _MAX_LENGTH_RECOVERIES

    provider = MagicMock()
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        return LLMResponse(
            content=f"chunk{call_count['n']}",
            finish_reason="length",
            usage={},
        )

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "go"}],
        tools=tools,
        model="test-model",
        max_iterations=20,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert call_count["n"] == _MAX_LENGTH_RECOVERIES + 1
    assert result.stop_reason == "output_recovery_failed"
    assert result.error and "续写次数已耗尽" in result.error
    assert result.task_outcome == "incomplete"
    assert "chunk" not in result.final_content


# ---------------------------------------------------------------------------
# Backfill missing tool_results
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backfill_missing_tool_results_inserts_error():
    """Orphaned tool_use (no matching tool_result) should get a synthetic error."""
    from sn_agent.runtime.runner import AgentRunner, _BACKFILL_CONTENT

    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "exec", "arguments": "{}"}},
                {"id": "call_b", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_a", "name": "exec", "content": "ok"},
    ]
    result = AgentRunner._backfill_missing_tool_results(messages)
    tool_msgs = [m for m in result if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    backfilled = [m for m in tool_msgs if m.get("tool_call_id") == "call_b"]
    assert len(backfilled) == 1
    assert backfilled[0]["content"] == _BACKFILL_CONTENT
    assert backfilled[0]["name"] == "read_file"


def test_drop_orphan_tool_results_removes_unmatched_tool_messages():
    from sn_agent.runtime.runner import AgentRunner

    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "old user"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_ok", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_ok", "name": "read_file", "content": "ok"},
        {"role": "tool", "tool_call_id": "call_orphan", "name": "exec", "content": "stale"},
        {"role": "assistant", "content": "after tool"},
    ]

    cleaned = AgentRunner._drop_orphan_tool_results(messages)

    assert cleaned == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "old user"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_ok", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_ok", "name": "read_file", "content": "ok"},
        {"role": "assistant", "content": "after tool"},
    ]


@pytest.mark.asyncio
async def test_backfill_noop_when_complete():
    """Complete message chains should not be modified."""
    from sn_agent.runtime.runner import AgentRunner

    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_x", "type": "function", "function": {"name": "exec", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_x", "name": "exec", "content": "done"},
        {"role": "assistant", "content": "all good"},
    ]
    result = AgentRunner._backfill_missing_tool_results(messages)
    assert result is messages  # same object — no copy


@pytest.mark.asyncio
async def test_runner_drops_orphan_tool_results_before_model_request():
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    captured_messages: list[dict] = []

    async def chat_with_retry(*, messages, **kwargs):
        captured_messages[:] = messages
        return LLMResponse(content="done", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "old user"},
            {"role": "tool", "tool_call_id": "call_orphan", "name": "exec", "content": "stale"},
            {"role": "assistant", "content": "after orphan"},
            {"role": "user", "content": "new prompt"},
        ],
        tools=tools,
        model="test-model",
        max_iterations=1,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert all(
        message.get("tool_call_id") != "call_orphan"
        for message in captured_messages
        if message.get("role") == "tool"
    )
    assert result.messages[2]["tool_call_id"] == "call_orphan"
    assert result.final_content == "done"


@pytest.mark.asyncio
async def test_runner_backfill_only_mutates_model_context_not_returned_messages():
    """Runner should repair orphaned tool calls for the model without rewriting result.messages."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner, _BACKFILL_CONTENT

    provider = MagicMock()
    captured_messages: list[dict] = []

    async def chat_with_retry(*, messages, **kwargs):
        captured_messages[:] = messages
        return LLMResponse(content="done", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    initial_messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "old user"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_missing",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {"role": "assistant", "content": "old tail"},
        {"role": "user", "content": "new prompt"},
    ]

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=initial_messages,
        tools=tools,
        model="test-model",
        max_iterations=3,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    synthetic = [
        message
        for message in captured_messages
        if message.get("role") == "tool" and message.get("tool_call_id") == "call_missing"
    ]
    assert len(synthetic) == 1
    assert synthetic[0]["content"] == _BACKFILL_CONTENT

    assert [
        {
            key: value
            for key, value in message.items()
            if key in {"role", "content", "tool_call_id", "name", "tool_calls"}
        }
        for message in result.messages
    ] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "old user"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_missing",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {"role": "assistant", "content": "old tail"},
        {"role": "user", "content": "new prompt"},
        {"role": "assistant", "content": "done"},
    ]


# ---------------------------------------------------------------------------
# Microcompact (stale tool result compaction)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_microcompact_replaces_old_tool_results():
    """Tool results beyond _MICROCOMPACT_KEEP_RECENT should be summarized."""
    from sn_agent.runtime.runner import AgentRunner, _MICROCOMPACT_KEEP_RECENT

    total = _MICROCOMPACT_KEEP_RECENT + 5
    long_content = "x" * 600
    messages: list[dict] = [{"role": "system", "content": "sys"}]
    for i in range(total):
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        })
        messages.append({
            "role": "tool", "tool_call_id": f"c{i}", "name": "read_file",
            "content": long_content,
        })

    result = AgentRunner._microcompact(messages)
    tool_msgs = [m for m in result if m.get("role") == "tool"]
    stale_count = total - _MICROCOMPACT_KEEP_RECENT
    # 旧结果压成结构化摘要（替代早前的整条丢弃：同等体量下保留可决策事实）
    compacted = [
        m for m in tool_msgs
        if m.get("content") != long_content and len(str(m.get("content", ""))) < len(long_content)
    ]
    preserved = [m for m in tool_msgs if m.get("content") == long_content]
    assert len(compacted) == stale_count
    assert len(preserved) == _MICROCOMPACT_KEEP_RECENT
    assert all("结果摘要" in str(m.get("content", "")) for m in compacted)


@pytest.mark.asyncio
async def test_microcompact_preserves_short_results():
    """Short tool results (< _MICROCOMPACT_MIN_CHARS) should not be replaced."""
    from sn_agent.runtime.runner import AgentRunner, _MICROCOMPACT_KEEP_RECENT

    total = _MICROCOMPACT_KEEP_RECENT + 5
    messages: list[dict] = []
    for i in range(total):
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "exec", "arguments": "{}"}}],
        })
        messages.append({
            "role": "tool", "tool_call_id": f"c{i}", "name": "exec",
            "content": "short",
        })

    result = AgentRunner._microcompact(messages)
    assert result is messages  # no copy needed — all stale results are short


@pytest.mark.asyncio
async def test_microcompact_skips_non_compactable_tools():
    """Non-compactable tools (e.g. 'message') should never be replaced."""
    from sn_agent.runtime.runner import AgentRunner, _MICROCOMPACT_KEEP_RECENT

    total = _MICROCOMPACT_KEEP_RECENT + 5
    long_content = "y" * 1000
    messages: list[dict] = []
    for i in range(total):
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "message", "arguments": "{}"}}],
        })
        messages.append({
            "role": "tool", "tool_call_id": f"c{i}", "name": "message",
            "content": long_content,
        })

    result = AgentRunner._microcompact(messages)
    assert result is messages  # no compactable tools found


def _memory_pressure_tool_messages(total: int = 31) -> list[dict]:
    messages: list[dict] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "curate memory"},
    ]
    for index in range(total):
        messages.extend([
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"c{index}", "type": "function", "function": {
                    "name": "write_file", "arguments": "{}",
                }}],
            },
            {
                "role": "tool", "tool_call_id": f"c{index}", "name": "write_file",
                "content": (f"receipt-{index}\\n" * 80),
            },
        ])
    return messages


def test_memory_microcompact_keeps_thirty_latest_results_and_includes_write_tools():
    from sn_agent.runtime.runner import AgentRunner

    original = _memory_pressure_tool_messages()
    compacted = AgentRunner._microcompact(
        original,
        keep_recent=30,
        tool_names=None,
    )
    receipts = [message for message in compacted if message.get("role") == "tool"]

    assert "结果摘要" in receipts[0]["content"]
    assert all("结果摘要" not in receipt["content"] for receipt in receipts[1:])
    assert [receipt["content"] for receipt in receipts[1:]] == [
        message["content"] for message in original if message.get("role") == "tool"
    ][1:]


@pytest.mark.asyncio
@pytest.mark.parametrize("over_budget", [False, True])
async def test_memory_budget_pressure_summary_is_deferred_until_the_request_overflows(monkeypatch, over_budget):
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    captured_final_request: list[dict] = []
    calls = 0

    async def chat_with_retry(*, messages, **_kwargs):
        nonlocal calls
        calls += 1
        if calls <= 31:
            return LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(
                    id=f"c{calls}", name="write_file", arguments={"path": "MEMORY.md", "content": "x"},
                )],
            )
        captured_final_request[:] = messages
        return LLMResponse(content="done")

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=[f"receipt-{index}\\n" * 80 for index in range(31)])
    runner = AgentRunner(provider)
    # The actual estimator is exercised separately by context-budget tests;
    # force this branch so the test can distinguish its ordering from eager
    # compaction without making the final hard snip discard recent receipts.
    monkeypatch.setattr(
        runner, "_exceeds_context_input_budget", lambda *_args, **_kwargs: over_budget,
    )

    result = await runner.run(AgentRunSpec(
        initial_messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "curate memory"},
        ],
        tools=tools,
        model="memory-model",
        max_iterations=None,
        max_tool_result_chars=None,
        context_window_tokens=65_536,
        tool_result_summary_on_budget_pressure=True,
        tool_result_summary_keep_recent=30,
        tool_result_summary_tool_names=None,
    ))

    assert result.final_content == "done"
    receipts = [message for message in captured_final_request if message.get("role") == "tool"]
    assert len(receipts) == 31
    if over_budget:
        assert "结果摘要" in receipts[0]["content"]
        assert all("结果摘要" not in receipt["content"] for receipt in receipts[1:])
    else:
        assert all("结果摘要" not in receipt["content"] for receipt in receipts)


@pytest.mark.asyncio
async def test_runner_tool_error_preserves_tool_results_in_messages():
    """When a tool raises a fatal error, its results must still be appended
    to messages so the session never contains orphan tool_calls (#2943)."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()

    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(id="tc1", name="read_file", arguments={"path": "a"}),
                ToolCallRequest(id="tc2", name="exec", arguments={"cmd": "bad"}),
            ],
            usage={},
        )

    provider.chat_with_retry = chat_with_retry
    provider.chat_stream_with_retry = chat_with_retry

    call_idx = 0

    async def fake_execute(name, args, **kw):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 2:
            raise RuntimeError("boom")
        return "file content"

    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=fake_execute)

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "do stuff"}],
        tools=tools,
        model="test-model",
        max_iterations=1,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        fail_on_tool_error=True,
    ))

    assert result.stop_reason == "tool_error"
    # Both tool results must be in messages even though tc2 had a fatal error.
    tool_msgs = [m for m in result.messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    assert tool_msgs[0]["tool_call_id"] == "tc1"
    assert tool_msgs[1]["tool_call_id"] == "tc2"
    # The assistant message with tool_calls must precede the tool results.
    asst_tc_idx = next(
        i for i, m in enumerate(result.messages)
        if m.get("role") == "assistant" and m.get("tool_calls")
    )
    tool_indices = [
        i for i, m in enumerate(result.messages) if m.get("role") == "tool"
    ]
    assert all(ti > asst_tc_idx for ti in tool_indices)


def test_governance_repairs_orphans_after_snip():
    """After _snip_history clips an assistant+tool_calls, the second
    _drop_orphan_tool_results pass must clean up the resulting orphans."""
    from sn_agent.runtime.runner import AgentRunner

    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "old msg"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "tc_old", "type": "function",
                         "function": {"name": "search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "tc_old", "name": "search",
         "content": "old result"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "new msg"},
    ]

    # Simulate snipping that keeps only the tail: drop the assistant with
    # tool_calls but keep its tool result (orphan).
    snipped = [
        {"role": "system", "content": "system"},
        {"role": "tool", "tool_call_id": "tc_old", "name": "search",
         "content": "old result"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "new msg"},
    ]

    cleaned = AgentRunner._drop_orphan_tool_results(snipped)
    # The orphan tool result should be removed.
    assert not any(
        m.get("role") == "tool" and m.get("tool_call_id") == "tc_old"
        for m in cleaned
    )


def test_governance_fallback_still_repairs_orphans():
    """When full governance fails, the fallback must still run
    _drop_orphan_tool_results and _backfill_missing_tool_results."""
    from sn_agent.runtime.runner import AgentRunner

    # Messages with an orphan tool result (no matching assistant tool_call).
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "tool", "tool_call_id": "orphan_tc", "name": "read",
         "content": "stale"},
        {"role": "assistant", "content": "hi"},
    ]

    repaired = AgentRunner._drop_orphan_tool_results(messages)
    repaired = AgentRunner._backfill_missing_tool_results(repaired)
    # Orphan tool result should be gone.
    assert not any(m.get("tool_call_id") == "orphan_tc" for m in repaired)
# ── Mid-turn injection tests ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_drain_injections_returns_empty_when_no_callback():
    """No injection_callback → empty list."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    runner = AgentRunner(provider)
    tools = MagicMock()
    tools.get_definitions.return_value = []
    spec = AgentRunSpec(
        initial_messages=[], tools=tools, model="m",
        max_iterations=1, max_tool_result_chars=1000,
        injection_callback=None,
    )
    result = await runner._drain_injections(spec)
    assert result == []


@pytest.mark.asyncio
async def test_drain_injections_extracts_content_from_inbound_messages():
    """Should extract .content from InboundMessage objects."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    runner = AgentRunner(provider)
    tools = MagicMock()
    tools.get_definitions.return_value = []

    msgs = [
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content="hello"),
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content="world"),
    ]

    async def cb():
        return msgs

    spec = AgentRunSpec(
        initial_messages=[], tools=tools, model="m",
        max_iterations=1, max_tool_result_chars=1000,
        injection_callback=cb,
    )
    result = await runner._drain_injections(spec)
    assert result == [
        {"role": "user", "content": "hello"},
        {"role": "user", "content": "world"},
    ]


@pytest.mark.asyncio
async def test_drain_injections_passes_limit_to_callback_when_supported():
    """Limit-aware callbacks can preserve overflow in their own queue."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner, _MAX_INJECTIONS_PER_TURN

    provider = MagicMock()
    runner = AgentRunner(provider)
    tools = MagicMock()
    tools.get_definitions.return_value = []
    seen_limits: list[int] = []

    msgs = [
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content=f"msg{i}")
        for i in range(_MAX_INJECTIONS_PER_TURN + 3)
    ]

    async def cb(*, limit: int):
        seen_limits.append(limit)
        return msgs[:limit]

    spec = AgentRunSpec(
        initial_messages=[], tools=tools, model="m",
        max_iterations=1, max_tool_result_chars=1000,
        injection_callback=cb,
    )
    result = await runner._drain_injections(spec)
    assert seen_limits == [_MAX_INJECTIONS_PER_TURN]
    assert result == [
        {"role": "user", "content": "msg0"},
        {"role": "user", "content": "msg1"},
        {"role": "user", "content": "msg2"},
    ]


@pytest.mark.asyncio
async def test_drain_injections_skips_empty_content():
    """Messages with blank content should be filtered out."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    runner = AgentRunner(provider)
    tools = MagicMock()
    tools.get_definitions.return_value = []

    msgs = [
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content=""),
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content="   "),
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content="valid"),
    ]

    async def cb():
        return msgs

    spec = AgentRunSpec(
        initial_messages=[], tools=tools, model="m",
        max_iterations=1, max_tool_result_chars=1000,
        injection_callback=cb,
    )
    result = await runner._drain_injections(spec)
    assert result == [{"role": "user", "content": "valid"}]


@pytest.mark.asyncio
async def test_drain_injections_handles_callback_exception():
    """If the callback raises, return empty list (error is logged)."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    runner = AgentRunner(provider)
    tools = MagicMock()
    tools.get_definitions.return_value = []

    async def cb():
        raise RuntimeError("boom")

    spec = AgentRunSpec(
        initial_messages=[], tools=tools, model="m",
        max_iterations=1, max_tool_result_chars=1000,
        injection_callback=cb,
    )
    result = await runner._drain_injections(spec)
    assert result == []


@pytest.mark.asyncio
async def test_checkpoint1_injects_after_tool_execution():
    """Follow-up messages are injected after tool execution, before next LLM call."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = {"n": 0}
    captured_messages = []

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        captured_messages.append(list(messages))
        if call_count["n"] == 1:
            return LLMResponse(
                content="using tool",
                tool_calls=[ToolCallRequest(id="c1", name="read_file", arguments={"path": "x"})],
                usage={},
            )
        return LLMResponse(content="final answer", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="file content")

    injection_queue = asyncio.Queue()
    inject_cb = _make_injection_callback(injection_queue)

    # Put a follow-up message in the queue before the run starts
    await injection_queue.put(
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content="follow-up question")
    )

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "hello"}],
        tools=tools,
        model="test-model",
        max_iterations=5,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        injection_callback=inject_cb,
    ))

    assert result.had_injections is True
    assert result.final_content == "final answer"
    # The second call should have the injected user message
    assert call_count["n"] == 2
    last_messages = captured_messages[-1]
    injected = [m for m in last_messages if m.get("role") == "user" and m.get("content") == "follow-up question"]
    assert len(injected) == 1


@pytest.mark.asyncio
async def test_checkpoint2_injects_after_final_response_with_resuming_stream():
    """After final response, if injections exist, stream_end should get resuming=True."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner
    from sn_agent.runtime.hook import AgentHook, AgentHookContext

    provider = MagicMock()
    call_count = {"n": 0}
    stream_end_calls = []

    class TrackingHook(AgentHook):
        def wants_streaming(self) -> bool:
            return True

        async def on_stream_end(self, context: AgentHookContext, *, resuming: bool) -> None:
            stream_end_calls.append(resuming)

        def finalize_content(self, context: AgentHookContext, content: str | None) -> str | None:
            return content

    async def chat_stream_with_retry(*, messages, on_content_delta=None, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(content="first answer", tool_calls=[], usage={})
        return LLMResponse(content="second answer", tool_calls=[], usage={})

    provider.chat_stream_with_retry = chat_stream_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    injection_queue = asyncio.Queue()
    inject_cb = _make_injection_callback(injection_queue)

    # Inject a follow-up that arrives during the first response
    await injection_queue.put(
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content="quick follow-up")
    )

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "hello"}],
        tools=tools,
        model="test-model",
        max_iterations=5,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        hook=TrackingHook(),
        injection_callback=inject_cb,
    ))

    assert result.had_injections is True
    assert result.final_content == "second answer"
    assert call_count["n"] == 2
    # First stream_end should have resuming=True (because injections found)
    assert stream_end_calls[0] is True
    # Second (final) stream_end should have resuming=False
    assert stream_end_calls[-1] is False


@pytest.mark.asyncio
async def test_checkpoint2_preserves_final_response_in_history_before_followup():
    """A follow-up injected after a final answer must still see that answer in history."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = {"n": 0}
    captured_messages = []

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        captured_messages.append([dict(message) for message in messages])
        if call_count["n"] == 1:
            return LLMResponse(content="first answer", tool_calls=[], usage={})
        return LLMResponse(content="second answer", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    injection_queue = asyncio.Queue()
    inject_cb = _make_injection_callback(injection_queue)

    await injection_queue.put(
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content="follow-up question")
    )

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "hello"}],
        tools=tools,
        model="test-model",
        max_iterations=5,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        injection_callback=inject_cb,
    ))

    assert result.final_content == "second answer"
    assert call_count["n"] == 2
    assert captured_messages[-1] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "follow-up question"},
    ]
    assert [
        {"role": message["role"], "content": message["content"]}
        for message in result.messages
        if message.get("role") == "assistant"
    ] == [
        {"role": "assistant", "content": "first answer"},
        {"role": "assistant", "content": "second answer"},
    ]


@pytest.mark.asyncio
async def test_runner_merges_multiple_injected_user_messages_without_losing_media():
    """Multiple injected follow-ups should not create lossy consecutive user messages."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = {"n": 0}
    captured_messages = []

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        captured_messages.append([dict(message) for message in messages])
        if call_count["n"] == 1:
            return LLMResponse(content="first answer", tool_calls=[], usage={})
        return LLMResponse(content="second answer", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    async def inject_cb():
        if call_count["n"] == 1:
            return [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                        {"type": "text", "text": "look at this"},
                    ],
                },
                {"role": "user", "content": "and answer briefly"},
            ]
        return []

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "hello"}],
        tools=tools,
        model="test-model",
        max_iterations=5,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        injection_callback=inject_cb,
    ))

    assert result.final_content == "second answer"
    assert call_count["n"] == 2
    second_call = captured_messages[-1]
    user_messages = [message for message in second_call if message.get("role") == "user"]
    assert len(user_messages) == 2
    injected = user_messages[-1]
    assert isinstance(injected["content"], list)
    assert any(
        block.get("type") == "image_url"
        for block in injected["content"]
        if isinstance(block, dict)
    )
    assert any(
        block.get("type") == "text" and block.get("text") == "and answer briefly"
        for block in injected["content"]
        if isinstance(block, dict)
    )


@pytest.mark.asyncio
async def test_injection_cycles_capped_at_max():
    """Injection cycles should be capped at _MAX_INJECTION_CYCLES."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner, _MAX_INJECTION_CYCLES

    provider = MagicMock()
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        return LLMResponse(content=f"answer-{call_count['n']}", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    drain_count = {"n": 0}

    async def inject_cb():
        drain_count["n"] += 1
        # Only inject for the first _MAX_INJECTION_CYCLES drains
        if drain_count["n"] <= _MAX_INJECTION_CYCLES:
            return [InboundMessage(channel="cli", sender_id="u", chat_id="c", content=f"msg-{drain_count['n']}")]
        return []

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "start"}],
        tools=tools,
        model="test-model",
        max_iterations=20,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        injection_callback=inject_cb,
    ))

    assert result.had_injections is True
    # Should be capped: _MAX_INJECTION_CYCLES injection rounds + 1 final round
    assert call_count["n"] == _MAX_INJECTION_CYCLES + 1


@pytest.mark.asyncio
async def test_no_injections_flag_is_false_by_default():
    """had_injections should be False when no injection callback or no messages."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()

    async def chat_with_retry(**kwargs):
        return LLMResponse(content="done", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "hi"}],
        tools=tools,
        model="test-model",
        max_iterations=1,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
    ))

    assert result.had_injections is False


@pytest.mark.asyncio
async def test_drain_injections_on_fatal_tool_error():
    """Pending injections should be drained even when a fatal tool error occurs."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c1", name="exec", arguments={"cmd": "bad"})],
                usage={},
            )
        # Second call: respond normally to the injected follow-up
        return LLMResponse(content="reply to follow-up", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(side_effect=RuntimeError("tool exploded"))

    injection_queue = asyncio.Queue()
    inject_cb = _make_injection_callback(injection_queue)

    await injection_queue.put(
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content="follow-up after error")
    )

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "hello"}],
        tools=tools,
        model="test-model",
        max_iterations=5,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        fail_on_tool_error=True,
        injection_callback=inject_cb,
    ))

    assert result.had_injections is True
    assert result.final_content == "reply to follow-up"
    # The injection should be in the messages history
    injected = [
        m for m in result.messages
        if m.get("role") == "user" and m.get("content") == "follow-up after error"
    ]
    assert len(injected) == 1


@pytest.mark.asyncio
async def test_drain_injections_on_llm_error():
    """Pending injections should be drained when the LLM returns an error finish_reason."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(
                content=None,
                tool_calls=[],
                finish_reason="error",
                usage={},
            )
        # Second call: respond normally to the injected follow-up
        return LLMResponse(content="recovered answer", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    injection_queue = asyncio.Queue()
    inject_cb = _make_injection_callback(injection_queue)

    await injection_queue.put(
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content="follow-up after LLM error")
    )

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "previous response"},
            {"role": "user", "content": "trigger error"},
        ],
        tools=tools,
        model="test-model",
        max_iterations=5,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        injection_callback=inject_cb,
    ))

    assert result.had_injections is True
    assert result.final_content == "recovered answer"
    injected = [
        m for m in result.messages
        if m.get("role") == "user" and "follow-up after LLM error" in str(m.get("content", ""))
    ]
    assert len(injected) == 1


@pytest.mark.asyncio
async def test_drain_injections_on_empty_final_response():
    """Pending injections should be drained when the runner exits due to empty response."""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner, _MAX_EMPTY_RETRIES

    provider = MagicMock()
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        if call_count["n"] <= _MAX_EMPTY_RETRIES + 1:
            return LLMResponse(content="", tool_calls=[], usage={})
        # After retries exhausted + injection drain, respond normally
        return LLMResponse(content="answer after empty", tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    injection_queue = asyncio.Queue()
    inject_cb = _make_injection_callback(injection_queue)

    await injection_queue.put(
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content="follow-up after empty")
    )

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "previous response"},
            {"role": "user", "content": "trigger empty"},
        ],
        tools=tools,
        model="test-model",
        max_iterations=10,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        injection_callback=inject_cb,
    ))

    assert result.had_injections is True
    assert result.final_content == "answer after empty"
    injected = [
        m for m in result.messages
        if m.get("role") == "user" and "follow-up after empty" in str(m.get("content", ""))
    ]
    assert len(injected) == 1


@pytest.mark.asyncio
async def test_drain_injections_on_max_iterations():
    """Pending injections should be drained when the runner hits max_iterations.

    Unlike other error paths, max_iterations cannot continue the loop, so
    injections are appended to messages but not processed by the LLM.
    The key point is they are consumed from the queue to prevent re-publish.
    """
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        return LLMResponse(
            content="",
            tool_calls=[ToolCallRequest(id=f"c{call_count['n']}", name="read_file", arguments={"path": "x"})],
            usage={},
        )

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="file content")

    injection_queue = asyncio.Queue()
    inject_cb = _make_injection_callback(injection_queue)

    await injection_queue.put(
        InboundMessage(channel="cli", sender_id="u", chat_id="c", content="follow-up after max iters")
    )

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "hello"}],
        tools=tools,
        model="test-model",
        max_iterations=2,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        injection_callback=inject_cb,
    ))

    assert result.stop_reason == "max_iterations"
    assert result.had_injections is True
    # The injection was consumed from the queue (preventing re-publish)
    assert injection_queue.empty()
    # The injection message is appended to conversation history
    injected = [
        m for m in result.messages
        if m.get("role") == "user" and m.get("content") == "follow-up after max iters"
    ]
    assert len(injected) == 1


@pytest.mark.asyncio
async def test_drain_injections_set_flag_when_followup_arrives_after_last_iteration():
    """Late follow-ups drained in max_iterations should still flip had_injections."""
    from sn_agent.runtime.hook import AgentHook
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner

    provider = MagicMock()
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        return LLMResponse(
            content="",
            tool_calls=[ToolCallRequest(id=f"c{call_count['n']}", name="read_file", arguments={"path": "x"})],
            usage={},
        )

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value="file content")

    injection_queue = asyncio.Queue()
    inject_cb = _make_injection_callback(injection_queue)

    class InjectOnLastAfterIterationHook(AgentHook):
        def __init__(self) -> None:
            self.after_iteration_calls = 0

        async def after_iteration(self, context) -> None:
            self.after_iteration_calls += 1
            if self.after_iteration_calls == 2:
                await injection_queue.put(
                    InboundMessage(
                        channel="cli",
                        sender_id="u",
                        chat_id="c",
                        content="late follow-up after max iters",
                    )
                )

    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "hello"}],
        tools=tools,
        model="test-model",
        max_iterations=2,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        injection_callback=inject_cb,
        hook=InjectOnLastAfterIterationHook(),
    ))

    assert result.stop_reason == "max_iterations"
    assert result.had_injections is True
    assert injection_queue.empty()
    injected = [
        m for m in result.messages
        if m.get("role") == "user" and m.get("content") == "late follow-up after max iters"
    ]
    assert len(injected) == 1


@pytest.mark.asyncio
async def test_llm_error_loop_is_bounded_and_injections_capped(monkeypatch):
    """即使每一轮都命中 LLM error 且注入源源不断，整轮也必须有界（不挂死）：
    任务持续降级+重试直到 max_iterations，且注入抽干次数受 _MAX_INJECTION_CYCLES 封顶。"""
    from sn_agent.runtime.runner import AgentRunSpec, AgentRunner, _MAX_INJECTION_CYCLES

    async def _fake_sleep(_delay):
        return None

    monkeypatch.setattr("sn_agent.runtime.runner.asyncio.sleep", _fake_sleep)

    provider = MagicMock()
    call_count = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        call_count["n"] += 1
        return LLMResponse(
            content=None,
            tool_calls=[],
            finish_reason="error",
            usage={},
        )

    provider.chat_with_retry = chat_with_retry
    tools = MagicMock()
    tools.get_definitions.return_value = []

    drain_count = {"n": 0}

    async def inject_cb():
        drain_count["n"] += 1
        return [InboundMessage(channel="cli", sender_id="u", chat_id="c", content=f"msg-{drain_count['n']}")]

    max_iterations = 20
    runner = AgentRunner(provider)
    result = await runner.run(AgentRunSpec(
        initial_messages=[
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "previous"},
            {"role": "user", "content": "trigger error"},
        ],
        tools=tools,
        model="test-model",
        max_iterations=max_iterations,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        injection_callback=inject_cb,
    ))

    # 有界，而且是**提前**收手：连续降级仍不恢复说明上下文层面已无能为力，
    # 继续只是把剩余预算烧在同一个上游错误上。
    assert result.stop_reason == "llm_error"
    assert call_count["n"] < max_iterations
    assert result.error
    # 注入被抽干过（进入过 degrade 分支），但整轮抽干次数受封顶保护，无放大风险。
    assert result.had_injections is True
    assert drain_count["n"] <= _MAX_INJECTION_CYCLES
