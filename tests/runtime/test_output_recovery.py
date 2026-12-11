from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.runtime.hook import AgentHook
from sn_agent.runtime.output_recovery import output_tail, repeats_truncated_output
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.runner import _MAX_LENGTH_RECOVERIES, AgentRunner, AgentRunSpec


def unique_text():
    return "\n".join(f"记录 {i}: 已验证独立结果 {i * 37}，接下来核对项目 {i + 5}。" for i in range(60))


def loop_text():
    block = "先检查入口，再核对楼层和方向，确认出口能否连通。" * 2
    block += "\n等等，这些路径刚才已经走过，返回入口后应重新看看出口。\n"
    return block * 30


def test_exact_repetition_vs_distinct_rows_and_short_overlap():
    assert repeats_truncated_output(output_tail(loop_text()))
    assert not repeats_truncated_output(output_tail(unique_text()))
    assert not repeats_truncated_output("Part 2 begins", "Part 2 begins")
    prior = output_tail(unique_text())
    assert repeats_truncated_output(prior, prior)
    assert not repeats_truncated_output(prior + " 后续新增且已验证的结果", prior)


class StreamHook(AgentHook):
    def __init__(self):
        super().__init__()
        self.stream_ends = []
        self.finals = []

    def wants_streaming(self):
        return True

    async def on_stream_end(self, context, resuming=False):
        self.stream_ends.append(resuming)

    async def after_iteration(self, context):
        if context.final_content:
            self.finals.append((context.stop_reason, context.final_content, context.error))


async def run(responses, *, hook=None, tool_result="verified result", **overrides):
    provider = MagicMock()
    chat = AsyncMock(side_effect=responses)
    provider.chat_with_retry = provider.chat_stream_with_retry = chat
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value=tool_result)
    checkpoints = []
    result = await AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "核实任务结果"}],
        tools=tools, model="test", max_iterations=12,
        max_tool_result_chars=2000,
        checkpoint_callback=checkpoints.append, hook=hook,
        **overrides,
    ))
    return result, chat, checkpoints


@pytest.mark.asyncio
async def test_repeated_truncation_retries_three_times_then_pauses_with_diagnostics():
    text = loop_text()
    hook = StreamHook()
    result, chat, checkpoints = await run([
        LLMResponse(content=text, reasoning_content=text, finish_reason="length",
                    usage={"completion_tokens": 8192}) for _ in range(4)
    ], hook=hook)
    assert chat.await_count == 4
    assert result.stop_reason == "output_recovery_failed"
    assert result.task_outcome == "incomplete" and result.error
    assert checkpoints[-1]["recovery_status"] == "consecutive_failure"
    assert "连续失败" in result.error
    assert len(result.final_content) < 200
    assert all(text not in str(message) for message in result.messages)
    assert checkpoints[-1]["phase"] == "output_recovery_failed"
    assert checkpoints[-1]["assistant_message"]["content"] == text
    assert checkpoints[-2]["phase"] == "output_recovery_retry"
    assert text not in str(chat.call_args_list[1])
    assert "[Output regeneration]" in str(chat.call_args_list[1])
    assert result.usage["completion_tokens"] == 32768
    assert hook.stream_ends == [True, True, True, False]
    assert hook.finals[-1][0] == "output_recovery_failed"


@pytest.mark.asyncio
async def test_identical_long_continuation_regenerates_without_partial_chain():
    text = unique_text()
    result, chat, _ = await run([
        LLMResponse(content=text, finish_reason="length"),
        LLMResponse(content=text, finish_reason="length"),
        LLMResponse(content="已核实", finish_reason="stop"),
    ])
    assert chat.await_count == 3
    assert result.stop_reason == "completed"
    assert text not in str(chat.call_args_list[2])
    assert "Continue exactly where you left off" not in str(chat.call_args_list[2])
    assert text not in str(result.messages)


@pytest.mark.asyncio
async def test_regeneration_samples_hotter_only_for_that_one_request():
    text = loop_text()
    result, chat, _ = await run([
        LLMResponse(content=text, reasoning_content=text, finish_reason="length"),
        LLMResponse(content="", tool_calls=[ToolCallRequest(id="t1", name="probe", arguments={})],
                    finish_reason="tool_calls"),
        LLMResponse(content="已核实", finish_reason="stop"),
    ], temperature=0.1)
    temperatures = [call.kwargs.get("temperature") for call in chat.call_args_list]
    assert temperatures == [0.1, 0.7, 0.1]
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_regeneration_keeps_tool_receipts_without_reexecuting_operations():
    result, chat, _ = await run([
        LLMResponse(content=None, tool_calls=[ToolCallRequest("c1", "probe", {})]),
        LLMResponse(content=loop_text(), finish_reason="length"),
        LLMResponse(content="核验完成", finish_reason="stop"),
    ])
    assert chat.await_count == 3
    assert result.tools_used == ["probe"]
    assert "verified result" in str(chat.call_args_list[2])
    assert loop_text() not in str(chat.call_args_list[2])
    assert result.final_content == "核验完成" and result.error is None


@pytest.mark.asyncio
async def test_relapse_can_recover_and_complete():
    loop = LLMResponse(content=loop_text(), finish_reason="length")
    result, _, checkpoints = await run([
        loop, LLMResponse(content=None, tool_calls=[ToolCallRequest("c1", "probe", {})]),
        loop, LLMResponse(content="已核实", finish_reason="stop"),
    ])
    assert result.stop_reason == "completed"
    assert result.tools_used == ["probe"]
    assert [c["recovery_status"] for c in checkpoints if "recovery_status" in c] == [
        "first_incident", "relapse",
    ]


@pytest.mark.asyncio
async def test_failed_tool_receipt_does_not_end_the_incident():
    loop = LLMResponse(content=loop_text(), finish_reason="length")
    result, chat, checkpoints = await run([
        loop, LLMResponse(content=None, tool_calls=[ToolCallRequest("c1", "probe", {})]), loop, loop, loop,
    ], tool_result={"status": "failed", "message": "probe failed"})
    assert chat.await_count == 5
    assert result.stop_reason == "output_recovery_failed"
    assert checkpoints[-1]["recovery_status"] == "consecutive_failure"
    assert checkpoints[-1]["regenerations_used"] == 3


@pytest.mark.asyncio
async def test_recovery_on_last_attempt_restores_all_three_retries():
    loop = LLMResponse(content=loop_text(), finish_reason="length")
    result, chat, checkpoints = await run([
        loop, loop, loop, LLMResponse(content=None, tool_calls=[ToolCallRequest("c1", "probe", {})]),
        loop, loop, loop, LLMResponse(content="已核实", finish_reason="stop"),
    ])
    assert chat.await_count == 8
    assert result.stop_reason == "completed"
    retries = [c for c in checkpoints if c["phase"] == "output_recovery_retry"]
    assert [c["regenerations_used"] for c in retries] == [1, 2, 3, 1, 2, 3]
    assert retries[3]["recovery_status"] == "relapse"


@pytest.mark.asyncio
async def test_regeneration_respects_shared_token_budget():
    result, chat, _ = await run([
        LLMResponse(content=loop_text(), finish_reason="length", usage={"completion_tokens": 8192}),
    ], max_total_tokens=8192)
    assert chat.await_count == 1
    assert result.stop_reason == "token_budget_exhausted"
    assert result.task_outcome == "incomplete"


@pytest.mark.asyncio
async def test_regeneration_preserves_new_user_input_and_does_not_apply_partial_memory():
    class Hook(AgentHook):
        async def before_iteration(self, context):
            if context.iteration == 1:
                context.messages.append({"role": "user", "content": "新增约束：保留已有产物"})

        def finalize_content(self, context, content):
            assert context.response.finish_reason != "length"
            return content

    result, chat, _ = await run([
        LLMResponse(content=unique_text(), finish_reason="length"),
        LLMResponse(content=unique_text(), finish_reason="length"),
        LLMResponse(content="核验完成", finish_reason="stop"),
    ], hook=Hook())
    assert "新增约束：保留已有产物" in str(chat.call_args_list[2])
    assert unique_text() not in str(chat.call_args_list[2])
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_tool_execution_resets_recovery_history():
    text = unique_text()
    result, chat, _ = await run([
        LLMResponse(content=text, finish_reason="length"),
        LLMResponse(content="核验", tool_calls=[ToolCallRequest("c1", "probe", {})]),
        LLMResponse(content=text, finish_reason="length"),
        LLMResponse(content="核验完成", finish_reason="stop"),
    ])
    assert chat.await_count == 4
    assert result.stop_reason == "completed" and result.error is None
    assert result.final_content == "核验完成"


@pytest.mark.asyncio
async def test_empty_truncations_use_bounded_recovery_not_finalization_success():
    result, chat, checkpoints = await run([
        LLMResponse(content=None, reasoning_content=f"未完成分析 {i}", finish_reason="length")
        for i in range(_MAX_LENGTH_RECOVERIES + 1)
    ])
    assert chat.await_count == _MAX_LENGTH_RECOVERIES + 1
    assert result.stop_reason == "output_recovery_failed"
    assert checkpoints[-1]["failure_kind"] == "length_exhausted"


@pytest.mark.asyncio
async def test_normal_completed_repetitive_artifact_is_not_subject_to_recovery_filter():
    result, chat, _ = await run([LLMResponse(content=loop_text(), finish_reason="stop")])
    assert chat.await_count == 1
    assert result.stop_reason == "completed" and result.error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("configured, expected", [
    (None, [None, 4096, None]),
    (10000, [10000, 4096, 10000]),
    (2000, [2000, 2000, 2000]),  # the cap never raises the configured allowance
])
async def test_regeneration_caps_output_only_for_that_one_request(configured, expected):
    text = loop_text()
    overrides = {} if configured is None else {"max_tokens": configured}
    result, chat, _ = await run([
        LLMResponse(content=text, reasoning_content=text, finish_reason="length"),
        LLMResponse(content="", tool_calls=[ToolCallRequest(id="t1", name="probe", arguments={})],
                    finish_reason="tool_calls"),
        LLMResponse(content="已核实", finish_reason="stop"),
    ], **overrides)
    assert [call.kwargs.get("max_tokens") for call in chat.call_args_list] == expected
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_regeneration_notice_tells_the_model_to_stop_deliberating():
    text = loop_text()
    _, chat, _ = await run([
        LLMResponse(content=text, reasoning_content=text, finish_reason="length"),
        LLMResponse(content="已核实", finish_reason="stop"),
    ])
    retry = str(chat.call_args_list[1])
    assert "陷入循环" in retry and "不要再比较方案" in retry and "立即调用对应工具" in retry
