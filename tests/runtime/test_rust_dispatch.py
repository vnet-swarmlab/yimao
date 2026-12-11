"""Exercise the ordinary agent path through the native scheduler."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.runtime import runner
from sn_agent.runtime.native_channel import NativeHostError, SessionHost
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.rust_dispatch import RustDispatch


@pytest.mark.asyncio
async def test_run_dispatches_model_and_tool_work_under_native_budget(monkeypatch):
    decisions = []

    class ObservedDispatch(RustDispatch):
        async def next_turn(self, used_tokens):
            decision = await super().next_turn(used_tokens)
            decisions.append(("turn", used_tokens, decision))
            return decision

        async def tool_batches(self, concurrency_profile):
            lengths = await super().tool_batches(concurrency_profile)
            decisions.append(("tools", concurrency_profile, lengths))
            return lengths

    monkeypatch.setattr(runner, "RustDispatch", ObservedDispatch)
    provider = MagicMock()
    provider.chat_with_retry = AsyncMock(return_value=LLMResponse(
        content=None,
        tool_calls=[ToolCallRequest(id="call", name="exec", arguments={"command": "test"})],
        usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    ))
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value={"status": "ok", "output": "receipt"})

    result = await runner.AgentRunner(provider).run(runner.AgentRunSpec(
        initial_messages=[{"role": "user", "content": "run the task"}],
        tools=tools, model="test-model", max_iterations=2, max_total_tokens=5,
        max_tool_result_chars=1024,
    ))

    assert result.stop_reason == "token_budget_exhausted"
    assert decisions == [
        ("turn", 0, (0, False)),
        ("tools", "0", [1]),
        ("turn", 5, (1, True)),
    ]
    assert provider.chat_with_retry.await_count == 1
    assert tools.execute.await_count == 1


async def test_shared_controllers_survive_cancellation_and_fail_closed_on_host_loss(monkeypatch):
    host = SessionHost()
    try:
        with host.bind():
            async with RustDispatch(3, None) as first, RustDispatch(3, None) as second:
                proc = host._process
                assert proc is not None
                assert await first.next_turn(0) == (0, False)
                assert await second.next_turn(0) == (0, False)
                entered = asyncio.Event()
                release = asyncio.Event()
                exchange = host._exchange

                async def delayed_exchange(operation, channel_id, data):
                    result = await exchange(operation, channel_id, data)
                    entered.set()
                    await release.wait()
                    return result

                with monkeypatch.context() as patch:
                    patch.setattr(host, "_exchange", delayed_exchange)
                    work = asyncio.create_task(first.next_turn(0))
                    await entered.wait()
                    work.cancel()
                    release.set()
                    with pytest.raises(asyncio.CancelledError):
                        await work
                assert await second.next_turn(0) == (1, False)
                assert await first.next_turn(0) == (2, False)
            # A new top-level turn in the same session reuses the service.
            with pytest.raises(NativeHostError, match="exited"):
                async with RustDispatch(1, None) as interrupted:
                    assert host._process is proc
                    proc.kill()
                    await proc.wait()
                    await interrupted.next_turn(0)
            async with RustDispatch(1, None) as recovered:
                assert host._process is not proc
                assert await recovered.next_turn(0) == (0, False)
    finally:
        await host.close()


@pytest.mark.asyncio
async def test_host_binary_runtime_error_is_wrapped_as_native_host_error(monkeypatch):
    from sn_agent.runtime import native_channel

    monkeypatch.setattr(native_channel, "host_binary", lambda: (_ for _ in ()).throw(RuntimeError("cargo missing")))
    with pytest.raises(NativeHostError, match="cargo missing"):
        async with native_channel.NativeChannel("goal"):
            pass
