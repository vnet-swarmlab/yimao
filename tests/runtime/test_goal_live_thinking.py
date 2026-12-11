import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from sn_agent.runtime.goal.dashboard import build_dashboard_data
from sn_agent.runtime.goal.live_thinking import LiveGoalThinking, live_goal_thinking
from sn_agent.runtime.goal.structured_output import request_structured_json
from sn_agent.runtime.providers.base import LLMResponse


class Reply(BaseModel):
    message: str


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["success", "error", "cancelled"])
async def test_dashboard_stream_is_live_isolated_and_never_persisted(tmp_path, ending):
    ready, release = asyncio.Event(), asyncio.Event()

    async def chat(messages, on_reasoning_delta, on_content_delta, **kwargs):
        assert live_goal_thinking(tmp_path)[0]["status"] == "waiting"
        await on_reasoning_delta("核对当前现场回执。password=")
        await on_reasoning_delta("SuperSecret123")
        ready.set()
        await release.wait()
        if ending == "error":
            raise RuntimeError("upstream failed")
        await on_content_delta('{"message":')
        assert live_goal_thinking(tmp_path)[0]["status"] == "responding"
        return LLMResponse(content='{"message":"继续"}', reasoning_content="不应保存的思考正文")

    task = asyncio.create_task(request_structured_json(
        SimpleNamespace(chat_stream_with_retry=chat), [], schema=Reply, schema_name="reply",
        call_kwargs={}, audit_path=tmp_path / "goal_model_attempts.jsonl",
        audit_context={"report_id": "r1", "goal_id": "g1", "phase": "reflection"},
    ))
    await asyncio.wait_for(ready.wait(), 1)
    try:
        live, = build_dashboard_data(tmp_path)["communications"]["live_thinking"]
        assert live["report_id"] == "r1" and live["goal_id"] == "g1"
        assert live["status"] == "thinking" and "核对当前现场回执" in live["text"]
        assert "SuperSecret123" not in live["text"]
        assert not live_goal_thinking(tmp_path / "another-run")
        if ending == "cancelled":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            release.set()
            if ending == "error":
                with pytest.raises(RuntimeError):
                    await task
            else:
                assert (await task).value.message == "继续"
        assert not live_goal_thinking(tmp_path)
        for path in tmp_path.rglob("*"):
            if path.is_file():
                saved = path.read_text()
                assert "核对当前现场回执" not in saved
                assert "不应保存的思考正文" not in saved
                assert "SuperSecret123" not in saved
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_concurrent_consultation_and_formal_requests_do_not_overwrite_each_other(tmp_path):
    bg = LiveGoalThinking(tmp_path, {"report_id": "p1", "phase": "consultation"}, attempt=1)
    formal = LiveGoalThinking(tmp_path, {"report_id": "r1", "phase": "reflection"}, attempt=2)
    try:
        await bg.on_reasoning("咨询思考")
        await formal.on_reasoning("正式复盘" * 10_000)
        snapshots = live_goal_thinking(tmp_path)
        assert {row["report_id"] for row in snapshots} == {"p1", "r1"}
        assert snapshots[1]["truncated"] and len(snapshots[1]["text"]) <= 24_000
        await formal.on_retry({})
        assert live_goal_thinking(tmp_path)[1]["text"] == ""
        assert live_goal_thinking(tmp_path)[1]["status"] == "retrying"
        bg.close()
        assert [row["report_id"] for row in live_goal_thinking(tmp_path)] == ["r1"]
    finally:
        bg.close()
        formal.close()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_preview_keeps_existing_callbacks_and_legacy_provider_compatibility(tmp_path):
    original = AsyncMock()

    async def chat(messages, on_content_delta):
        await on_content_delta("reply")
        return LLMResponse(content='{"message":"ok"}')

    result = await request_structured_json(
        SimpleNamespace(chat_stream_with_retry=chat), [], schema=Reply, schema_name="reply",
        call_kwargs={"on_content_delta": original}, audit_path=tmp_path / "goal_model_attempts.jsonl",
        audit_context={"phase": "reflection"},
    )
    assert result.value.message == "ok"
    original.assert_awaited_once_with("reply")
    assert not live_goal_thinking(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase,visible", [
    ("reflection", True), ("reflection_after_evidence_lookup", True),
    ("consultation", True), ("consultation_after_evidence_lookup", True),
    ("initial_planning", True), ("ask_user_reply", True),
    ("progress", False), (None, False),
])
async def test_foreground_requests_publish_thinking_but_background_does_not(tmp_path, phase, visible):
    async def chat(messages, **kwargs):
        assert bool(live_goal_thinking(tmp_path)) is visible
        if visible:
            await kwargs["on_reasoning_delta"]("核对回执")
            live, = build_dashboard_data(tmp_path)["communications"]["live_thinking"]
            assert live["phase"] == phase and live["text"] == "核对回执"
        else:
            assert "on_reasoning_delta" not in kwargs
            assert "on_content_delta" not in kwargs
            assert "on_retry_wait" not in kwargs
            assert build_dashboard_data(tmp_path)["communications"]["live_thinking"] == []
        return LLMResponse(content='{"message":"ok"}')

    await request_structured_json(
        SimpleNamespace(chat_stream_with_retry=chat), [], schema=Reply, schema_name="reply",
        call_kwargs={}, audit_path=tmp_path / "goal_model_attempts.jsonl",
        audit_context={"phase": phase, "report_id": "r1"},
    )
    assert not live_goal_thinking(tmp_path)
