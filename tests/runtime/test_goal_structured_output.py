import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from sn_agent.runtime.goal.goal_agent import GoalDecision, InitialGoalPlan
from sn_agent.runtime.goal.handoff_coordinator import GoalActionOrchestrator
from sn_agent.runtime.goal.structured_output import (
    StructuredAttempt,
    StructuredOutputError,
    extract_json_object,
    request_structured_json,
)
from sn_agent.runtime.trace import AgentStep


class _SamplePayload(BaseModel):
    name: str
    count: int


def test_balanced_json_extraction_ignores_prose_and_repairs_minor_syntax():
    payload, method = extract_json_object(
        '说明文字 ```json\n{"name":"测试","count":1,}\n``` 后续文字'
    )

    assert payload == {"name": "测试", "count": 1}
    assert method == "json_repair"


@pytest.mark.asyncio
async def test_structured_request_retries_invalid_output_and_audits_every_attempt(tmp_path):
    responses = iter([
        SimpleNamespace(content="我先说明一下，没有输出对象", finish_reason="stop"),
        SimpleNamespace(content='{"name":"修复成功","count":2}', finish_reason="stop"),
    ])

    class Provider:
        def __init__(self):
            self.messages = []

        async def chat_stream_with_retry(self, messages, **_kwargs):
            self.messages.append(messages)
            return next(responses)

    provider = Provider()
    audit_path = tmp_path / "goal_model_attempts.jsonl"
    result = await request_structured_json(
        provider,
        [{"role": "user", "content": "返回样例"}],
        schema=_SamplePayload,
        schema_name="sample",
        call_kwargs={"tools": []},
        audit_path=audit_path,
    )

    assert result.value == _SamplePayload(name="修复成功", count=2)
    assert len(result.attempts) == 2
    assert "JSON Schema" in provider.messages[1][-1]["content"]
    records = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert [record["success"] for record in records] == [False, True]
    assert records[0]["raw_response"] == "我先说明一下，没有输出对象"


@pytest.mark.asyncio
async def test_structured_request_exhaustion_preserves_all_raw_attempts(tmp_path):
    class Provider:
        async def chat_stream_with_retry(self, _messages, **_kwargs):
            return SimpleNamespace(content="仍然只是自然语言", finish_reason="stop")

    with pytest.raises(StructuredOutputError) as caught:
        await request_structured_json(
            Provider(),
            [{"role": "user", "content": "返回样例"}],
            schema=_SamplePayload,
            schema_name="sample",
            call_kwargs={"tools": []},
            audit_path=tmp_path / "goal_model_attempts.jsonl",
        )

    assert len(caught.value.attempts) == 3
    assert all(item.raw_response == "仍然只是自然语言" for item in caught.value.attempts)
    assert len((tmp_path / "goal_model_attempts.jsonl").read_text().splitlines()) == 3


@pytest.mark.asyncio
async def test_blank_length_uses_compact_recovery_and_audits_response_diagnostics(tmp_path):
    responses = iter([
        SimpleNamespace(
            content="",
            finish_reason="length",
            usage={"prompt_tokens": 200, "completion_tokens": 8192},
            thinking_blocks=[{"type": "thinking"}],
            reasoning_content="hidden",
        ),
        SimpleNamespace(
            content='{"name":"紧凑恢复成功","count":3}',
            finish_reason="stop",
            usage={"prompt_tokens": 80, "completion_tokens": 20},
        ),
    ])

    class Provider:
        def __init__(self):
            self.calls = []

        async def chat_stream_with_retry(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return next(responses)

    provider = Provider()
    audit_path = tmp_path / "goal_model_attempts.jsonl"
    result = await request_structured_json(
        provider,
        [{"role": "user", "content": "非常长的原始上下文"}],
        schema=_SamplePayload,
        schema_name="sample",
        call_kwargs={"tools": [], "max_tokens": 8192},
        blank_length_messages=[
            {"role": "system", "content": "紧凑恢复"},
            {"role": "user", "content": "关键证据"},
        ],
        blank_length_call_kwargs={"max_tokens": 16384, "reasoning_effort": None},
        audit_path=audit_path,
    )

    assert result.value == _SamplePayload(name="紧凑恢复成功", count=3)
    second_messages, second_kwargs = provider.calls[1]
    assert "紧凑恢复" in second_messages[0]["content"]
    assert "非常长的原始上下文" not in str(second_messages)
    assert "不是可修复的 JSON" in second_messages[-1]["content"]
    assert second_kwargs["max_tokens"] == 16384
    assert second_kwargs["reasoning_effort"] is None

    records = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert records[0]["request_mode"] == "normal"
    assert records[0]["content_chars"] == 0
    assert records[0]["usage"]["completion_tokens"] == 8192
    assert records[0]["thinking_blocks_count"] == 1
    assert records[0]["reasoning_content_chars"] == len("hidden")
    assert records[1]["request_mode"] == "blank_length_recovery"


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_review", [False, True])
async def test_reflection_exhaustion_resumes_action_without_losing_goal_evidence_or_environment(tmp_path, resume_review):
    attempts = tuple(
        StructuredAttempt(index, "stop", "未结构化的反思", None, "response contains no JSON object")
        for index in range(1, 4)
    )

    async def invalid_decide(_goal, _observation):
        raise StructuredOutputError("goal_reflection", attempts)

    async def action(_task):
        orchestrator.recorder.append_step(AgentStep(
            step=1,
            timestamp="2026-09-02T00:00:00Z",
            action="exec",
            reasoning="",
            working_memory="",
            environment_response="已进入世界",
            action_status="success",
        ))
        return (
            "已进入世界",
            ("step:1",),
            {"active_environment_resources": [{"process_id": "proc-1", "status": "running"}]},
        )

    orchestrator = GoalActionOrchestrator.for_task(
        "完成长期目标",
        run_dir=tmp_path,
        action_executor=action,
        async_decide=invalid_decide,
    )
    await orchestrator.start(
        "完成长期目标",
        initial_subgoals=InitialGoalPlan("先观察", ("进入世界",), "{}"),
    )

    if resume_review:
        async def interrupted(_goal, _observation):
            raise RuntimeError("interrupted before response")

        orchestrator.async_decide = interrupted
        with pytest.raises(RuntimeError, match="interrupted"):
            await orchestrator.run_action_turn()
        orchestrator = GoalActionOrchestrator.load(
            tmp_path, action_executor=action, async_decide=invalid_decide,
        )
        await orchestrator.review_and_dispatch()
        report = orchestrator.handoff.latest_report
    else:
        report = await orchestrator.run_action_turn()

    assert orchestrator.latest_review is not None
    assert orchestrator.latest_review.kind == "action_autonomous"
    assert orchestrator.handoff.state.value == "current_goal"
    assert orchestrator.handoff.active_authorization is not None
    assert orchestrator.handoff.active_authorization.task_id != report.authorization_id
    assert "自主判断" in orchestrator.handoff.active_authorization.goal_failure_notice
    persisted = json.loads((tmp_path / "action_handoff.json").read_text())
    assert persisted["latest_report"]["report_id"] == report.report_id
    assert persisted["latest_report"]["extras"]["active_environment_resources"][0]["status"] == "running"
    assert orchestrator.goal_agent.runtime.tree.focus().status == "open"
    reflection = json.loads((tmp_path / "goal_reflections.jsonl").read_text().splitlines()[-1])
    assert reflection["outcome"] == "action_autonomous"
    assert "未结构化的反思" in reflection["raw_model_response"]

    async def valid_decide(_goal, _observation):
        return GoalDecision.root_completed("证据足以完成", completion_evidence_refs=("step:1",))

    restored = GoalActionOrchestrator.load(
        tmp_path, action_executor=action, async_decide=valid_decide,
    )
    assert restored.handoff.state.value == "current_goal"
    assert restored.handoff.active_authorization == orchestrator.handoff.active_authorization
    await restored.run_action_turn()
    assert restored.latest_review.kind == "completed_root"


@pytest.mark.asyncio
async def test_fewer_than_three_failed_attempts_do_not_release_goal_review(tmp_path):
    async def action(_task):
        return "需要讨论", (), {}

    async def incomplete_retry(_goal, _observation):
        raise StructuredOutputError("goal_reflection", [
            StructuredAttempt(i, "stop", "", None, "empty") for i in (1, 2)
        ])

    orchestrator = GoalActionOrchestrator.for_task(
        "核实结果", run_dir=tmp_path, action_executor=action, async_decide=incomplete_retry,
    )
    await orchestrator.start("核实结果", initial_subgoals=["核实结果"])
    await orchestrator.run_action_turn()
    assert orchestrator.handoff.state.value == "waiting_for_goal"
    assert orchestrator.latest_review.kind == "reflection_retryable"
    assert not orchestrator.handoff.active_authorization.goal_failure_notice
