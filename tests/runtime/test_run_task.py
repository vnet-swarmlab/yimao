"""run_task 端到端测试（FakeProvider 驱动，验证 Phase 0 持久化三件套 + transcript）。"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.trace import AgentStep, TraceRecorder

pytestmark = pytest.mark.usefixtures("action_executor_only")


def _decision(wm: str, trailing: str = "") -> str:
    return f'```json\n{json.dumps({"working_memory": wm, "reasoning": "r"}, ensure_ascii=False)}\n```\n{trailing}'


@pytest.mark.asyncio
async def test_run_task_e2e(tmp_path, monkeypatch):
    responses = [
        LLMResponse(
            content=_decision("已开始"),
            tool_calls=[ToolCallRequest(id="c1", name="exec", arguments={"command": "echo hi"})],
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        ),
        LLMResponse(
            content=_decision("已看到输出"),
            tool_calls=[ToolCallRequest(id="c2", name="exec", arguments={"command": "echo again"})],
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        ),
        LLMResponse(content=_decision("任务完成", trailing="最终答案"), tool_calls=[], usage={}),
    ]
    calls = {"n": 0}
    captured: list[list[dict]] = []

    async def chat_with_retry(*, messages, **kwargs):
        captured.append([dict(m) for m in messages])
        resp = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return resp

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)

    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")

    from sn_agent.runtime.agent import run_task

    result = await run_task("测试任务", config=config, session_id="e2e-1")

    assert result.final_content == "最终答案"
    assert result.session_id == "e2e-1"
    assert result.steps == 3
    assert result.stop_reason == "completed"
    assert result.task_outcome == "unverified"

    run_dir = tmp_path / "data" / "runs" / "e2e-1"
    assert result.run_dir == run_dir

    # history.jsonl：两轮工具 + 终局 = 3 行
    lines = (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    steps = [AgentStep.from_json(line) for line in lines]
    assert [s.step for s in steps] == [1, 2, 3]
    assert "echo hi" in steps[0].action and "hi" in steps[0].environment_response
    assert steps[2].action == "final_answer" and steps[2].working_memory.startswith("[FOCUS]")
    assert all(step.segment_id == "seg-g0-1" for step in steps)

    goal_state = json.loads((run_dir / "goal_state.json").read_text(encoding="utf-8"))
    assert goal_state["tree"]["nodes"][0]["description"] == "测试任务"
    checkpoints = (run_dir / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines()
    assert checkpoints
    segments = TraceRecorder(run_dir).read_segments()
    assert len(segments) == 1 and segments[0].status == "completed"
    assert segments[0].end_step == 3

    # memory.md：Current 置顶 + 历史倒序
    memory_md = (run_dir / "memory.md").read_text(encoding="utf-8")
    assert "[FOCUS]" in memory_md.split("## History")[0]

    # session.json
    meta = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    assert meta["session_id"] == "e2e-1"
    assert meta["harness_id"] == "root"
    assert meta["status"] == "completed"
    assert meta["run_status"] == "finished"
    assert meta["task_outcome"] == "unverified"
    assert meta["steps"] == 3

    # transcript
    transcript = (tmp_path / "data" / "transcripts" / "session-e2e-1.log").read_text(encoding="utf-8")
    assert "测试任务" in transcript and "最终答案" in transcript

    # system prompt 含 decision 协议但不承载 WM；工作记忆也不进入 Action 请求。
    final_call = captured[2]
    assert final_call[0]["role"] == "system"
    assert "Decision Protocol" in final_call[0]["content"]
    assert "[/WORKING MEMORY]" not in final_call[0]["content"]
    assert "根据环境最新反馈推进" not in final_call[0]["content"]
    assert "已看到输出" not in final_call[0]["content"]
    assert all(call[0]["content"] == final_call[0]["content"] for call in captured)
    assert "已看到输出" not in json.dumps(final_call, ensure_ascii=False)
    # v3 layout: exactly one state/focus block, and it is the final message.
    state_messages = [m for m in final_call if str(m.get("content", "")).startswith("[TASK STATE]")]
    assert len(state_messages) == 1 and final_call[-1] is state_messages[0]
    assert "[FOCUS]" in final_call[-1]["content"]
    assert "[USER INSTRUCTION ANCHOR]" in final_call[1]["content"]
    for m in final_call[1:]:
        assert "working_memory" not in str(m.get("content", ""))


@pytest.mark.asyncio
async def test_run_task_resume_continues_steps(tmp_path, monkeypatch):
    provider = MagicMock()

    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(content=_decision("续跑记忆", trailing="续跑答案"), tool_calls=[], usage={})

    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)

    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")

    # 预置 5 步历史
    from sn_agent.runtime.trace import utc_now_iso

    run_dir = tmp_path / "data" / "runs" / "resume-1"
    recorder = TraceRecorder(run_dir)
    from sn_agent.runtime.goal_decomposition_loop import GoalDecompositionLoop
    from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree

    GoalDecompositionLoop(GoalEvolutionTree("原始长期目标")).save(run_dir / "goal_state.json")
    from sn_agent.runtime.ledger import LedgerStore

    LedgerStore(run_dir)  # a v3 run carries ledger.json from its first moment
    for i in range(1, 6):
        recorder.append_step(AgentStep(
            step=i, timestamp=utc_now_iso(), action="x", reasoning="",
            working_memory=f"wm-{i}", environment_response="",
        ))

    from sn_agent.runtime.agent import run_task

    result = await run_task("继续任务", config=config, session_id="resume-1", resume=True)

    lines = (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert AgentStep.from_json(lines[-1]).step == 6
    assert AgentStep.from_json(lines[-1]).segment_id == "seg-g0-6"
    assert result.steps == 6
    restored = json.loads((run_dir / "goal_state.json").read_text(encoding="utf-8"))
    assert restored["tree"]["nodes"][0]["description"] == "原始长期目标"


async def test_run_task_refuses_to_resume_v2_run(tmp_path):
    """R-52: runs without a ledger are read-only and left untouched."""
    from sn_agent.runtime.agent import run_task

    from sn_agent.config.schema import Config

    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    run_dir = tmp_path / "data" / "runs" / "old-v2"
    TraceRecorder(run_dir).append_step(AgentStep(
        step=1, timestamp="t", action="x", reasoning="", working_memory="wm", environment_response="",
    ))
    before = {path.name: path.read_bytes() for path in run_dir.iterdir()}
    with pytest.raises(ValueError, match="v3 不支持续跑"):
        await run_task("继续", config=config, session_id="old-v2", resume=True)
    assert {path.name: path.read_bytes() for path in run_dir.iterdir()} == before
