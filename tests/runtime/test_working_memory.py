"""Phase 0 Working Memory 契约测试（设计文档第12章断言）。"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.runtime.agent import WorkingMemoryHook
from sn_agent.runtime.decision_postprocess import (
    check_action_safety,
    parse_decision,
)
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.runner import AgentRunner, AgentRunSpec
from sn_agent.runtime.trace import AgentStep, TraceRecorder, utc_now_iso
from sn_agent.runtime.working_memory import DEFAULT_WORKING_MEMORY, WorkingMemoryStore

SYSTEM_WITH_WM = (
    "系统指令\n\n"
    "[STATUS SNAPSHOT PROTOCOL]\n"
    "## Decision Block\n"
    '```json\n{"reasoning": "理由"}\n```'
)


















def _decision_text(wm: str, reasoning: str = "理由", trailing: str = "") -> str:
    block = json.dumps({"working_memory": wm, "reasoning": reasoning}, ensure_ascii=False)
    return f"```json\n{block}\n```\n{trailing}"


def _reasoning_text(reasoning: str = "理由", trailing: str = "") -> str:
    block = json.dumps({"reasoning": reasoning}, ensure_ascii=False)
    return f"```json\n{block}\n```\n{trailing}"


def _make_setup(tmp_path, start_step: int = 0):
    run_dir = tmp_path / "runs" / "s1"
    store = WorkingMemoryStore(run_dir)
    recorder = TraceRecorder(run_dir)
    hook = WorkingMemoryHook(store, recorder, transcript=None, start_step=start_step)
    return run_dir, store, recorder, hook


def _make_provider(responses: list[LLMResponse], captured: list[list[dict]]):
    provider = MagicMock()
    calls = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        captured.append([dict(m) for m in messages])
        resp = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return resp

    provider.chat_with_retry = chat_with_retry
    return provider


def _make_tools(result: str = "tool result"):
    tools = MagicMock()
    tools.get_definitions.return_value = []
    tools.execute = AsyncMock(return_value=result)
    return tools


def _spec(hook, tools, max_iterations: int = 10) -> AgentRunSpec:
    return AgentRunSpec(
        initial_messages=[
            {"role": "system", "content": SYSTEM_WITH_WM},
            {"role": "user", "content": "做任务"},
        ],
        tools=tools,
        model="test-model",
        max_iterations=max_iterations,
        max_tool_result_chars=16000,
        hook=hook,
    )


def _tc(name: str = "list_dir", args: dict | None = None, id_: str = "call_1") -> ToolCallRequest:
    return ToolCallRequest(id=id_, name=name, arguments=args or {"path": "."})


class _FakeStatusProvider:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def chat_with_retry(self, *, messages, **kwargs):
        payload = json.loads(messages[-1]["content"])
        self.calls.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
        step = payload["current_observation"]["step"]
        return LLMResponse(content=f"status: summarized step {step}", tool_calls=[], usage={})


class _EmptyStatusProvider:
    async def chat_with_retry(self, *, messages, **kwargs):
        return LLMResponse(content="", tool_calls=[], usage={})


class _ErrorStatusProvider:
    async def chat_with_retry(self, *, messages, **kwargs):
        return LLMResponse(
            content="connection reset",
            tool_calls=[],
            finish_reason="error",
            usage={},
            error_kind="connection",
            error_type="api_connection_error",
            error_code="ECONNRESET",
            error_status_code=503,
        )


class _ReasoningOnlyStatusProvider:
    async def chat_with_retry(self, *, messages, **kwargs):
        return LLMResponse(
            content=None,
            tool_calls=[],
            finish_reason="stop",
            usage={"input_tokens": 12, "output_tokens": 4},
            reasoning_content="I can infer the state, but no final text was emitted.",
            thinking_blocks=[{"type": "thinking"}],
        )


class _EchoStatusProvider:
    async def chat_with_retry(self, *, messages, **kwargs):
        payload = json.loads(messages[-1]["content"])
        return LLMResponse(
            content=payload["previous_status"],
            tool_calls=[],
            usage={},
        )


# ---------------------------------------------------------------------------
# test_wm_update：decision block 完整覆盖记忆并落 memory.md / history.jsonl
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_wm_update(tmp_path):
    run_dir, store, recorder, hook = _make_setup(tmp_path)
    captured: list[list[dict]] = []
    provider = _make_provider([
        LLMResponse(content=_decision_text("步骤一完成"), tool_calls=[_tc()], usage={}),
        LLMResponse(content=_decision_text("全部完成", trailing="最终答案"), tool_calls=[], usage={}),
    ], captured)
    result = await AgentRunner(provider).run(_spec(hook, _make_tools()))

    assert store.current == "全部完成"
    assert result.final_content == "最终答案"

    memory_md = (run_dir / "memory.md").read_text(encoding="utf-8")
    assert "## Current" in memory_md
    assert "全部完成" in memory_md
    # 历史倒序保留每个发生更新的 step 快照
    history_part = memory_md.split("## History")[1]
    assert "### Step 2" in history_part and "全部完成" in history_part
    assert "### Step 1" in history_part and "步骤一完成" in history_part

    lines = (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    step1 = AgentStep.from_json(lines[0])
    step2 = AgentStep.from_json(lines[1])
    assert step1.step == 1 and step1.working_memory == "步骤一完成"
    assert "list_dir" in step1.action and step1.environment_response == "tool result"
    assert step2.step == 2 and step2.action == "final_answer"
    assert step2.working_memory == "全部完成" and step2.environment_response == ""


@pytest.mark.asyncio
async def test_structured_tool_progress_is_persisted_in_step(tmp_path):
    _, _, recorder, hook = _make_setup(tmp_path)
    provider = _make_provider([
        LLMResponse(content=_decision_text("working"), tool_calls=[_tc()], usage={}),
        LLMResponse(content=_decision_text("done", trailing="ok"), tool_calls=[], usage={}),
    ], [])
    tools = _make_tools()
    tools.execute = AsyncMock(
        return_value={"status": "success", "progress": {"value": 0.75}}
    )
    await AgentRunner(provider).run(_spec(hook, tools))
    assert recorder.read_steps()[0].objective_progress == 0.75














# ---------------------------------------------------------------------------
# test_wm_parse_failure：形似结构化解析失败 ⇒ 工具不执行、合成 rejection、下一轮自愈
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_wm_parse_failure(tmp_path):
    run_dir, store, recorder, hook = _make_setup(tmp_path)
    captured: list[list[dict]] = []
    provider = _make_provider([
        # 无右括号的半截 block：形似结构化但三级解析都失败
        LLMResponse(content='{"working_memory": "半截', tool_calls=[_tc()], usage={}),
        LLMResponse(content=_decision_text("自愈成功"), tool_calls=[_tc(id_="call_2")], usage={}),
        LLMResponse(content=_decision_text("完成", trailing="答案"), tool_calls=[], usage={}),
    ], captured)
    tools = _make_tools()
    result = await AgentRunner(provider).run(_spec(hook, tools))

    # 第一轮工具未执行，只有第二轮执行了
    assert tools.execute.await_count == 1
    # 拒绝 result 已作为 tool 消息反馈模型（第二次请求可见）
    second_call = captured[1]
    rejections = [m for m in second_call if m.get("role") == "tool" and "Action rejected" in str(m.get("content"))]
    assert len(rejections) == 1
    assert result.final_content == "答案"
    assert store.current == "完成"
    # 拒发轮也记步（environment_response = 拒绝原因）
    lines = (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert "Action rejected" in AgentStep.from_json(lines[0]).environment_response


# ---------------------------------------------------------------------------
# test_wm_unsafe_action：拒绝裸结构化载荷及超长命令，允许脚本读取记忆字段
# ---------------------------------------------------------------------------

def test_check_action_safety_rules():
    assert check_action_safety("exec", {"command": '{"working_memory": "x"}'}) is not None
    assert check_action_safety("exec", {"command": "```bash\nls\n```"}) is not None
    assert check_action_safety("exec", {"command": "echo working_memory"}) is None
    assert check_action_safety("exec", {"command": "x" * 5000}) is not None
    assert check_action_safety("exec", {"command": "ls -la"}) is None
    # 非命令类工具不检查
    assert check_action_safety("write_file", {"content": '{"working_memory": 1}'}) is None


@pytest.mark.asyncio
async def test_script_reading_working_memory_field_reaches_tool(tmp_path):
    _, _, _, hook = _make_setup(tmp_path)
    command = (
        "python3 - <<'PY'\nimport json\n"
        "with open('history.jsonl') as history:\n"
        "    for line in history:\n"
        "        print(json.loads(line).get('working_memory', '')[:1500])\nPY"
    )
    provider = _make_provider([
        LLMResponse(content=_decision_text("查找证据"),
                    tool_calls=[_tc(name="exec", args={"command": command})], usage={}),
        LLMResponse(content=_decision_text("已查证", trailing="完成"), tool_calls=[], usage={}),
    ], [])
    tools = _make_tools()
    await AgentRunner(provider).run(_spec(hook, tools))
    tools.execute.assert_awaited_once_with("exec", {"command": command})


@pytest.mark.asyncio
async def test_wm_unsafe_action(tmp_path):
    run_dir, store, recorder, hook = _make_setup(tmp_path)
    captured: list[list[dict]] = []
    provider = _make_provider([
        LLMResponse(
            content=_decision_text("准备执行"),
            tool_calls=[_tc(name="exec", args={"command": '{"working_memory": "泄漏"}'})],
            usage={},
        ),
        LLMResponse(content=_decision_text("完成", trailing="答案"), tool_calls=[], usage={}),
    ], captured)
    tools = _make_tools()
    result = await AgentRunner(provider).run(_spec(hook, tools))

    assert tools.execute.await_count == 0
    assert result.final_content == "答案"
    # decision block 合法：即使动作被拒，WM 覆盖仍生效
    lines = (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert AgentStep.from_json(lines[0]).working_memory == "准备执行"


# ---------------------------------------------------------------------------
# test_wm_trajectory：历史消息无 decision block；WM 不进入 Action 请求；
# system 前缀跨轮不变（P3⑨ prompt cache 稳定）
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_wm_trajectory(tmp_path):
    run_dir, store, recorder, hook = _make_setup(tmp_path)
    captured: list[list[dict]] = []
    provider = _make_provider([
        LLMResponse(content=_decision_text("记忆v1"), tool_calls=[_tc()], usage={}),
        LLMResponse(content=_decision_text("记忆v2"), tool_calls=[_tc(id_="call_2")], usage={}),
        LLMResponse(content=_decision_text("记忆v3", trailing="答案"), tool_calls=[], usage={}),
    ], captured)
    await AgentRunner(provider).run(_spec(hook, _make_tools()))

    # Fresh boilerplate has no task evidence and is not injected.
    assert captured[0][-1] == {"role": "user", "content": "做任务"}

    third_call = captured[2]
    system = third_call[0]
    assert system["role"] == "system"
    # system 前缀跨轮字节不变（prompt cache 稳定）：system 不承载 WM 动态值
    assert all(call[0]["content"] == system["content"] for call in captured)
    assert "[WORKING MEMORY]" not in system["content"]
    assert "记忆v1" not in system["content"] and "记忆v2" not in system["content"]
    # 最新 WM 只落盘，不进入任何 Action 请求。
    assert "记忆v1" not in json.dumps(third_call, ensure_ascii=False)
    assert "记忆v2" not in json.dumps(third_call, ensure_ascii=False)
    # 非 system 消息中无 decision block 残留
    for m in third_call[1:]:
        assert "working_memory" not in str(m.get("content", ""))


# ---------------------------------------------------------------------------
# test_wm_resume：三级回退 + step 续编
# ---------------------------------------------------------------------------

def test_wm_resume_from_history(tmp_path):
    run_dir = tmp_path / "runs" / "s1"
    recorder = TraceRecorder(run_dir)
    for i in range(1, 6):
        recorder.append_step(AgentStep(
            step=i, timestamp=utc_now_iso(), action="x", reasoning="",
            working_memory=f"wm-{i}", environment_response="",
        ))
    wm, max_step = WorkingMemoryStore.recover(run_dir)
    assert wm == "wm-5" and max_step == 5
    hook = WorkingMemoryHook(WorkingMemoryStore(run_dir, wm), recorder, start_step=max_step)
    assert hook._next_step == 6


def test_wm_resume_from_memory_md(tmp_path):
    run_dir = tmp_path / "runs" / "s2"
    run_dir.mkdir(parents=True)
    (run_dir / "memory.md").write_text(
        "# Working Memory\n\n## Current\n\n来自memory.md\n\n## History\n", encoding="utf-8"
    )
    wm, max_step = WorkingMemoryStore.recover(run_dir)
    assert wm == "来自memory.md" and max_step == 0


def test_wm_resume_default(tmp_path):
    wm, max_step = WorkingMemoryStore.recover(tmp_path / "runs" / "s3")
    assert wm == DEFAULT_WORKING_MEMORY and max_step == 0


def test_memory_md_history_deduplicates_unchanged_snapshots(tmp_path):
    store = WorkingMemoryStore(tmp_path)
    store.update("同一状态", step=1)
    store.update("同一状态", step=2)

    memory_md = (tmp_path / "memory.md").read_text(encoding="utf-8")
    history_part = memory_md.split("## History")[1]
    assert history_part.count("同一状态") == 1
    assert "### Step 2" not in history_part
    assert "### Step 1" in history_part




# ---------------------------------------------------------------------------
# test_wm_empty_no_overwrite：空 working_memory 不覆盖
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_wm_empty_no_overwrite(tmp_path):
    run_dir, store, recorder, hook = _make_setup(tmp_path)
    captured: list[list[dict]] = []
    provider = _make_provider([
        LLMResponse(content=_decision_text("有效记忆"), tool_calls=[_tc()], usage={}),
        LLMResponse(content=_decision_text(""), tool_calls=[_tc(id_="call_2")], usage={}),
        LLMResponse(content=_decision_text("", trailing="答案"), tool_calls=[], usage={}),
    ], captured)
    await AgentRunner(provider).run(_spec(hook, _make_tools()))

    assert store.current == "有效记忆"
    lines = (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert all(AgentStep.from_json(line).working_memory == "有效记忆" for line in lines)


# ---------------------------------------------------------------------------
# parse_decision 三级解析单测
# ---------------------------------------------------------------------------

def test_parse_decision_levels():
    # 1) 完整 JSON
    d = parse_decision('{"reasoning": "b"}')
    assert d.parse_ok and d.working_memory is None and d.reasoning == "b"
    d = parse_decision('{"working_memory": "a", "reasoning": "b"}')
    assert d.parse_ok and d.working_memory == "a" and d.reasoning == "b" and d.stripped_text == ""
    # 2) fenced 块 + 尾随文本
    d = parse_decision('```json\n{"working_memory": "a", "reasoning": "b"}\n```\n后续文本')
    assert d.parse_ok and d.stripped_text == "后续文本"
    # 3) 前缀片段（尾随文本粘连）
    d = parse_decision('{"working_memory": "a", "reasoning": "b"}接着调用工具')
    assert d.parse_ok and d.working_memory == "a" and d.stripped_text == "接着调用工具"
    # 无 block：容忍（不拒发不覆盖）
    d = parse_decision("普通文本")
    assert not d.parse_ok and not d.structured_like and d.stripped_text == "普通文本"
    # 形似结构化但坏
    d = parse_decision('{"reasoning": "半截')
    assert not d.parse_ok and d.structured_like
    d = parse_decision('{"working_memory": "半截')
    assert not d.parse_ok and d.structured_like
