"""AgentSession 多轮会话测试（FakeProvider 驱动）。"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.trace import AgentStep

pytestmark = pytest.mark.usefixtures("action_executor_only")


def _decision(wm: str, trailing: str = "") -> str:
    return f'```json\n{json.dumps({"working_memory": wm, "reasoning": "r"}, ensure_ascii=False)}\n```\n{trailing}'


def _patch_provider(monkeypatch, chat_with_retry):
    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    provider.aclose = AsyncMock()
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)
    return provider


@pytest.mark.asyncio
async def test_session_closes_provider_before_event_loop_exits(tmp_path, monkeypatch):
    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(content=_decision("done", trailing="ok"), tool_calls=[], usage={})

    provider = _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=_config(tmp_path), session_id="provider-close")
    await session.close()
    provider.aclose.assert_awaited_once()
    assert session._provider is None


def _config(tmp_path) -> Config:
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    return config


@pytest.mark.asyncio
async def test_session_multi_turn(tmp_path, monkeypatch):
    # 第一轮：一次工具调用 + 终局；第二轮：直接终局
    responses = [
        LLMResponse(
            content=_decision("轮1进行中"),
            tool_calls=[ToolCallRequest(id="c1", name="exec", arguments={"command": "echo hi"})],
            usage={},
        ),
        LLMResponse(content=_decision("轮1完成", trailing="答案一"), tool_calls=[], usage={}),
        LLMResponse(content=_decision("轮2完成", trailing="答案二"), tool_calls=[], usage={}),
    ]
    calls = {"n": 0}
    captured: list[list[dict]] = []

    async def chat_with_retry(*, messages, **kwargs):
        captured.append([dict(m) for m in messages])
        resp = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return resp

    _patch_provider(monkeypatch, chat_with_retry)

    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=_config(tmp_path), session_id="multi-1")
    try:
        r1 = await session.send("第一个任务")
        assert r1.final_content == "答案一"
        assert r1.steps == 2

        r2 = await session.send("第二个任务")
        assert r2.final_content == "答案二"
        # step 编号跨轮连续：轮2 的终局是第 3 步
        assert r2.steps == 3
    finally:
        await session.close()

    # 第二轮请求包含第一轮完整对话（真多轮）
    turn2_msgs = captured[2]
    joined = json.dumps(turn2_msgs, ensure_ascii=False)
    assert "第一个任务" in joined
    assert "答案一" in joined
    assert "第二个任务" in joined
    # 历史消息不残留 decision block
    for m in turn2_msgs[1:]:
        assert "working_memory" not in str(m.get("content", ""))
    # system 与 Action 上下文都不承载 WM 内容（跨轮保持稳定）。
    assert turn2_msgs[0]["role"] == "system"
    assert "[/WORKING MEMORY]" not in turn2_msgs[0]["content"]
    assert "根据环境最新反馈推进" not in turn2_msgs[0]["content"]
    assert "轮1完成" not in turn2_msgs[0]["content"]
    assert "轮1完成" not in json.dumps(turn2_msgs, ensure_ascii=False)

    run_dir = tmp_path / "data" / "runs" / "multi-1"
    lines = (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert [AgentStep.from_json(line).step for line in lines] == [1, 2, 3]

    meta = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    assert meta["turns"] == 2
    assert meta["steps"] == 3
    assert meta["task"] == "第一个任务"
    assert meta["status"] == "completed"

    # working_memory 属性反映最新 WM
    assert session.working_memory.startswith("[FOCUS]")  # v3: per-step focus card


async def test_new_turn_clears_previous_completion_and_progress_assessments(tmp_path, monkeypatch):
    run_path = tmp_path / "data" / "runs" / "stale-evaluation" / "session.json"
    seen = []

    async def chat_with_retry(*, messages, **kwargs):
        seen.append(json.loads(run_path.read_text()))
        return LLMResponse(content="acknowledged")

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime.agent import AgentSession

    config = _config(tmp_path)
    session = await AgentSession.create(config=config, session_id="stale-evaluation")
    try:
        await session.send("inspect task")
        session._session_meta.update({
            "judge_verdict": "pass", "judge_version": "completion-test", "judge_scope": "completion",
            "progress_verdict": "pass", "progress_score": 1.0, "progress_version": "progress-judge-v3",
        })
        await session.send("continue checking")
    finally:
        await session.close()
    assert seen[-1]["status"] == "running"
    assert not any(key in seen[-1] for key in (
        "judge_verdict", "judge_version", "judge_scope", "progress_score", "progress_verdict", "progress_version",
    ))


async def test_quota_interruption_roundtrips_tool_results_through_resume(tmp_path, monkeypatch):
    responses = iter([
        LLMResponse(content="inspect", tool_calls=[ToolCallRequest(
            id="state", name="exec", arguments={"command": "printf 'fresh-quota-state-6428'"},
        )]),
        LLMResponse(content="ORG_MONTHLY_QUOTA_EXHAUSTED", finish_reason="error",
                    error_code="ORG_MONTHLY_QUOTA_EXHAUSTED", error_status_code=403),
        LLMResponse(content="resumed inspection"),
    ])

    async def chat_with_retry(*, messages, **kwargs):
        return next(responses)

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime.agent import AgentSession

    config = _config(tmp_path)
    first = await AgentSession.create(config=config, session_id="quota-resume")
    try:
        result = await first.send("inspect the local state")
        assert result.stop_reason == "provider_quota_exhausted"
        assert result.task_outcome == "incomplete"
    finally:
        await first.close()
    resumed = await AgentSession.create(config=config, session_id="quota-resume", resume=True)
    try:
        assert any(m.get("role") == "tool" and "fresh-quota-state-6428" in str(m.get("content"))
                   for m in resumed.messages)
        assert (await resumed.send("continue inspection")).final_content == "resumed inspection"
    finally:
        await resumed.close()


@pytest.mark.asyncio
async def test_session_send_failure_rolls_back_messages(tmp_path, monkeypatch):
    calls = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return LLMResponse(content=_decision("好的", trailing="第一轮答案"), tool_calls=[], usage={})
        raise RuntimeError("provider 崩了")

    _patch_provider(monkeypatch, chat_with_retry)

    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=_config(tmp_path), session_id="rollback-1")
    try:
        await session.send("正常轮")
        before = list(session.messages)

        with pytest.raises(RuntimeError):
            await session.send("失败轮")
        # 消息历史回滚到失败前，保证下一轮序列合法
        assert session.messages == before
        meta = json.loads((session.run_dir / "session.json").read_text(encoding="utf-8"))
        assert meta["status"] == "interrupted"
        assert "RuntimeError" in meta["error"]
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_session_find_tool(tmp_path, monkeypatch):
    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(content=_decision("done", trailing="ok"), tool_calls=[], usage={})

    _patch_provider(monkeypatch, chat_with_retry)

    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=_config(tmp_path), session_id="tool-1")
    try:
        assert session.find_tool("task_plan") is not None
        assert session.find_tool("不存在") is None
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_root_session_records_usage_without_dashboard_but_evaluation_does_not(
    tmp_path, monkeypatch,
):
    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(content=_decision("done", trailing="ok"), tool_calls=[], usage={})

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime.agent import AgentSession

    # 用量台账与看板解耦：默认不开看板的根会话也记录。
    root = await AgentSession.create(config=_config(tmp_path), session_id="usage-root")
    evaluation = await AgentSession.create(
        config=_config(tmp_path), session_id="usage-eval", evaluation_mode=True,
    )
    try:
        assert root._usage_monitor is not None
        assert root._usage_monitor.path == root.run_dir / "llm_usage.jsonl"
        assert root._provider.usage_monitor is root._usage_monitor
        assert evaluation._usage_monitor is None
    finally:
        await root.close()
        await evaluation.close()


@pytest.mark.asyncio
async def test_evaluation_session_excludes_self_modifying_tools(tmp_path, monkeypatch):
    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(content=_decision("done", trailing="ok"), tool_calls=[], usage={})

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(
        config=_config(tmp_path), session_id="evaluation-tools", evaluation_mode=True
    )
    try:
        assert session.find_tool("exec") is not None
        assert session.find_tool("task_plan") is not None
        assert session.find_tool("skill") is None
        assert session.find_tool("define_tool") is None
    finally:
        await session.close()




@pytest.mark.asyncio
async def test_external_web_tools_follow_the_config_flag(tmp_path, monkeypatch):
    """网络出口按显式配置开启：enable=True 必须真的拿到工具。

    此前这里断言的是「即使配置开启也不注册」。停滞恢复提示（utils/runtime.py）
    会指示模型改用 web_search 换路，硬禁用会让那条换路建议指向不存在的出口。
    """
    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(content=_decision("done", trailing="ok"), tool_calls=[], usage={})

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime.agent import AgentSession

    config = _config(tmp_path)
    config.tools.web.enable = True
    session = await AgentSession.create(config=config, session_id="external-web-on")
    try:
        assert session.find_tool("web_search") is not None
        assert session.find_tool("web_fetch") is not None
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_external_web_tools_absent_when_not_configured(tmp_path, monkeypatch):
    """schema 默认 False：升级不会让存量部署凭空获得网络出口。"""
    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(content=_decision("done", trailing="ok"), tool_calls=[], usage={})

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.config.schema import Config
    from sn_agent.runtime.agent import AgentSession

    assert Config().tools.web.enable is False
    config = _config(tmp_path)
    config.tools.web.enable = False
    session = await AgentSession.create(config=config, session_id="external-web-off")
    try:
        assert session.find_tool("web_search") is None
        assert session.find_tool("web_fetch") is None
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_session_registers_persistent_python_and_closes_its_interpreter(tmp_path, monkeypatch):
    async def chat_with_retry(*, messages, tools, **kwargs):
        return LLMResponse(content=_decision("ready", trailing="ok"), tool_calls=[], usage={})

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=_config(tmp_path), session_id="python-tool")
    kernel = None
    try:
        tool = session.find_tool("python")
        assert tool is not None and tool.result_kind == "process"
        await tool.execute(code="kept = 5")
        assert (await tool.execute(code="kept"))["result"] == "5"
        kernel = tool.kernel
        proc = kernel._proc
        # Goal handoffs gather live resources from every tool's `kernel.list()`.
        resources = [
            r for name in session.registry.tool_names
            for r in getattr(getattr(session.registry.get(name), "kernel", None), "list", lambda: {})().get("processes", [])
            if r.get("status") == "running"
        ]
        assert any(r["process_id"] == "python" for r in resources)
    finally:
        await session.close()
    assert proc.returncode is not None


async def test_session_omits_python_when_disabled(tmp_path, monkeypatch):
    async def chat_with_retry(*, messages, tools, **kwargs):
        return LLMResponse(content=_decision("ready", trailing="ok"), tool_calls=[], usage={})

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime.agent import AgentSession

    config = _config(tmp_path)
    config.tools.python.enable = False
    session = await AgentSession.create(config=config, session_id="no-python-tool")
    try:
        assert session.find_tool("python") is None
        assert session.find_tool("exec") is not None
    finally:
        await session.close()


async def test_session_keeps_generic_execution_tools_for_remote_tasks(tmp_path, monkeypatch):
    captured = {}

    async def chat_with_retry(*, messages, tools, **kwargs):
        captured["messages"] = messages
        captured["tools"] = tools
        return LLMResponse(content=_decision("ready", trailing="ok"), tool_calls=[], usage={})

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=_config(tmp_path), session_id="remote-task")
    try:
        await session.send("连接远程服务并执行有界任务")
        assert session.find_tool("exec") is not None
        assert session.find_tool("write_stdin") is not None
        names = {
            item.get("function", {}).get("name", item.get("name"))
            for item in captured["tools"]
        }
        assert {"exec", "write_stdin"} <= names
        assert "# Execution" in captured["messages"][0]["content"]
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_framework_analysis_keeps_normal_coding_profile(tmp_path, monkeypatch):
    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(content=_decision("done", trailing="ok"), tool_calls=[], usage={})

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=_config(tmp_path), session_id="framework-analysis")
    try:
        await session.send("分析远程执行轨迹并优化当前框架代码")
        assert session.find_tool("exec") is not None
    finally:
        await session.close()


async def test_python_tool_inherits_configured_path_settings(tmp_path, monkeypatch):
    lib_dir, bin_dir = tmp_path / "lib", tmp_path / "bin"
    lib_dir.mkdir()
    bin_dir.mkdir()
    (lib_dir / "extra_lib.py").write_text("VALUE = 'configured'\n", encoding="utf-8")
    helper = bin_dir / "hello_tool"
    helper.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    helper.chmod(0o755)
    monkeypatch.setenv("PYTHONPATH", str(lib_dir))

    async def chat_with_retry(*, messages, tools, **kwargs):
        return LLMResponse(content=_decision("ready", trailing="ok"), tool_calls=[], usage={})

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime.agent import AgentSession

    config = _config(tmp_path)
    config.tools.exec.allowed_env_keys = ["PYTHONPATH"]
    config.tools.exec.path_append = str(bin_dir)
    session = await AgentSession.create(config=config, session_id="python-env")
    try:
        tool = session.find_tool("python")
        result = await tool.execute(code="import extra_lib, shutil\n(extra_lib.VALUE, bool(shutil.which('hello_tool')))")
        assert result["result"] == "('configured', True)"
    finally:
        await session.close()


async def test_stopping_a_turn_stops_python_loops_that_outlived_their_call(tmp_path, monkeypatch):
    async def chat_with_retry(*, messages, tools, **kwargs):
        return LLMResponse(content=_decision("ready", trailing="ok"), tool_calls=[], usage={})

    _patch_provider(monkeypatch, chat_with_retry)
    from sn_agent.runtime import agent as agent_module
    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=_config(tmp_path), session_id="python-stop")
    try:
        tool = session.find_tool("python")
        started = await tool.execute(code="import time\nwhile True:\n    time.sleep(0.05)", wait_ms=100)
        assert started["status"] == "running"

        async def cancelled(self, spec):
            raise asyncio.CancelledError

        monkeypatch.setattr(agent_module.AgentRunner, "run", cancelled)
        with pytest.raises(asyncio.CancelledError):
            await session.send("go on")

        assert not tool.kernel.running
    finally:
        await session.close()
