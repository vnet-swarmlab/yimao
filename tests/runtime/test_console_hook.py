"""ConsoleHook 渲染测试（StringIO Console 注入，经 run_task 全链路驱动）。"""

from __future__ import annotations

import json
import re
from io import StringIO
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from sn_agent.config.schema import Config
from sn_agent.console import ConsoleHook
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest

pytestmark = pytest.mark.usefixtures("action_executor_only")


def _decision(wm: str, reasoning: str = "推理理由", trailing: str = "") -> str:
    payload = json.dumps({"working_memory": wm, "reasoning": reasoning}, ensure_ascii=False)
    return f"```json\n{payload}\n```\n{trailing}"


def _patch_provider(monkeypatch, responses: list[LLMResponse]):
    calls = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        resp = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return resp

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)


def _config(tmp_path) -> Config:
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    return config


def _make_console() -> tuple[Console, StringIO]:
    buf = StringIO()
    return Console(file=buf, width=200, force_terminal=False), buf


@pytest.mark.asyncio
async def test_console_hook_renders_process(tmp_path, monkeypatch):
    responses = [
        LLMResponse(
            content=_decision("已开始", reasoning="先看看目录"),
            tool_calls=[ToolCallRequest(id="c1", name="exec", arguments={"command": "echo hi"})],
            usage={},
            reasoning_content="模型内部思考：需要先执行命令",
        ),
        LLMResponse(
            content=_decision("完成", reasoning="可以收尾了", trailing="最终答案文字"),
            tool_calls=[],
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        ),
    ]
    _patch_provider(monkeypatch, responses)
    console, buf = _make_console()

    from sn_agent.runtime.agent import run_task

    result = await run_task(
        "测试任务", config=_config(tmp_path), session_id="console-1", hook=ConsoleHook(console)
    )
    assert result.final_content == "最终答案文字"

    out = buf.getvalue()
    # 思考摘要（竖线块，单行）
    assert "模型内部思考：需要先执行命令" in out
    assert "│" in out
    # decision reasoning 以自然语言进展项目展示
    assert "• 先看看目录" in out
    assert "• 可以收尾了" in out
    # 工具调用行（codex 风格：动词 + 目标）
    assert "Ran" in out and "echo hi" in out
    # 多行执行结果显示紧凑树状预览
    assert "⎿" in out
    # 朴素最终回答与 footer
    assert "最终答案文字" in out
    assert "step 2" in out
    assert "tokens 10+5" in out


@pytest.mark.asyncio
async def test_console_hook_collapses_thinking_and_truncates_result(tmp_path, monkeypatch):
    """多行思维链压成单行摘要（带折叠标记）；正常多行结果折叠成「N 行」同行摘要。"""
    long_thinking = "第一行思路要点\n第二行细节\n第三行更多细节"
    multi_line_output = "\n".join(f"echo L{i}" for i in range(1, 8))
    responses = [
        LLMResponse(
            content=_decision("已开始", reasoning="执行命令"),
            tool_calls=[
                ToolCallRequest(id="c1", name="exec", arguments={"command": multi_line_output})
            ],
            usage={},
            reasoning_content=long_thinking,
        ),
        LLMResponse(content=_decision("完成", trailing="done"), tool_calls=[], usage={}),
    ]
    _patch_provider(monkeypatch, responses)
    console, buf = _make_console()
    captured = []

    from sn_agent.runtime.agent import run_task

    await run_task(
        "测试任务", config=_config(tmp_path), session_id="console-collapse",
        hook=ConsoleHook(
            console,
            thinking_sink=lambda step, preview, text: captured.append(
                (step, preview, text)
            ),
        ),
    )

    out = buf.getvalue()
    # 只保留首行摘要，后续行折叠不刷屏
    assert "第一行思路要点" in out
    assert "第二行细节" not in out
    assert "(折叠)" in out
    assert captured == [(1, "第一行思路要点", long_thinking)]
    # 正常多行结果只展示有限树状预览
    assert "⎿" in out
    assert "full output in transcript" in out


@pytest.mark.asyncio
async def test_console_hook_coalesces_repeated_commands(tmp_path, monkeypatch):
    """连续同族命令折叠成一行 + ``⋯ +N 条同类`` 摘要，不逐条刷屏（codex 风格）。"""
    def exec_resp(cmd: str) -> LLMResponse:
        # reasoning 留空：无检查点，模拟一步一命令的连续调用
        return LLMResponse(
            content=_decision("忙", reasoning=""),
            tool_calls=[ToolCallRequest(id="c", name="exec", arguments={"command": cmd})],
            usage={},
        )

    responses = [
        exec_resp("echo look"),
        exec_resp("echo north"),
        exec_resp("echo east"),
        exec_resp("echo help"),
        exec_resp("echo score"),   # 同族 echo：5 连发应折叠成 1 行 + 摘要
        exec_resp("pwd"),          # 换族：break 前一组，本组独立成行
        exec_resp("pwd"),          # 同族 pwd：折叠
        LLMResponse(content=_decision("完成", reasoning="", trailing="收工"),
                    tool_calls=[], usage={}),
    ]
    _patch_provider(monkeypatch, responses)
    console, buf = _make_console()

    from sn_agent.runtime.agent import run_task

    await run_task(
        "测试任务", config=_config(tmp_path), session_id="console-coalesce",
        hook=ConsoleHook(console), max_steps=12,
    )

    out = buf.getvalue()
    # 两个组各一条组首行（echo 组 + pwd 组），中间被折叠的命令不各自成行
    assert out.count("• Ran") == 2
    assert "echo look" in out and "echo north" not in out and "echo east" not in out
    # 两条折叠摘要（echo +4、pwd +1），并带上最近一条命令
    assert len(re.findall(r"⋯ \+\d+ 条同类 Ran", out)) == 2
    assert "echo score" in out  # echo 组摘要里体现最近命令


@pytest.mark.asyncio
async def test_console_hook_thinking_flushes_pending_group(tmp_path, monkeypatch):
    """出现关键思考时先冲刷挂起的命令组，思考不被折叠吞没、顺序正确。"""
    responses = [
        LLMResponse(
            content=_decision("忙", reasoning=""),
            tool_calls=[ToolCallRequest(id="a", name="exec", arguments={"command": "echo one"})],
            usage={},
        ),
        LLMResponse(
            content=_decision("忙", reasoning=""),
            tool_calls=[ToolCallRequest(id="b", name="exec", arguments={"command": "echo two"})],
            usage={},
        ),
        LLMResponse(  # 带实质思考：应先冲刷上面 echo 组的折叠摘要，再显示本步思考
            content=_decision("换个思路", reasoning="这条路走不通，改去客栈恢复"),
            tool_calls=[ToolCallRequest(id="c", name="exec", arguments={"command": "pwd"})],
            usage={},
            reasoning_content="连发无进展，需要换策略",
        ),
        LLMResponse(content=_decision("完成", reasoning="", trailing="好"), tool_calls=[], usage={}),
    ]
    _patch_provider(monkeypatch, responses)
    console, buf = _make_console()

    from sn_agent.runtime.agent import run_task

    await run_task(
        "测试任务", config=_config(tmp_path), session_id="console-flush",
        hook=ConsoleHook(console), max_steps=12,
    )

    out = buf.getvalue()
    # 关键思考与决策理由都在
    assert "连发无进展，需要换策略" in out
    assert "• 这条路走不通，改去客栈恢复" in out
    # echo 组的折叠摘要出现在思考检查点之前（顺序：命令组摘要 → 思考）
    assert re.search(r"⋯ \+1 条同类 Ran", out)
    assert out.index("条同类 Ran") < out.index("连发无进展")


@pytest.mark.asyncio
async def test_console_hook_renders_rejection(tmp_path, monkeypatch):
    responses = [
        LLMResponse(
            content='{"working_memory": "半截',  # 形似结构化但解析失败 ⇒ 拒发
            tool_calls=[ToolCallRequest(id="c1", name="exec", arguments={"command": "echo hi"})],
            usage={},
        ),
        LLMResponse(content=_decision("修复后完成", trailing="好了"), tool_calls=[], usage={}),
    ]
    _patch_provider(monkeypatch, responses)
    console, buf = _make_console()

    from sn_agent.runtime.agent import run_task

    result = await run_task(
        "测试任务", config=_config(tmp_path), session_id="console-2", hook=ConsoleHook(console)
    )
    assert result.final_content == "好了"

    out = buf.getvalue()
    assert "Action rejected" in out
    assert "⚠" in out


@pytest.mark.asyncio
async def test_console_hook_renders_task_plan_full(tmp_path, monkeypatch):
    responses = [
        LLMResponse(
            content=_decision("规划中"),
            tool_calls=[
                ToolCallRequest(
                    id="c1",
                    name="task_plan",
                    arguments={"steps": [
                        {"step": "第一步", "status": "in_progress"},
                        {"step": "第二步", "status": "pending"},
                    ]},
                )
            ],
            usage={},
        ),
        LLMResponse(content=_decision("完成", trailing="结束"), tool_calls=[], usage={}),
    ]
    _patch_provider(monkeypatch, responses)
    console, buf = _make_console()

    from sn_agent.runtime.agent import run_task

    await run_task(
        "测试任务", config=_config(tmp_path), session_id="console-3", hook=ConsoleHook(console)
    )

    out = buf.getvalue()
    assert "Updated Plan" in out
    # task_plan 渲染为带状态字形的清单
    assert "▸ 第一步" in out and "○ 第二步" in out


@pytest.mark.asyncio
async def test_console_hook_uses_codex_style_file_events(tmp_path, monkeypatch):
    target = tmp_path / "sample.py"
    responses = [
        LLMResponse(
            content=_decision("写入", reasoning="先建立最小程序"),
            tool_calls=[ToolCallRequest(
                id="w", name="write_file",
                arguments={"path": str(target), "content": "x = 1\n"},
            )],
            usage={},
        ),
        LLMResponse(
            content=_decision("修改", reasoning="现在调整实现"),
            tool_calls=[ToolCallRequest(
                id="e", name="edit_file",
                arguments={
                    "path": str(target), "old_text": "x = 1",
                    "new_text": "x = 2\ny = 3",
                },
            )],
            usage={},
        ),
        LLMResponse(
            content=_decision("检查", reasoning="读取结果确认"),
            tool_calls=[ToolCallRequest(
                id="r", name="read_file", arguments={"path": str(target)},
            )],
            usage={},
        ),
        LLMResponse(content=_decision("完成", trailing="完成"), tool_calls=[], usage={}),
    ]
    _patch_provider(monkeypatch, responses)
    console, buf = _make_console()

    from sn_agent.runtime.agent import run_task

    await run_task(
        "修改文件", config=_config(tmp_path), session_id="console-files",
        hook=ConsoleHook(console), max_steps=8,
    )
    out = buf.getvalue()
    assert "Wrote" in out
    assert "Edited" in out and "+2" in out and "-1" in out
    assert "Explored" in out and "Read" in out


@pytest.mark.asyncio
async def test_status_summary_tracks_step_and_activity():
    """P3⑩ 底栏状态行：步数 + 最近动作（思考中 → 正在执行的工具）。"""
    from sn_agent.runtime.hook import AgentHookContext

    console, _ = _make_console()
    hook = ConsoleHook(console, steering_input=lambda: [])
    assert hook.status_summary() == "step 0 · 思考中"

    ctx = AgentHookContext(iteration=0, messages=[])
    await hook.before_iteration(ctx)
    ctx.tool_calls = [ToolCallRequest(id="c1", name="exec", arguments={"command": "echo hi"})]
    await hook.before_execute_tools(ctx)
    assert hook.status_summary() == "step 0 · Ran echo hi"

    ctx.tool_results = ["hi"]
    ctx.tool_events = [{"name": "exec", "status": "ok", "detail": ""}]
    await hook.after_iteration(ctx)
    assert hook.status_summary().startswith("step 1 · ")
