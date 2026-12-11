"""场景 7、8：上下文外置后继续执行，以及中断后续跑。

外置：超预算正文被换成 resource_id 占位，只留头尾预览。占位文本承诺
「用资源引用读取完整内容」——此前运行时没有任何工具能做这件事，被截掉的中段
无从取回，而关键内容恰恰经常落在中段。

续跑：resume 只恢复 WM 摘要、丢弃消息历史，续跑简报负责把「已经做过什么」补回去，
避免 agent 从头重探。
"""

from __future__ import annotations

import pytest

from tests.e2e.scenario import ScriptedModel, Turn, run_scenario, scenario_config

# Exercise execution/memory/evolution below the separately tested Goal controller.
pytestmark = pytest.mark.usefixtures("action_executor_only")

_MARKER = "THE-CRITICAL-FACT-IN-THE-MIDDLE"


def _large_file(tmp_path) -> str:
    """构造一个中段藏着关键事实的大文件。"""
    lines = [f"line-{index:05d} padding padding padding" for index in range(4000)]
    lines[2000] = _MARKER
    target = tmp_path / "big.log"
    target.write_text("\n".join(lines), encoding="utf-8")
    return str(target)


def _tight_context(config) -> None:
    """把上下文预算压到必然触发外置的水位。"""
    # 够静态上下文（system + 工具 schema）活下来，但远小于一次大读的体量：
    # 太紧会让上下文治理直接失败关闭（context_build_blocked），测不到外置。
    config.context_governance.budget.configured_input_cap = 16_384
    config.agents.defaults.context_window_tokens = 32_768
    config.agents.defaults.context_block_limit = 16_384
    config.agents.defaults.max_tool_result_chars = 60_000


@pytest.mark.asyncio
async def test_externalized_placeholder_names_an_executable_recovery(tmp_path):
    """外置占位必须点名可执行的工具与 id，而不是一句无法执行的泛泛提示。

    直接驱动上下文引擎：会话级触发外置依赖具体预算水位，容易变成脆弱的
    「调参数才通过」的测试；占位文本的契约本身才是这里要锁住的东西。
    """
    from sn_agent.config.schema import ContextGovernanceConfig
    from sn_agent.runtime.focus_context import FocusContextCompiler
    from sn_agent.runtime.ledger import LedgerStore

    engine = FocusContextCompiler(provider=None, store=LedgerStore(tmp_path),
                                  config=ContextGovernanceConfig(), run_dir=tmp_path)
    raw = "head line\n" + ("padding " * 4_000) + f"\n{_MARKER}\n" + ("padding " * 4_000)
    compiled = await engine.build(
        [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "看一下这个日志"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "big-1", "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }],
            },
            {"role": "tool", "tool_call_id": "big-1", "name": "read_file", "content": "[step:1]\n" + raw},
        ],
        tools=[],
        model="test",
        context_window_tokens=16_384,
        requested_output_tokens=2_048,
        configured_input_cap=8_000,
    )

    placeholder = next(
        message for message in compiled.messages if message.get("role") == "tool"
    )["content"]
    assert "已外置" in placeholder, "前置条件：应已触发外置"
    assert _MARKER not in placeholder, "前置条件：中段应已被截掉"
    assert "context_resource_read" in placeholder, "占位必须点名可执行的工具"

    resource_id = placeholder.split("res:", 1)[1].split("，", 1)[0]
    assert engine.resources.get_text(resource_id) == "[step:1]\n" + raw

    # 占位里给的 id 必须真的能被工具取回中段
    from sn_agent.tools.implementations.context_resource import ContextResourceReadTool

    tool = ContextResourceReadTool(engine.resources)
    recovered = await tool.execute(resource_id=resource_id, offset=1, limit=2000)
    assert _MARKER in recovered


@pytest.mark.asyncio
async def test_resource_read_returns_the_middle(tmp_path, monkeypatch):
    """占位承诺必须真的能兑现：按 id 回读拿得到中段原文。"""
    path = _large_file(tmp_path)

    model = ScriptedModel([
        Turn(tool="read_file", arguments={"path": path}),
        Turn(final="已读取。"),
    ])

    def configure(config):
        _tight_context(config)
        config.tools.allowed_dirs.append(str(tmp_path))

    from sn_agent.runtime.agent import AgentSession
    from tests.e2e.scenario import install

    install(monkeypatch, model)
    config = scenario_config(tmp_path)
    configure(config)

    session = await AgentSession.create(
        config=config, session_id="compact-2", max_steps=8,
    )
    try:
        await session.send("看一下这个日志里有什么")
        store = session._context_engine.resources
        ref = store.put_text("\n".join(["head", _MARKER, "tail"]))

        tool = session.find_tool("context_resource_read")
        assert tool is not None, "引擎启用时必须注册回读工具"
        text = await tool.execute(resource_id=ref.resource_id)
        assert _MARKER in text
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_resume_carries_prior_work_forward(tmp_path, monkeypatch):
    """续跑：第二次运行必须知道上次已经做过什么，而不是从头重探。"""
    first = ScriptedModel([
        Turn(
            tool="task_plan",
            arguments={"steps": [
                {"step": "已完成的准备步骤", "status": "completed", "evidence": "exit 0"},
                {"step": "尚未开始的主步骤", "status": "pending"},
            ]},
        ),
        *[Turn(tool="exec", arguments={"command": f"echo work-{i}"}) for i in range(6)],
    ])

    config = scenario_config(tmp_path)
    result = await run_scenario(
        "把这件事做完",
        model=first, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="resume-1", max_steps=4, config=config,
    )
    assert result.stop_reason == "max_iterations"
    # 交接信息必须结构化，而不是一句「达到上限」
    assert "已完成：" in (result.final_content or "")
    assert "sn-agent run --resume --session resume-1" in (result.final_content or "")

    second = ScriptedModel([Turn(final="接着上次继续，已完成。")])
    await run_scenario(
        "把这件事做完",
        model=second, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="resume-1", max_steps=4, config=config, resume=True,
    )

    # 续跑历史以明确标记的非特权数据注入，不能污染 system 指令。
    injected = second.all_text()
    assert "[RUNTIME RESUME DATA" in injected, "续跑必须注入此前做过什么"
    assert injected.count("[RUNTIME RESUME DATA") == 1
    assert "已完成的准备步骤" in injected
