"""上下文资源回读工具测试。

背景：有界上下文把超预算正文外置为 ``resource_id`` 后，占位文本要求模型
「用资源引用读取完整内容」，但运行时此前没有任何工具能做这件事，
被截掉的中段无从取回。
"""

from __future__ import annotations

import pytest

from sn_agent.runtime.context_resource import ResourceStore
from sn_agent.tools.implementations.context_resource import ContextResourceReadTool


def _tool(tmp_path) -> tuple[ContextResourceReadTool, ResourceStore]:
    store = ResourceStore(tmp_path)
    return ContextResourceReadTool(store), store


@pytest.mark.asyncio
async def test_reads_full_text_with_line_numbers(tmp_path):
    tool, store = _tool(tmp_path)
    ref = store.put_text("alpha\nbeta\ngamma")

    result = await tool.execute(resource_id=ref.resource_id)

    assert "lines 1-3 of 3" in result
    assert "1\talpha" in result
    assert "3\tgamma" in result


@pytest.mark.asyncio
async def test_recovers_the_externalized_middle(tmp_path):
    """核心用例：预览只保留头尾，中段必须能被取回。"""
    tool, store = _tool(tmp_path)
    lines = [f"line-{index}" for index in range(1, 1001)]
    lines[500] = "THE-CRITICAL-FACT"
    ref = store.put_text("\n".join(lines))

    result = await tool.execute(resource_id=ref.resource_id, offset=495, limit=12)

    assert "THE-CRITICAL-FACT" in result
    assert "lines 495-506 of 1000" in result


@pytest.mark.asyncio
async def test_paging_reports_remainder_and_next_offset(tmp_path):
    tool, store = _tool(tmp_path)
    ref = store.put_text("\n".join(f"l{index}" for index in range(50)))

    result = await tool.execute(resource_id=ref.resource_id, offset=1, limit=10)

    assert "40 more line(s)" in result
    assert "offset=11" in result


@pytest.mark.asyncio
async def test_offset_past_end_is_explained_not_crashed(tmp_path):
    tool, store = _tool(tmp_path)
    ref = store.put_text("only\ntwo")

    result = await tool.execute(resource_id=ref.resource_id, offset=99)

    assert "2 line(s) total" in result
    assert "past the end" in result


@pytest.mark.asyncio
async def test_unknown_resource_id_returns_actionable_error(tmp_path):
    tool, _ = _tool(tmp_path)

    result = await tool.execute(resource_id="sha256:deadbeef")

    assert result.startswith("Error:")
    assert "sha256:deadbeef" in result


@pytest.mark.asyncio
async def test_limit_is_capped(tmp_path):
    """超大 limit 被夹到上限，避免刚取回就又被外置一次。"""
    tool, store = _tool(tmp_path)
    ref = store.put_text("\n".join(f"l{index}" for index in range(5000)))

    result = await tool.execute(resource_id=ref.resource_id, limit=99_999)

    assert "lines 1-2000 of 5000" in result


def test_tool_is_read_only(tmp_path):
    tool, _ = _tool(tmp_path)
    assert tool.read_only is True


# ---------- 接线：会话里必须真的注册 ----------


@pytest.mark.asyncio
async def test_session_registers_the_resource_tool(tmp_path, monkeypatch):
    """引擎启用 = 存在外置 = 必须有回读工具，否则占位文本承诺的事做不到。"""
    from unittest.mock import MagicMock

    from sn_agent.config.schema import Config
    from sn_agent.runtime.providers import factory as provider_factory
    from sn_agent.runtime.providers.base import LLMResponse

    async def chat_with_retry(*, messages, **kwargs):
        return LLMResponse(content="ok", tool_calls=[], usage={})

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)

    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")

    from sn_agent.runtime.agent import AgentSession

    session = await AgentSession.create(config=config, session_id="ctx-resource")
    try:
        assert session.find_tool("context_resource_read") is not None
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_step_reference_reads_archived_turn(tmp_path):
    """R-10: archive index lines cite step:N; the same tool returns that step's receipt."""
    import json as _json

    from sn_agent.runtime.ledger.refs import HistoryIndex

    (tmp_path / "history.jsonl").write_text(_json.dumps(
        {"step": 7, "action": "look", "environment_response": "a brass key"}) + "\n")
    tool = ContextResourceReadTool(ResourceStore(tmp_path), history=HistoryIndex(tmp_path))
    text = await tool.execute(resource_id="step:7")
    assert "a brass key" in text and "action: look" in text
    assert "not found" in await tool.execute(resource_id="step:8")
