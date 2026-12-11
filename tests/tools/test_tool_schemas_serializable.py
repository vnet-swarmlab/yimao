"""守卫：整个 session 的工具定义必须 JSON 可序列化——provider 发给 LLM 前会
json.dumps。曾因某工具 schema 里漏了原始 StringSchema 对象，导致每次 LLM 调用都
崩（Object of type StringSchema is not JSON serializable），却无测试覆盖。
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from sn_agent.config.schema import Config
from sn_agent.runtime.agent import AgentSession


async def test_all_session_tool_schemas_json_serializable(tmp_path, monkeypatch):
    from sn_agent.runtime.providers import factory as provider_factory
    monkeypatch.setattr(provider_factory, "make_provider", lambda config: MagicMock())

    config = Config()
    config.agents.defaults.data_dir = str(tmp_path / "data")
    config.agents.defaults.workspace = str(tmp_path / "ws")
    Path(config.agents.defaults.workspace).mkdir(parents=True, exist_ok=True)

    session = await AgentSession.create(config=config, session_id="schema-check")
    try:
        definitions = session.registry.get_definitions()
        # provider 就是这样把工具列表塞进请求的——不可序列化=每次 LLM 调用必崩
        json.dumps(definitions)
        names = set(session.registry.tool_names)
        # 自扩展工具在列且其 schema 已被上面的 dumps 一并验证
        assert {"skill", "define_tool", "mcp_connect"} <= names
        assert "character_state" + "_memory" not in names
    finally:
        await session.close()
