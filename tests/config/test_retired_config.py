import json

import pytest

from sn_agent.config.loader import load_config


@pytest.mark.parametrize("retired", ["worldKnowledgeQuery", "world_knowledge_query"])
def test_retired_query_does_not_discard_provider_or_mcp_configuration(tmp_path, monkeypatch, retired):
    path = tmp_path / "config.json"
    data = {retired: {"runtimeBackend": "governed"},
            "agents": {"defaults": {"model": "configured-model"}},
            "tools": {"mcpServers": {"pi_memory": {"command": "fake-not-executed"}}}}
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    monkeypatch.setattr("sn_agent.config.loader.get_branch_config_path", lambda: tmp_path / "absent.json")
    config = load_config(path)
    assert config.agents.defaults.model == "configured-model"
    assert config.tools.mcp_servers["pi_memory"].command == "fake-not-executed"
    assert path.read_bytes() == before
    assert not hasattr(config, "world_knowledge_query")
