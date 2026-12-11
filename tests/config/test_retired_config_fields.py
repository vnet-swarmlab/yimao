import json

from sn_agent.config import loader


def test_retired_sections_are_dropped_from_local_and_branch_config(tmp_path, monkeypatch):
    """R-51: old contextResearch/contextEngine must not discard the rest of either file."""
    local = tmp_path / "config.json"
    local.write_text(json.dumps({
        "contextEngine": {"enabled": True, "mode": "active"},
        "agents": {"defaults": {"model": "local-model"}},
    }))
    branch = tmp_path / "branch.json"
    branch.write_text(json.dumps({
        "contextResearch": {"enabled": True, "taskStructureMode": "active"},
        "contextGovernance": {"workingSet": {"maxTurns": 5}},
    }))
    monkeypatch.setattr(loader, "_BRANCH_CONFIG_PATH", branch)
    config = loader.load_config(local)
    assert config.agents.defaults.model == "local-model"
    assert config.context_governance.working_set.max_turns == 5
