"""Explicit fixtures for isolated Action executor regression tests."""
import pytest


@pytest.fixture
def action_executor_only(monkeypatch):
    """Exercise v2 execution/context internals without fabricating Goal replies.

    Public entry and full Goal/Action integration are covered separately in
    test_goal_handoff_system. This fixture is explicitly opted into by core tests.
    """
    from sn_agent.runtime.agent import AgentSession

    monkeypatch.setattr(AgentSession, "send", AgentSession._send_action)


@pytest.fixture(autouse=True)
def _no_ledger_curator_by_default(request):
    """Scripted test providers must not lose replies to the ledger curator.

    Ledger tests drive the curator with their own fake providers; every other
    test runs with curation disabled (``contextGovernance.curator.enabled``).
    Deliberately avoids ``monkeypatch``: requesting it here would change the
    teardown order of other tests' fixtures.
    """
    from sn_agent.config.schema import CuratorConfig

    if "ledger" in request.node.fspath.basename:
        yield
        return
    field = CuratorConfig.model_fields["enabled"]
    field.default = False
    CuratorConfig.model_rebuild(force=True)
    try:
        yield
    finally:
        field.default = True
        CuratorConfig.model_rebuild(force=True)


@pytest.fixture(autouse=True)
def _no_world_memory_by_default(request):
    """Session tests were written against task memory; world-memory tests opt back in.

    Same field-default switch as above (no ``monkeypatch``), so a session built in a test
    does not create ``.world-memory`` in the working directory either.
    """
    from sn_agent.config.schema import WorldMemoryConfig

    if "world_memory" in request.node.fspath.basename:
        yield
        return
    field = WorldMemoryConfig.model_fields["enabled"]
    field.default = False
    WorldMemoryConfig.model_rebuild(force=True)
    try:
        yield
    finally:
        field.default = True
        WorldMemoryConfig.model_rebuild(force=True)
