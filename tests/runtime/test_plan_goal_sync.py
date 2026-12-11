"""Execution plans expose evidence; only Goal controls goal-tree transitions."""
from unittest.mock import AsyncMock, MagicMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.agent import AgentSession
from sn_agent.runtime.completion_contract import CompletionContract
from sn_agent.runtime.observation import observation_envelope
from sn_agent.runtime.trace import AgentStep


async def make_session(tmp_path, monkeypatch):
    from sn_agent.runtime.providers import factory
    provider = MagicMock()
    provider.aclose = AsyncMock()
    monkeypatch.setattr(factory, "make_provider", lambda config: provider)
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    session = await AgentSession.create(config=config, session_id="plan-authority")
    session._install_goal_hook("核验完整流程")
    return session


@pytest.mark.parametrize("status", ["pending", "in_progress", "completed", "blocked"])
async def test_action_plan_status_does_not_create_or_complete_goals(tmp_path, monkeypatch, status):
    session = await make_session(tmp_path, monkeypatch)
    try:
        tree = session._goal_runtime.tree
        before = tree.to_dict()
        plan = session.registry.get("task_plan")
        assert plan.on_update is None
        session.recorder.append_step(AgentStep(
            step=1, timestamp="now", action="probe", reasoning="", working_memory="",
            environment_response="observed result", action_status="ok"))
        await plan.execute(steps=[{"step": "执行阶段", "status": status,
                                  "evidence": "observed result", "evidence_refs": [1]}])
        assert plan.steps[0]["status"] == status
        assert (session.run_dir / "task_plan.json").exists()
        assert tree.to_dict() == before
    finally:
        await session.close()


@pytest.mark.parametrize("satisfied,refs,expected", [
    (False, [], "in_progress"), (True, [], "in_progress"), (True, ["step:1"], "completed"),
])
async def test_objective_evidence_updates_plan_without_stealing_goal_acceptance(
    tmp_path, monkeypatch, satisfied, refs, expected,
):
    session = await make_session(tmp_path, monkeypatch)
    try:
        tree = session._goal_runtime.tree
        plan = session.registry.get("task_plan")
        criteria = [{"key": "available", "label": "目标资源可用"}]
        plan.seed_objective_steps(criteria)
        session.recorder.append_step(AgentStep(
            step=1, timestamp="now", action="probe", reasoning="", working_memory="",
            environment_response="available=True", action_status="ok"))
        plan.sync_objective_steps([{
            **criteria[0], "satisfied": satisfied, "observed_value": True,
            "evidence_refs": refs,
        }])
        assert plan.steps[0]["status"] == expected
        if expected == "completed":
            assert plan.steps[0]["evidence_refs"] == [1]
        assert tree.children(tree.root_id) == []
        assert tree.get(tree.root_id).status == "open"
    finally:
        await session.close()


async def test_satisfied_completion_contract_does_not_close_root(tmp_path, monkeypatch):
    session = await make_session(tmp_path, monkeypatch)
    try:
        tree = session._goal_runtime.tree
        child = tree.add_goal("独立验收完整流程", tree.root_id, "follows")
        contract = CompletionContract.from_task_text("创建一个账号")
        contract.observe(observation_envelope({
            "state": {"account_created": True}, "evidence_refs": ["step:1"],
        }), step=1)
        assert contract.succeeded
        session._completion_contract = contract
        session._seed_objective_plan()
        session._sync_objective_plan(contract)
        assert tree.get(tree.root_id).status == "open"
        assert tree.get(child).status == "open"
    finally:
        await session.close()
