"""一键 evolve-loop 编排测试：run → evolve → gate → optional apply。"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.evolver.closed_loop import run_evolution_loop
from sn_agent.evolver.deployer import deployed_rules_path, promote
from sn_agent.runtime.agent import run_task
from sn_agent.runtime.providers.base import LLMResponse

# Exercise execution/evolution below the separately tested Goal controller.
pytestmark = pytest.mark.usefixtures("action_executor_only")

CAND_MARKER = "闭环候选规则已生效"
TASK = "验证一键进化闭环"


def _decision(trailing: str) -> str:
    body = json.dumps({"working_memory": "w", "reasoning": "r"}, ensure_ascii=False)
    return f"```json\n{body}\n```\n{trailing}"


def _install_provider(monkeypatch, captured: list[list[dict]]) -> None:
    async def chat_with_retry(*, messages, **kwargs):
        captured.append([dict(m) for m in messages])
        context = "\n".join(str(message.get("content", "")) for message in messages)
        trailing = "HIT" if CAND_MARKER in context else "MISS"
        return LLMResponse(content=_decision(trailing), tool_calls=[], usage={})

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)


def _config(tmp_path) -> Config:
    config = Config()
    config.evolution.enable = True
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    return config


def _marker_scorer(result) -> float:
    return 1.0 if "HIT" in (result.final_content or "") else 0.0


def _content_fn(_attr, _evidence="") -> str:
    return CAND_MARKER


def test_evolve_loop_dry_run_does_not_deploy(tmp_path, monkeypatch):
    captured: list[list[dict]] = []
    _install_provider(monkeypatch, captured)
    config = _config(tmp_path)
    data_dir = tmp_path / "data"

    result = run_evolution_loop(
        TASK,
        config=config,
        session_id="loop-dry",
        data_dir=data_dir,
        verdict="fail",
        min_samples=1,
        content_fn=_content_fn,
        scorer=_marker_scorer,
        apply=False,
    )

    assert result.task_result.session_id == "loop-dry"
    assert result.accepted_count >= 1
    assert result.deployed_count == 0
    assert not deployed_rules_path(data_dir).exists()


def test_evolve_loop_apply_deploys_accepted_candidates(tmp_path, monkeypatch):
    captured: list[list[dict]] = []
    _install_provider(monkeypatch, captured)
    config = _config(tmp_path)
    data_dir = tmp_path / "data"

    result = run_evolution_loop(
        TASK,
        config=config,
        session_id="loop-apply",
        data_dir=data_dir,
        verdict="fail",
        min_samples=1,
        content_fn=_content_fn,
        scorer=_marker_scorer,
        exam_tasks=[f"闭环考题{i}" for i in range(5)],
        min_effect=0.1,
        apply=True,
    )

    assert result.accepted_count >= 1
    assert result.deployed_count == result.accepted_count
    assert deployed_rules_path(data_dir, "shadow").exists()
    assert not deployed_rules_path(data_dir).exists()

    # apply 只到 shadow；晋级 stable 前普通 run 不受影响。
    captured.clear()
    before = asyncio.run(run_task("晋级前验证", config=config, session_id="before-promote"))
    assert before.final_content and "MISS" in before.final_content

    promote(data_dir, "stable")

    captured.clear()
    after = asyncio.run(run_task(
        "部署后验证",
        config=config,
        session_id="after-loop-apply",
        data_dir=data_dir,
    ))
    assert after.final_content and "HIT" in after.final_content
    context = "\n".join(str(message.get("content", "")) for message in captured[-1])
    assert context.count(CAND_MARKER) == 1
    assert CAND_MARKER not in captured[-1][0]["content"]
