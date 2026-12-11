"""Verify framework self-evolution is completely and accurately disabled by default."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from sn_agent.cli import _sediment_run_memory
from sn_agent.config.loader import load_config
from sn_agent.config.schema import Config
from sn_agent.evolver.auto_cycle import auto_cycle_if_due
from sn_agent.evolver.deployer import (
    apply_candidate,
    deployed_rules_path,
    promote,
    release_skills_path,
)
from sn_agent.evolver.patch_generator import PatchCandidate
from sn_agent.evolver.sentinel import run_end_sentinel, run_metrics_path
from sn_agent.evolver.validation_gate import ValidationResult
from sn_agent.repl import _finish_turn
from sn_agent.runtime.action_only import DirectActionHook
from sn_agent.runtime.agent import run_task
from sn_agent.runtime.providers.base import LLMResponse


def test_default_config_and_windows_template_disable_evolution():
    cfg = Config()
    assert cfg.evolution.enable is False
    assert cfg.evolution.sentinel.enable is False
    assert cfg.evolution.auto_cycle.enable is False

    template = Path(__file__).resolve().parents[2] / "config.windows.example.json"
    win_cfg = load_config(template)
    assert win_cfg.evolution.enable is False
    assert win_cfg.evolution.sentinel.enable is False
    assert win_cfg.evolution.auto_cycle.enable is False


def test_master_switch_blocks_sentinel_and_auto_cycle_even_if_subflags_true(tmp_path: Path):
    data_dir = tmp_path / "data"
    run_dir = data_dir / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "session.json").write_text(json.dumps({"session_id": "r1"}), encoding="utf-8")

    cfg = Config()
    cfg.evolution.enable = False
    cfg.evolution.sentinel.enable = True
    cfg.evolution.auto_cycle.enable = True
    cfg.evolution.auto_cycle.min_new_runs = 1

    assert run_end_sentinel("r1", data_dir, cfg) is None
    assert not run_metrics_path(data_dir).exists()
    assert auto_cycle_if_due(data_dir, cfg, content_fn=lambda *a, **k: "patch") is None
    assert not (data_dir / "evolver").exists()


@pytest.mark.asyncio
async def test_cli_and_repl_post_run_hooks_skip_all_evolution_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    called: list[str] = []
    monkeypatch.setattr("sn_agent.eval.judge_runs.auto_judge_run", lambda *a, **k: called.append("judge"))
    monkeypatch.setattr("sn_agent.evolver.sentinel.run_end_sentinel", lambda *a, **k: called.append("sentinel"))
    monkeypatch.setattr("sn_agent.evolver.auto_cycle.auto_cycle_if_due", lambda *a, **k: called.append("cycle"))
    monkeypatch.setattr("sn_agent.repl.auto_judge_run", lambda *a, **k: called.append("repl_judge"))
    monkeypatch.setattr("sn_agent.repl.run_end_sentinel", lambda *a, **k: called.append("repl_sentinel"))
    monkeypatch.setattr("sn_agent.repl.auto_cycle_if_due", lambda *a, **k: called.append("repl_cycle"))

    cfg = Config()
    assert cfg.evolution.enable is False
    args = SimpleNamespace(data_dir=str(tmp_path))
    _sediment_run_memory(args, cfg, "s1")

    session = SimpleNamespace(session_id="s1", config=cfg)
    result = SimpleNamespace(steps=3)
    console = MagicMock()
    await _finish_turn(result, session, console, str(tmp_path))

    assert called == []


def test_runtime_ignores_deployed_rules_and_release_skills_when_evolution_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action_executor_only
):
    marker = "EVOLVED_RULE_SHOULD_NOT_LOAD"
    data_dir = tmp_path / "data"
    # Create an authentic promoted stable skill bundle AND a legacy deployed_rules.md.
    skill_candidate = PatchCandidate(
        candidate_id="skill-off",
        target_asset_type="skill",
        target_hint="general",
        patch_kind="add",
        content="EVOLVED_SKILL_BODY",
        rationale="test",
        source_weakness_id="w1",
    )
    gate = ValidationResult(
        accepted=True,
        method="sign_test",
        n_seeds=5,
        mean_delta=1.0,
        wins=5,
        losses=0,
        ties=0,
        p_value=0.03,
        detail="ok",
    )
    apply_candidate(data_dir, skill_candidate, gate, workspace=str(tmp_path / "workspace"))
    promote(data_dir, "stable")
    skills_root = release_skills_path(data_dir, "stable")
    assert skills_root is not None and (skills_root / "evolved-skill-off" / "SKILL.md").is_file()

    rules = deployed_rules_path(data_dir, "stable")
    rules.parent.mkdir(parents=True, exist_ok=True)
    rules.write_text(marker, encoding="utf-8")

    captured: list[list[dict]] = []

    async def chat_with_retry(*, messages, **kwargs):
        captured.append([dict(m) for m in messages])
        return LLMResponse(content='```json\n{"working_memory":"w","reasoning":"r"}\n```\nOK', tool_calls=[], usage={})

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory
    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)

    cfg = Config()
    cfg.agents.defaults.workspace = str(tmp_path / "workspace")
    cfg.agents.defaults.data_dir = str(data_dir)
    assert cfg.evolution.enable is False

    asyncio.run(run_task("测试关闭自进化", config=cfg, session_id="evo-off"))
    full_context = "\n".join(str(m.get("content", "")) for m in captured[-1])
    assert marker not in full_context
    assert "evolved-skill-off" not in full_context

    # DirectActionHook (action_only) also skips deployed rules when evolution is disabled
    fake_session = SimpleNamespace(
        config=cfg,
        _assets_data_root=data_dir,
        _release_stage="stable",
    )
    hook = DirectActionHook(fake_session)
    assert hook.rules.all_recipes() == []
