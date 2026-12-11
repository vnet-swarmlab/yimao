"""deploy 闭环集成测试：客观 gate 打分 → 应用补丁 → run 读到 → 回滚。

用 fake provider：候选补丁文本一旦进入模型上下文（gate 的 candidate 侧或正式部署后），
provider 就在终局答案里回 "HIT"，否则 "MISS"。marker scorer 据此给分——candidate 全 1 /
baseline 全 0，gate 确定性接受。全程真实走 run_gate → validation_gate → deployer 落盘链路。
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.evolver.deployer import (
    apply_candidate,
    deployed_rules_path,
    promote,
    recheck,
    release_bundle_path,
    release_skills_path,
    releases_path,
    rollback,
)
from sn_agent.evolver.gate_runner import run_gate
from sn_agent.evolver.patch_generator import PatchCandidate
from sn_agent.runtime.agent import run_task
from sn_agent.runtime.providers.base import LLMResponse

# Exercise execution/memory/evolution below the separately tested Goal controller.
pytestmark = pytest.mark.usefixtures("action_executor_only")

# 符号检验 α=0.05：n=5 全胜 p=1/32≈0.031 才可能被接受，故考卷至少 5 条
CAND_MARKER = "永远先输出最终答案再动手"
EXAM = ["任务甲", "任务乙", "任务丙", "任务丁", "任务戊"]


def _decision(trailing: str) -> str:
    body = json.dumps({"working_memory": "w", "reasoning": "r"}, ensure_ascii=False)
    return f"```json\n{body}\n```\n{trailing}"


def _install_provider(monkeypatch, captured: list[list[dict]]):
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
    """候选生效时 provider 回 HIT → 1 分，否则 0 分（客观、无标注）。"""
    return 1.0 if "HIT" in (result.final_content or "") else 0.0


def _candidate() -> PatchCandidate:
    return PatchCandidate(
        candidate_id="patch-x",
        target_asset_type="prompt_rule",
        target_hint="general",
        patch_kind="add",
        content=CAND_MARKER,
        rationale="终局优先",
        source_weakness_id="w1",
    )


def test_deploy_loop_gate_apply_pickup_rollback(tmp_path, monkeypatch):
    captured: list[list[dict]] = []
    _install_provider(monkeypatch, captured)
    config = _config(tmp_path)
    data_dir = str(tmp_path / "data")
    candidate = _candidate()

    # ① gate：candidate 侧注入补丁 → HIT，baseline → MISS，配对检验应接受
    gate = run_gate(
        candidate.content, EXAM, config=config, data_dir=data_dir,
        scorer=_marker_scorer, min_effect=0.0,
    )
    assert gate.accepted is True
    assert gate.wins == len(EXAM) and gate.losses == 0

    # ② dry-run 语义：gate 打分绝不落地 deployed_rules.md
    assert not deployed_rules_path(data_dir).exists()

    # ③ apply：生成不可变 bundle，只发布到 shadow
    release = apply_candidate(data_dir, candidate, gate)
    assert release.base_version == "0.1.0" and release.version == "0.1.1"
    assert release.stage == "shadow"
    rules_file = deployed_rules_path(data_dir, "shadow")
    assert rules_file.exists() and CAND_MARKER in rules_file.read_text(encoding="utf-8")
    assert releases_path(data_dir).exists()

    # ④ 普通 run 只读 stable；显式 shadow run 才能看到候选
    captured.clear()
    asyncio.run(run_task("普通任务", config=config, session_id="before-promote"))
    assert CAND_MARKER not in captured[-1][0]["content"]
    captured.clear()
    asyncio.run(run_task(
        "shadow 任务", config=config, session_id="shadow-deploy", release_stage="shadow"
    ))
    shadow_context = "\n".join(str(item.get("content", "")) for item in captured[-1])
    assert "[DEPLOYED RULES]" not in shadow_context
    assert shadow_context.count(CAND_MARKER) == 1

    promote(data_dir, "stable")
    captured.clear()
    asyncio.run(run_task("普通任务", config=config, session_id="after-promote"))
    stable_context = "\n".join(str(item.get("content", "")) for item in captured[-1])
    assert stable_context.count(CAND_MARKER) == 1

    # ⑤ rollback：切回旧指针，历史 bundle 保留
    bundle = release_bundle_path(data_dir, release.version)
    entry = rollback(data_dir)
    assert entry is not None and entry["version_after"] == "0.1.1"
    assert bundle.exists()
    assert not deployed_rules_path(data_dir).exists()

    captured.clear()
    asyncio.run(run_task("普通任务", config=config, session_id="after-rollback"))
    assert "[DEPLOYED RULES]" not in captured[-1][0]["content"]


def _skill_candidate() -> PatchCandidate:
    return PatchCandidate(
        candidate_id="skill-x",
        target_asset_type="skill",
        target_hint="general",
        patch_kind="add",
        content=CAND_MARKER,
        rationale="终局优先",
        source_weakness_id="w1",
    )


def test_deploy_skill_lands_as_skill_md_and_rollback(tmp_path, monkeypatch):
    """skill 候选写入 bundle；stable 晋级后由 SkillsLoader 加载。"""
    captured: list[list[dict]] = []
    _install_provider(monkeypatch, captured)
    config = _config(tmp_path)
    data_dir = str(tmp_path / "data")
    workspace = config.agents.defaults.workspace
    candidate = _skill_candidate()

    # Legacy gate is a text proxy, not proof of production skill selection.
    gate = run_gate(
        candidate.content, EXAM, config=config, data_dir=data_dir,
        scorer=_marker_scorer, min_effect=0.0,
    )
    assert gate.accepted is True

    # apply：shadow bundle 写 SKILL.md，不声明常驻执行。
    apply_candidate(data_dir, candidate, gate, workspace=workspace)
    skill_md = release_skills_path(data_dir, "shadow") / "evolved-skill-x" / "SKILL.md"
    assert skill_md.exists()
    text = skill_md.read_text(encoding="utf-8")
    assert CAND_MARKER in text and "always: true" not in text
    assert not deployed_rules_path(data_dir).exists()

    captured.clear()
    asyncio.run(run_task("普通任务", config=config, session_id="before-skill-promote"))
    assert CAND_MARKER not in captured[-1][0]["content"]

    promote(data_dir, "stable")
    # 普通 run 只发现元数据，不能自动执行已晋级技能的正文。
    captured.clear()
    asyncio.run(run_task("普通任务", config=config, session_id="after-skill"))
    assert CAND_MARKER not in captured[-1][0]["content"]
    catalog = next(m for m in captured[-1] if m.get("role") != "system"
                   and "[SKILL CATALOG]" in str(m.get("content", "")))
    assert catalog["role"] == "user" and "evolved-skill-x" in catalog["content"]
    assert not any(CAND_MARKER in str(m.get("content", "")) for m in captured[-1])
    captured.clear()
    asyncio.run(run_task("使用 $evolved-skill-x", config=config, session_id="explicit-skill"))
    assert CAND_MARKER not in captured[-1][0]["content"]
    selected = next(m for m in captured[-1] if m.get("role") != "system"
                    and "[TASK SKILLS]" in str(m.get("content", "")))
    assert selected["role"] == "user" and CAND_MARKER in selected["content"]

    # rollback：bundle 保留，但 stable 指针撤回
    rollback(data_dir)
    assert skill_md.exists()
    captured.clear()
    asyncio.run(run_task("普通任务", config=config, session_id="after-skill-rollback"))
    assert not any(CAND_MARKER in str(m.get("content", "")) for m in captured[-1])


def test_deploy_recheck_detects_regression(tmp_path, monkeypatch):
    """recheck 接线 should_rollback：候选部署后提升消失 → 判退化；仍有效 → 健康保留。"""
    state = {"degraded": False}

    async def chat_with_retry(*, messages, **kwargs):
        context = "\n".join(str(message.get("content", "")) for message in messages)
        hit = (CAND_MARKER in context) and not state["degraded"]
        return LLMResponse(content=_decision("HIT" if hit else "MISS"), tool_calls=[], usage={})

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory
    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)

    config = _config(tmp_path)
    data_dir = str(tmp_path / "data")
    candidate = _candidate()

    gate = run_gate(candidate.content, EXAM, config=config, data_dir=data_dir,
                    scorer=_marker_scorer, min_effect=0.0)
    apply_candidate(data_dir, candidate, gate)

    # 未退化：复测提升不变 → 健康
    healthy = recheck(data_dir, EXAM, config=config, scorer=_marker_scorer, min_effect=0.0)
    assert healthy is not None
    need, _, _ = healthy
    assert need is False

    # 退化：候选不再命中 → 提升掉到 0，低于部署时 → 应回滚
    state["degraded"] = True
    need, reasons, res = recheck(data_dir, EXAM, config=config, scorer=_marker_scorer, min_effect=0.0)
    assert need is True and reasons
    assert res.mean_delta < gate.mean_delta


def test_default_run_has_no_deployed_rules(tmp_path, monkeypatch):
    """无部署文件、不传参数时，默认 run 不装 [DEPLOYED RULES]（零回归）。"""
    captured: list[list[dict]] = []
    _install_provider(monkeypatch, captured)
    config = _config(tmp_path)

    asyncio.run(run_task("普通任务", config=config, session_id="plain"))
    assert "[DEPLOYED RULES]" not in captured[-1][0]["content"]


def test_legacy_rules_file_uses_goal_context_once(tmp_path, monkeypatch):
    captured: list[list[dict]] = []
    _install_provider(monkeypatch, captured)
    config = _config(tmp_path)
    rules = deployed_rules_path(tmp_path / "data")
    rules.parent.mkdir(parents=True, exist_ok=True)
    rules.write_text(CAND_MARKER, encoding="utf-8")

    result = asyncio.run(run_task("普通任务", config=config, session_id="legacy-rules"))

    context = "\n".join(str(message.get("content", "")) for message in captured[-1])
    assert result.final_content and "HIT" in result.final_content
    assert context.count(CAND_MARKER) == 1
    assert CAND_MARKER not in captured[-1][0]["content"]
