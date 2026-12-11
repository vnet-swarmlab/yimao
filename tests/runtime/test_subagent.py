"""spawn 子代理机制测试：能力边界（深度闸门 / explore 只读 / enable 开关）
与端到端 fan-out（上下文隔离 + 子代理血缘）。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from sn_agent.config.schema import Config
from sn_agent.runtime.agent import _register_tools
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.trace import AgentStep
from sn_agent.tools.registry import ToolRegistry

pytestmark = pytest.mark.usefixtures("action_executor_only")


def _decision(wm: str, trailing: str = "") -> str:
    body = json.dumps({"working_memory": wm, "reasoning": "r"}, ensure_ascii=False)
    return f"```json\n{body}\n```\n{trailing}"


def _register(config, *, spawn_depth=0, read_only=False, tmp_path=None) -> ToolRegistry:
    registry = ToolRegistry()
    root = Path(tmp_path or ".")
    _register_tools(
        registry,
        config,
        project_dir=root / "proj",
        workspace=root / "ws",
        data_root=root / "data",
        session_id="s-1",
        spawn_depth=spawn_depth,
        read_only=read_only,
    )
    return registry


# ---- 能力边界（单测 _register_tools）----

def test_root_agent_gets_spawn_tool(tmp_path):
    registry = _register(Config(), spawn_depth=0, tmp_path=tmp_path)
    assert registry.has("spawn")


def test_depth_guard_child_has_no_spawn(tmp_path):
    """子代理默认拿不到 spawn（spawn_depth >= max_depth），防 fork 炸弹。"""
    config = Config()
    assert config.tools.subagent.max_depth == 1
    registry = _register(config, spawn_depth=1, tmp_path=tmp_path)
    assert not registry.has("spawn")


def test_enable_false_disables_spawn(tmp_path):
    config = Config()
    config.tools.subagent.enable = False
    registry = _register(config, spawn_depth=0, tmp_path=tmp_path)
    assert not registry.has("spawn")


def test_explore_mode_is_read_only(tmp_path):
    """explore 子代理只读：无写盘/执行类工具，仍保留读/搜/web。"""
    config = Config()
    config.tools.exec.enable = True
    registry = _register(config, read_only=True, tmp_path=tmp_path)

    for write_tool in ("write_file", "edit_file", "notebook_edit", "exec"):
        assert not registry.has(write_tool), f"explore 不应有 {write_tool}"
    for read_tool in ("read_file", "grep", "glob", "list_dir"):
        assert registry.has(read_tool), f"explore 应保留 {read_tool}"


def test_general_mode_keeps_write_tools(tmp_path):
    config = Config()
    config.tools.exec.enable = True
    registry = _register(config, read_only=False, tmp_path=tmp_path)
    for write_tool in ("write_file", "edit_file", "exec", "write_stdin"):
        assert registry.has(write_tool)


def test_default_profile_keeps_unified_process_tools(tmp_path):
    registry = _register(Config(), tmp_path=tmp_path)
    assert registry.has("exec")
    assert registry.has("write_stdin")


# ---- 端到端 fan-out（FakeProvider 驱动）----

@pytest.mark.asyncio
async def test_spawn_fan_out_isolation_and_lineage(tmp_path, monkeypatch):
    """父代理 spawn 两个 explore 子代理：并行回收各自最终回答；父上下文只见回答
    不见子代理内部步；子代理 session.json 记录 parent_id / spawn_depth。"""

    spawn_args = {
        "tasks": [
            {"task": "explore CHILD-ALPHA", "mode": "explore"},
            {"task": "explore CHILD-BETA", "mode": "explore"},
        ]
    }

    async def chat_with_retry(*, messages, **kwargs):
        joined = " ".join(str(m.get("content", "")) for m in messages)
        # 子代理分支：按任务文本回终局
        if "CHILD-ALPHA" in joined:
            return LLMResponse(content=_decision("a", trailing="ANSWER-ALPHA"), tool_calls=[], usage={})
        if "CHILD-BETA" in joined:
            return LLMResponse(content=_decision("b", trailing="ANSWER-BETA"), tool_calls=[], usage={})
        # 父代理分支：先 spawn，收到回报后再终局
        if "Spawned" in joined:
            return LLMResponse(content=_decision("done", trailing="PARENT-DONE"), tool_calls=[], usage={})
        return LLMResponse(
            content=_decision("delegating"),
            tool_calls=[ToolCallRequest(id="sp1", name="spawn", arguments=spawn_args)],
            usage={},
        )

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)

    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")

    from sn_agent.runtime.agent import run_task

    result = await run_task("orchestrate", config=config, session_id="orch-1")

    assert result.stop_reason == "completed"
    assert result.final_content == "PARENT-DONE"

    runs = tmp_path / "data" / "runs"

    # 父 history：spawn 一步 + 终局一步 = 2（步数独立于子代理内部步数 → 隔离）
    parent_steps = [
        AgentStep.from_json(line)
        for line in (runs / "orch-1" / "history.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(parent_steps) == 2
    # 父只见子代理的最终回答（工具结果），两个回答都在
    spawn_env = parent_steps[0].environment_response
    assert "ANSWER-ALPHA" in spawn_env and "ANSWER-BETA" in spawn_env

    # 子代理有独立 run 目录 + 血缘字段
    for idx, marker in ((1, "ANSWER-ALPHA"), (2, "ANSWER-BETA")):
        matches = list(runs.glob(f"orch-1.sub1-*-{idx}"))
        assert len(matches) == 1
        child_dir = matches[0]
        assert child_dir.is_dir()
        meta = json.loads((child_dir / "session.json").read_text(encoding="utf-8"))
        assert meta["parent_id"] == "orch-1"
        assert meta["spawn_depth"] == 1
        # 子代理的最终回答落在自己的轨迹里
        child_final = meta.get("final_content") or ""
        assert marker in child_final

    assert '"task_id":"batch-' in spawn_env
    assert '"evidence_refs":[' in spawn_env
    assert '"verification":{' in spawn_env


@pytest.mark.asyncio
async def test_repeated_spawn_calls_use_distinct_child_sessions(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sn_agent.tools.implementations.subagent import SpawnTool

    async def fake_run_task(*args, session_id, **kwargs):
        return SimpleNamespace(
            final_content="ok",
            steps=1,
            stop_reason="completed",
            error=None,
        )

    monkeypatch.setattr("sn_agent.runtime.agent.run_task", fake_run_task)
    config = Config()
    tool = SpawnTool(
        config=config,
        project_dir=tmp_path,
        workspace=tmp_path,
        data_root=tmp_path,
        parent_session_id="parent",
        spawn_depth=0,
    )

    first = await tool.execute([{"task": "one"}])
    second = await tool.execute([{"task": "two"}])

    first_payload = json.loads(
        next(line.removeprefix("result_json: ") for line in first.splitlines()
             if line.startswith("result_json: "))
    )
    second_payload = json.loads(
        next(line.removeprefix("result_json: ") for line in second.splitlines()
             if line.startswith("result_json: "))
    )
    assert first_payload["session_id"] != second_payload["session_id"]
    assert first_payload["task_id"] != second_payload["task_id"]
