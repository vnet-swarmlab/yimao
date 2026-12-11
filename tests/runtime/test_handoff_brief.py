"""预算耗尽时的结构化交接。

背景：此前 max_iterations 的终局回答只有一句「达到上限，可以试着把任务拆小」，
用户拿不到已完成成果、证据、阻塞点，也不知道怎么接着跑。
"""

from __future__ import annotations

import json
from io import StringIO
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from sn_agent.config.schema import Config
from sn_agent.console import ConsoleHook
from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest
from sn_agent.runtime.resume_brief import build_handoff_brief

pytestmark = pytest.mark.usefixtures("action_executor_only")


class _Step:
    """最小 AgentStep 替身：交接只读 action 与 environment_response。"""

    def __init__(self, action: str, environment_response: str = "") -> None:
        self.action = action
        self.environment_response = environment_response


def _plan_call(steps: list[dict]) -> str:
    return json.dumps([{"tool": "task_plan", "arguments": {"steps": steps}}], ensure_ascii=False)


class TestHandoffBrief:
    def test_reports_completed_blocked_and_pending(self):
        plan = [
            {"step": "搭建环境", "status": "completed", "evidence": "exit code 0"},
            {"step": "等待配额恢复", "status": "blocked", "retry_when": "quota reset"},
            {"step": "跑全量测试", "status": "in_progress"},
            {"step": "输出报告", "status": "pending"},
        ]
        text = build_handoff_brief([], reason="预算用尽。", plan=plan, session_id="s-9")

        assert "搭建环境" in text and "exit code 0" in text
        assert "等待配额恢复" in text and "quota reset" in text
        assert "→ 跑全量测试" in text
        assert "输出报告" in text
        assert "sn-agent run --resume --session s-9" in text

    def test_falls_back_to_trace_when_no_plan_passed(self):
        steps = [_Step(_plan_call([{"step": "读配置", "status": "completed"}]))]
        text = build_handoff_brief(steps, reason="预算用尽。")
        assert "读配置" in text

    def test_no_plan_at_all_still_reports_recent_actions(self):
        """没有计划投影时不能留白，至少说清楚做过什么。"""
        steps = [
            _Step(json.dumps([{"tool": "exec", "arguments": {"command": "ls -la"}}])),
        ]
        text = build_handoff_brief(steps, reason="预算用尽。")
        assert "最近动作" in text and "ls -la" in text

    def test_working_memory_is_bounded(self):
        text = build_handoff_brief(
            [], reason="预算用尽。", working_memory="x" * 5000, plan=[]
        )
        assert "当前状态：" in text
        assert len(text) <= 2400

    def test_reason_is_kept_as_the_opening_line(self):
        text = build_handoff_brief([], reason="达到最大迭代次数 30。", plan=[])
        assert text.startswith("达到最大迭代次数 30。")


# ---------- 端到端 ----------


def _decision(wm: str, trailing: str = "") -> str:
    payload = json.dumps({"working_memory": wm, "reasoning": ""}, ensure_ascii=False)
    return f"```json\n{payload}\n```\n{trailing}"


@pytest.mark.asyncio
async def test_max_iterations_final_answer_is_structured(tmp_path, monkeypatch):
    """真实 run 触达迭代上限 → 终局回答含计划状态与续跑命令，而非一句话。"""
    plan_args = {
        "steps": [
            {"step": "第一步", "status": "completed", "evidence": "已验证"},
            {"step": "第二步", "status": "in_progress"},
        ]
    }
    responses = [
        LLMResponse(
            content=_decision("建计划"),
            tool_calls=[ToolCallRequest(id="p1", name="task_plan", arguments=plan_args)],
            usage={},
        ),
    ] + [
        LLMResponse(
            content=_decision(f"忙 {i}"),
            tool_calls=[
                ToolCallRequest(id=f"c{i}", name="exec", arguments={"command": f"echo {i}"})
            ],
            usage={},
        )
        for i in range(10)
    ]
    calls = {"n": 0}

    async def chat_with_retry(*, messages, **kwargs):
        resp = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return resp

    provider = MagicMock()
    provider.chat_with_retry = chat_with_retry
    from sn_agent.runtime.providers import factory as provider_factory

    monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)

    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")
    console = Console(file=StringIO(), width=200, force_terminal=False)

    from sn_agent.runtime.agent import run_task

    result = await run_task(
        "长程任务", config=config, session_id="ho-1",
        hook=ConsoleHook(console), max_steps=4,
    )
    assert result.stop_reason == "max_iterations"
    final = result.final_content or ""
    assert "已完成：" in final
    assert "第一步" in final
    assert "sn-agent run --resume --session ho-1" in final
