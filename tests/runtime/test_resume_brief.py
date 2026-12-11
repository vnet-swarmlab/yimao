"""续跑简报：从轨迹蒸馏"已完成/已做过"，避免 resume 后从头重探。"""

from __future__ import annotations

import json

from sn_agent.runtime.resume_brief import build_resume_brief
from sn_agent.runtime.trace import AgentStep


def _step(step: int, tool: str, args: dict, env: str = "") -> AgentStep:
    action = json.dumps([{"tool": tool, "arguments": args}], ensure_ascii=False)
    return AgentStep(step, "t", action, "", "", env)


def _plan(step: int, *pairs) -> AgentStep:
    steps = [{"step": t, "status": s} for s, t in pairs]
    return _step(step, "task_plan", {"steps": steps})


def test_empty_steps_returns_empty():
    assert build_resume_brief([]) == ""


def test_includes_completed_subgoals():
    steps = [
        _plan(1, ("completed", "检查已有脚本"), ("in_progress", "登录")),
        _plan(2, ("completed", "检查已有脚本"), ("completed", "登录读取状态")),
    ]
    brief = build_resume_brief(steps)
    assert "已完成的子目标" in brief
    assert "检查已有脚本" in brief and "登录读取状态" in brief
    # 去重：只出现一次
    assert brief.count("检查已有脚本") == 1


def test_includes_recent_actions_with_results():
    steps = [_step(i, "exec", {"command": f"ls dir{i}"}, env=f"结果{i}") for i in range(1, 12)]
    brief = build_resume_brief(steps, max_recent=3)
    assert "最近动作与结果" in brief
    assert "ls dir11" in brief and "结果11" in brief   # 最近的在内
    assert "ls dir1 " not in brief                     # 太早的不在（只取最近3）


def test_bounded_by_max_chars():
    steps = [_step(i, "exec", {"command": "x" * 200}, env="y" * 200) for i in range(50)]
    brief = build_resume_brief(steps, max_chars=800)
    assert len(brief) <= 800
    assert brief.endswith("[/RUNTIME RESUME DATA]")


def test_malformed_action_does_not_crash():
    bad = AgentStep(1, "t", "{not json", "", "", "env")
    fa = AgentStep(2, "t", "final_answer", "", "", "")
    brief = build_resume_brief([bad, fa])
    assert isinstance(brief, str) and "本任务此前已执行 2 步" in brief


def test_brief_tells_agent_not_to_repeat():
    steps = [_plan(1, ("completed", "已探索并找到目标 NPC 位置"))]
    brief = build_resume_brief(steps)
    assert "不要重" in brief and "已探索并找到目标 NPC 位置" in brief


def test_brief_warns_stale_processes_gone_after_resume():
    # resume 前的后台进程 process_id 已死，简报须提醒别去管理旧进程/连接
    steps = [_step(1, "write_stdin", {"process_id": "proc-abc123"},
                   env="{'process_id': 'proc-abc123', 'status': 'running'}")]
    brief = build_resume_brief(steps)
    assert "process_id" in brief and "重新建立" in brief
