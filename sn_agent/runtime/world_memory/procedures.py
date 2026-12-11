"""Procedure memory (docs/memory-v1/prd.md §5.6): a finished sub-goal becomes reusable know-how.

One model call per ended sub-goal both distills the procedure and judges whether it is the same
kind as an existing one (bag-of-bigrams shortlist, §5.6 粗筛); a match only adds evidence.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sn_agent.runtime.goal.structured_output import request_structured_json
from sn_agent.runtime.llm_usage_monitor import usage_category

SYSTEM_PROMPT = """你在为智能体整理“流程经验”：一个子目标是怎么完成（或为什么没做成）的，供以后在同一环境里的运行复用。

输入：子目标描述、结局（completed=完成；superseded/abandoned=被替换或放弃）、用了多少步、这段时间的动作摘要、执行方交回子目标时的报告（handoffs，说明是怎么做的）、账本里关于环境的事实、失败记录、已有的同类候选流程。

输出 JSON：
- same_as：若与某个候选做的是同一件事（目的相同，地点或做法可以不同），填它的 id；否则 null。
- title：一句话写清“在哪、做什么、为了什么、效果多少”，用途写成以后的子目标会用的说法，效果写回执里的单次实测结果；不写本次累计做了多少次；但目标是把某个数值累计到门槛时，要写这次达到门槛总共用了多少步（输入的 steps_used），以后才能比较做法的快慢。没做成时写尝试的做法和没做成的原因。
- preconditions：做这件事前必须满足、能在环境里随时核对的条件，写成“名称 比较 值”；门槛值只用回执、帮助或文档明确说出的数，不要用本次刚好达到的数；不要写本次任务的进度、连接方式或服务器地址；没有就给空列表。
- key_steps：3 到 8 条关键命令与地点（或对象），按先后顺序；只写回执证实有效的。若这次是写循环脚本或连发命令批量完成重复劳动的，写出批量做法本身（循环里发哪些命令、间隔、要检查和补充的状态），不写文件名和路径。跑通前踩过并解决的坑合成一条写进去，让下次照着处理。这一段若要从别处到达目标地点，第一条写到达方式和实际指令，以及这种方式要先备好什么、在哪里备。即使与候选是同一件事也要填写。
- scripts（输入，可能没有）：这段时间运行过的脚本源码；python_step<N>.py 是第 N 步在 python 工具里直接执行的代码。靠脚本完成时，title 与 key_steps 照脚本里实际发给环境的命令和对象写做法；不要写本地目录、路径或“执行某某命令/脚本”。
- script：这次若是靠自己写的脚本跑通的（动作或报告里运行过它），填那个脚本的文件名，在 python 工具里跑的填 scripts 里对应的 python_step<N>.py；改过多版时填最后跑通的那版；没用脚本或没跑通填 null。
- leads：这段时间看到了但没去处理、以后可能有用的东西，每条一句，写清在哪、是什么；看到了可能让某一段更快完成的方式也记为线索；只写回执里真出现过的，没有就给空列表，最多 5 条。
- worked：这条做法是否走通了。子目标虽标为完成，但结论是此路不通时填 false，并在 title 写明没走通的原因；查明后找到了可行途径，或目的已达成，填 true。

规则：只用输入里的信息，不要编造；不写本次的名字、账号、密码或具体持有数量；不涉及环境服务端源码。"""

_MAX_LINES = 80
_MAX_FACTS = 30
_MAX_REPORT = 1_500


class Draft(BaseModel):
    same_as: str | None = None
    title: str = ""
    preconditions: list[str] = Field(default_factory=list)
    key_steps: list[str] = Field(default_factory=list)
    worked: bool = True
    script: str | None = None
    leads: list[str] = Field(default_factory=list)


def segment_payload(goal: str, outcome: str, start: int, end: int, lines: dict[int, str],
                    ledger_state: dict[str, Any], candidates: list[dict[str, Any]],
                    reports: dict[int, str] | None = None, steps_used: int | None = None) -> dict[str, Any]:
    steps = [f"step:{n} {lines[n]}" for n in sorted(lines) if start <= n <= end]
    if len(steps) > _MAX_LINES:  # the opening and, above all, how it ended
        steps = steps[:20] + [f"…（省略 {len(steps) - _MAX_LINES} 步）"] + steps[-(_MAX_LINES - 20):]
    facts = [f["text"] for f in ledger_state.get("facts", [])
             if f.get("kind", "world") == "world" and f.get("status") == "verified"
             and start <= int(f.get("confirmed_step") or 0) <= end][-_MAX_FACTS:]
    failures = [f.get("description") or f.get("summary", "") for f in ledger_state.get("failures", [])
                if start <= int(f.get("last_step") or 0) <= end][-10:]
    # Step summaries cut a script to its first words; Action's handoff says what the loop did.
    handoffs = [f"step:{n} {(reports or {})[n][:_MAX_REPORT]}" for n in sorted(reports or {}) if start <= n <= end][-3:]
    return {"goal": goal, "outcome": outcome, "steps_used": end - start if steps_used is None else steps_used, "actions": steps, "handoffs": handoffs,
            "world_facts": facts, "failures": failures,
            "candidates": [{"id": c["id"], "title": c["title"], "key_steps": c["key_steps"],
                            "successes": c["wins"], "median_steps": c["median_steps"]} for c in candidates]}


async def distill(llm: Any, payload: dict[str, Any], *, audit_path: Path | None = None,
                  system_prompt: str | None = None) -> Draft:
    """``llm`` is the ledger curator (provider, model, timeout and retry mode are reused)."""
    call_kwargs: dict[str, Any] = {"tools": [], "model": llm.model, "temperature": 0, "max_tokens": 8_000,
                                   "caller": "procedure_memory"}
    if getattr(llm, "retry_mode", None):
        call_kwargs["retry_mode"] = llm.retry_mode
    messages = [{"role": "system", "content": system_prompt or SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    with usage_category("curator"):
        result = await asyncio.wait_for(request_structured_json(
            llm.provider, messages, schema=Draft, schema_name="procedure_memory", call_kwargs=call_kwargs,
            max_attempts=3, audit_path=audit_path, audit_context={"phase": "procedure_memory"},
        ), timeout=getattr(llm, "timeout_seconds", 120.0))
    return result.value
