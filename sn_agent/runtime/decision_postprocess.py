"""决策后处理（Phase 0 契约，设计文档 4.2 / 第12章）。

decision block 协议：assistant 文本前缀一个 fenced JSON：

.. code-block:: json

    {"reasoning": "<本步动作理由>"}

解析优先级：完整 JSON → fenced 代码块 → 前缀片段（json_repair 修复）。
- 解析成功 ⇒ 提取 reasoning，兼容旧 working_memory，剥离 block 得 stripped_text。
- 解析失败但形似结构化（structured_like）⇒ 上层拒发本轮动作（ActionRejected）。
- block 缺失（弱模型容忍）⇒ 不覆盖记忆、不拒发。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n\s*```", re.DOTALL)
_MAX_ACTION_CHARS_DEFAULT = 4000


class ActionRejected(Exception):
    """本轮动作被拒发（解析失败形似结构化 / unsafe action）。"""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Decision:
    """decision block 解析结果。"""

    working_memory: str | None
    reasoning: str | None
    stripped_text: str
    parse_ok: bool
    structured_like: bool


def _try_load(candidate: str) -> dict | None:
    """尝试严格 JSON，失败再用 json_repair；只接受含协议键的 dict。"""
    obj = None
    try:
        obj = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        try:
            from json_repair import repair_json

            repaired = repair_json(candidate, return_objects=True)
            if isinstance(repaired, dict):
                obj = repaired
        except Exception:
            obj = None
    if isinstance(obj, dict) and ("working_memory" in obj or "reasoning" in obj):
        return obj
    return None


def _coerce(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _looks_structured(text: str) -> bool:
    """判断文本是否「形似」decision block（意图输出结构化但可能坏了）。"""
    head = text.lstrip()
    if head.startswith("{") and ('"working_memory"' in head[:200] or '"reasoning"' in head[:200]):
        return True
    m = _FENCE_RE.search(text)
    if m and ('"working_memory"' in m.group(1) or '"reasoning"' in m.group(1)):
        return True
    return False


def parse_decision(text: str) -> Decision:
    """三级解析 assistant 文本前缀的 decision block。"""
    if not text:
        return Decision(None, None, "", parse_ok=False, structured_like=False)

    stripped = text.strip()

    # 1) 完整 JSON：整段文本就是一个 JSON 对象
    if stripped.startswith("{") and stripped.endswith("}"):
        obj = _try_load(stripped)
        if obj is not None:
            return Decision(
                _coerce(obj.get("working_memory")),
                _coerce(obj.get("reasoning")),
                stripped_text="",
                parse_ok=True,
                structured_like=True,
            )

    # 2) fenced 代码块
    m = _FENCE_RE.search(text)
    if m:
        obj = _try_load(m.group(1).strip())
        if obj is not None:
            remainder = (text[: m.start()] + text[m.end():]).strip()
            return Decision(
                _coerce(obj.get("working_memory")),
                _coerce(obj.get("reasoning")),
                stripped_text=remainder,
                parse_ok=True,
                structured_like=True,
            )

    # 3) 前缀片段：以 { 开头但没闭合/夹杂尾随文本，截到最后一个 } 修复
    if stripped.startswith("{"):
        last_brace = stripped.rfind("}")
        if last_brace > 0:
            obj = _try_load(stripped[: last_brace + 1])
            if obj is not None:
                remainder = stripped[last_brace + 1:].strip()
                return Decision(
                    _coerce(obj.get("working_memory")),
                    _coerce(obj.get("reasoning")),
                    stripped_text=remainder,
                    parse_ok=True,
                    structured_like=True,
                )

    return Decision(
        None, None,
        stripped_text=text.strip(),
        parse_ok=False,
        structured_like=_looks_structured(text),
    )


# 命令类工具：主参数是将被 shell 执行的自由文本，需做 unsafe action 判定
_COMMAND_TOOLS = {"exec": "command"}


def check_action_safety(
    tool_name: str,
    arguments: dict,
    max_action_chars: int = _MAX_ACTION_CHARS_DEFAULT,
) -> str | None:
    """unsafe action 判定（设计文档第12章）。返回拒绝原因，安全则返回 None。

    只检查命令类工具的主参数——结构化参数由 JSON schema 天然约束，
    而命令参数是自由文本，容易被模型把 decision block/记忆内容误当命令发出。
    """
    param = _COMMAND_TOOLS.get(tool_name)
    if param is None:
        return None
    value = arguments.get(param)
    if not isinstance(value, str):
        return None
    head = value.lstrip()
    if head.startswith("{") or head.startswith("```"):
        return f"{tool_name}.{param} 以结构化文本开头（'{{' 或代码块），疑似把 decision block 误当命令"
    if len(value) > max_action_chars:
        return f"{tool_name}.{param} 过长（{len(value)} > {max_action_chars} 字符），疑似把大段状态误当命令"
    return None
