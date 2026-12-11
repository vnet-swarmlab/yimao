"""资产类型校正（进化⑤）：按**生成出的内容**修正归因，而非只信签名关键词。

背景：归因发生在内容生成**之前**——`attribution_engine` 只能看弱点签名，猜
"这类问题该改什么资产"。等 LLM 写完才知道它实际产出了什么形态。真实数据里
12 个 skill 候选中 11 个是「禁止…必须…」的行为约束，本该是 prompt_rule，却
按 skill 落地成 always-on 的 SKILL.md，白白挤占每轮提示。

只做**保守校正**：仅在 skill ↔ prompt_rule 之间纠偏（两者落地通道都是文本注入，
换类无副作用）；tool / goal_policy 涉及不同落地机制，一律尊重原归因。
"""

from __future__ import annotations

import re

# 行为约束措辞：这类内容是「什么不许做 / 什么必须做」，属 prompt_rule
_RULE_MARKERS = ("禁止", "必须", "不得", "严禁", "不要", "应当", "不允许", "一律")
# 流程措辞：这类内容是「按什么顺序做成一件事」，属 skill
_FLOW_MARKERS = ("步骤", "流程", "首先", "然后", "接着", "依次", "第一步", "最后再")
# 有序列表（1. 2. 3. / ①②③）也是流程的强信号
_ORDERED_RE = re.compile(r"(?m)^\s*(?:\d+[.、)]|[①②③④⑤])\s*\S")


def classify_by_content(content: str) -> str | None:
    """按内容形态判断更合适的资产类型；无明确信号返回 None（保持原归因）。

    判据取「哪一类信号更强」，而不是命中即判——规则里出现「步骤」一词、
    流程里出现「必须」都很常见，单一关键词不足以推翻归因。
    """
    text = (content or "").strip()
    if not text:
        return None

    rule_hits = sum(1 for marker in _RULE_MARKERS if marker in text)
    flow_hits = sum(1 for marker in _FLOW_MARKERS if marker in text)
    ordered_steps = len(_ORDERED_RE.findall(text))
    # 有序列表 ≥3 步是流程的硬信号，权重高于零散措辞
    if ordered_steps >= 3:
        flow_hits += 2

    if rule_hits >= 2 and rule_hits > flow_hits:
        return "prompt_rule"
    if flow_hits >= 2 and flow_hits > rule_hits:
        return "skill"
    return None


def correct_asset_type(asset_type: str, content: str) -> tuple[str, str]:
    """返回 (校正后的资产类型, 校正说明)。未校正时说明为空串。

    只在 skill ↔ prompt_rule 间纠偏：两者都是文本注入通道，互换无落地风险；
    tool/goal_policy 走不同机制，内容形态不足以推翻归因。
    """
    if asset_type not in ("skill", "prompt_rule"):
        return asset_type, ""
    suggested = classify_by_content(content)
    if suggested is None or suggested == asset_type:
        return asset_type, ""
    return suggested, f"按内容形态校正 {asset_type}→{suggested}"
