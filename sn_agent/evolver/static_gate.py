"""静态质量筛（进化①）：零成本预筛，补上自动路径的 gate 空白。

背景：真实数据显示 175 次部署的 gate 记录全为空——``auto_cycle`` 调
``run_evolution_cycle`` 时从不传 ``gate_fn``，于是配对符号检验（validation_gate）
**在自动路径上从未执行过**，实际策略是「生成即部署」。

但配对检验要真跑考卷、replay 要逐步调 LLM，都太贵，不能塞进每次 run 收尾。
折中是**分级**：这里做零成本静态检查拦掉明显劣质的候选，昂贵的统计检验留给
手动 ``evolve-cycle``。

刻意不复用 ``ValidationResult``：那是配对试验的载体（wins/losses/p 值），
用假的二项统计去表达「静态检查不通过」会污染统计语义，也会让
``_gate_blocks`` 的 p 值判据变得不可信。静态筛独立返回拒绝原因。
"""

from __future__ import annotations

import re

from sn_agent.evolver.patch_generator import PatchCandidate

# 内容长度下限：短于此的"规则"没有可操作信息（实证：LLM 偶发只回一句空话）
_MIN_CONTENT_CHARS = 24
# 单条规则过长会挤占 prompt 且难以被模型遵守
_MAX_CONTENT_CHARS = 1200

# 生成失败的典型残留：模型把元话语当正文输出
_META_PREFIXES = (
    "抱歉", "对不起", "sorry", "as an ai", "作为一个", "我无法", "i cannot",
    "无法生成", "以下是", "here is", "here's",
)
# 正文里出现这些说明是占位/未完成
_PLACEHOLDER_MARKERS = ("todo", "tbd", "xxx", "占位", "待补充", "<placeholder>")


def static_reject_reason(candidate: PatchCandidate) -> str | None:
    """返回拒绝原因；通过则返回 None。纯字符串检查，零外部依赖、零成本。"""
    content = (candidate.content or "").strip()
    if len(content) < _MIN_CONTENT_CHARS:
        return f"内容过短（{len(content)} 字符 < {_MIN_CONTENT_CHARS}），无可操作信息"
    if len(content) > _MAX_CONTENT_CHARS:
        return f"内容过长（{len(content)} 字符 > {_MAX_CONTENT_CHARS}），会挤占 prompt"

    lowered = content.lower()
    for marker in _PLACEHOLDER_MARKERS:
        if marker in lowered:
            return f"含占位标记 {marker!r}，内容未完成"
    for prefix in _META_PREFIXES:
        if lowered.startswith(prefix):
            return f"以元话语 {prefix!r} 开头，疑似生成失败的残留"

    # 整段重复同一句（LLM 复读）：去重后剩不到三成即判定
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if len(lines) >= 4 and len(set(lines)) / len(lines) < 0.3:
        return f"正文高度重复（{len(set(lines))}/{len(lines)} 行去重后剩余）"

    # 疑似把轨迹原文当规则（含大量步号/时间戳，而非提炼后的指导）
    if len(re.findall(r"(?m)^\s*(?:\[?step\s*\d+|\d{4}-\d{2}-\d{2})", content)) >= 3:
        return "正文含多处步号/时间戳，疑似照抄轨迹而非提炼规则"

    if literal := _instance_literal(content):
        return f"正文写死单次轨迹的具体路径 {literal!r}，是实例级而非原则级规则"

    return None


# 具体到某台机器某个文件的路径：用户主目录 + 至少两级具体路径段。
# 只认「写死」的形态——带通配符的路径模式（``/Users/*``、``/opt/homebrew/*``）
# 是合法的原则级表述，不能误杀。实证：20 个真实候选里 2 个 content 含绝对路径，
# 其中一个正是「禁止执行 /Users/* 越界路径」这类正当规则。
_INSTANCE_PATH = re.compile(
    r"(?:/Users/|/home/)(?!\*)[\w.-]+/(?:[\w.-]+/){1,}[\w.-]+"
)


def _instance_literal(content: str) -> str | None:
    """返回写死的机器本地路径；没有则 None。

    存在的理由：论文一致结论是原则级经验可迁移、实例级过拟合轨迹细节
    （arXiv 2606.04703 与 EvolveR 独立得出）。把某次运行的具体脚本路径写进规则，
    换台机器、换个任务立刻失效，却仍占着 prompt 预算。
    """
    match = _INSTANCE_PATH.search(content)
    if match is None:
        return None
    literal = match.group(0)
    return literal if "*" not in literal else None
