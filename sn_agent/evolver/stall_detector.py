"""白忙/重复动作停滞检测（离线弱点信号，方案②）。

复杂任务中工具可能**全部成功**、却没有目标进展——现有"失败率/工具错误"信号抓不到。
本模块从一次 run 的 step 轨迹算「近似重复动作比例」：把每步动作归一成 kind
（工具名 + 去数字化的目标：``probe6.py`` / ``probe5.py`` → ``probe#.py``），
重复占比高 = agent 在反复重建同一件事（写脚本→跑→再写），是可归因、可沉淀的弱点。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from sn_agent.runtime.progress_monitor import _norm_iteration_index, no_progress_evidence

STALL_RATIO_THRESHOLD = 0.5   # 重复动作占比 ≥ 此值判为停滞
STALL_MIN_STEPS = 6           # 步数下限（太短不算刷屏）
STALL_MIN_TOP_COUNT = 3       # 主导动作至少重复这么多次
SEMANTIC_STALL_RATIO_THRESHOLD = 0.4
SEMANTIC_STALL_MIN_COUNT = 3

_DIGITS_RE = re.compile(r"\d+")


def _norm_target(name: str, args: dict) -> str:
    """把动作目标归一化，合并只在数字后缀上变化的重复动作。"""
    if name in ("write_file", "edit_file", "read_file"):
        return _DIGITS_RE.sub("#", Path(str(args.get("path", ""))).name)
    if name == "exec":
        head = str(args.get("command", "")).strip().split("|")[0].strip()[:60]
        return _DIGITS_RE.sub("#", head)
    if name in ("grep", "glob"):
        return _DIGITS_RE.sub("#", str(args.get("pattern", "")))[:60]
    # 兜底：未特判的工具用参数的归一化摘要做目标，否则同工具的不同调用都塌成
    # "tool:" → 误判重复（真实实证：72 个各异的 task_plan 被判 71% 重复）。
    # 参数各异 → kind 各异（不误报）；参数完全相同 → 同 kind（真重复可检出）。
    summary = json.dumps(args, ensure_ascii=False, sort_keys=True)
    return _DIGITS_RE.sub("#", summary[:60])


def action_kind(action: str) -> str:
    """把一步的 action（tool_calls JSON 串或 'final_answer'）归一成 kind 签名。"""
    text = (action or "").strip()
    if not text or text == "final_answer":
        return ""
    try:
        calls = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return _DIGITS_RE.sub("#", text[:40])
    if not isinstance(calls, list) or not calls:
        return ""
    parts = []
    for c in calls:
        if not isinstance(c, dict):
            continue
        name = str(c.get("tool", "?"))
        parts.append(f"{name}:{_norm_target(name, c.get('arguments') or {})}")
    return ";".join(parts)


@dataclass
class RunStallSignal:
    """一次 run 的停滞信号。"""

    n_steps: int
    repeated_ratio: float   # 重复动作步数 / 有效动作步数
    top_kind: str           # 出现最多的动作 kind
    top_count: int
    semantic_no_progress_count: int = 0
    semantic_no_progress_ratio: float = 0.0
    reason: str = ""

    def is_stalled(self) -> bool:
        repeated_stall = (
            self.n_steps >= STALL_MIN_STEPS
            and self.repeated_ratio >= STALL_RATIO_THRESHOLD
            and self.top_count >= STALL_MIN_TOP_COUNT
        )
        semantic_stall = (
            self.n_steps >= STALL_MIN_STEPS
            and self.semantic_no_progress_count >= SEMANTIC_STALL_MIN_COUNT
            and self.semantic_no_progress_ratio >= SEMANTIC_STALL_RATIO_THRESHOLD
        )
        return repeated_stall or semantic_stall


def analyze_steps(steps) -> RunStallSignal:
    """从 step 列表算停滞信号。无有效动作时返回零信号。"""
    kinds = [k for k in (action_kind(s.action) for s in steps) if k]
    n = len(kinds)
    if n == 0:
        return RunStallSignal(0, 0.0, "", 0)
    counts = Counter(kinds)
    repeated = sum(cnt - 1 for cnt in counts.values())  # 每种 kind 首次之外都算重复
    top_kind, top_count = counts.most_common(1)[0]
    semantic_count = sum(
        1 for step in steps if no_progress_evidence(step.environment_response) is not None
    )
    repeated_stall = (
        n >= STALL_MIN_STEPS
        and repeated / n >= STALL_RATIO_THRESHOLD
        and top_count >= STALL_MIN_TOP_COUNT
    )
    semantic_stall = (
        n >= STALL_MIN_STEPS
        and semantic_count >= SEMANTIC_STALL_MIN_COUNT
        and semantic_count / n >= SEMANTIC_STALL_RATIO_THRESHOLD
    )
    reason = "semantic_no_progress" if semantic_stall else (
        "repeated_action" if repeated_stall else ""
    )
    return RunStallSignal(
        n,
        repeated / n,
        top_kind,
        top_count,
        semantic_no_progress_count=semantic_count,
        semantic_no_progress_ratio=semantic_count / n,
        reason=reason,
    )


PLAN_STALL_MIN_GAP = 50   # 声明子目标连续这么多步没新增完成 → 计划级停滞


@dataclass
class PlanProgressSummary:
    """一次 run 的『声明子目标』进度摘要（离线，对应在线 PlanProgressMonitor）。"""

    used_plan: bool          # 是否用过 task_plan
    distinct_completed: int  # 完成的不同子目标数
    max_flat_gap: int        # 最长「无新子目标完成」的步数跨度

    def is_stalled(self, min_gap: int = PLAN_STALL_MIN_GAP) -> bool:
        return self.used_plan and self.max_flat_gap >= min_gap


def _completed_plan_texts(action: str) -> set[str] | None:
    """从一步 action(JSON) 取 task_plan 标 completed 的步骤文本集合；无 task_plan 返回 None。

    与在线 ``progress_monitor._completed_plan_steps`` 同口径（那边吃 tool_call 对象，
    这边吃落盘的 action JSON），保证在线注入与离线挖掘对「完成子目标」判定一致。
    """
    try:
        calls = json.loads(action)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(calls, list):
        return None
    found: set[str] | None = None
    for call in calls:
        if not isinstance(call, dict) or call.get("tool") != "task_plan":
            continue
        found = found if found is not None else set()
        for step in (call.get("arguments") or {}).get("steps") or []:
            # 模型可能把 steps 写成字符串数组（协议外形态）：跳过而非崩溃，
            # 否则整批观察构建失败、进化直接停摆（真实历史数据实证）。
            if not isinstance(step, dict):
                continue
            if str(step.get("status", "")) == "completed":
                # 数字归一：编号式重复子目标（挖矿第1/2轮）不算不同完成——
                # 与在线 _completed_plan_steps 同口径，堵 fitness 刷分空子
                text = _norm_iteration_index(str(step.get("step", "")).strip())
                if text:
                    found.add(text)
    return found


GROWTH_MIN_SERIES = 5     # 一个数值 key 至少在这么多步出现才被跟踪
GROWTH_MIN_SPAN = 30      # 轨迹至少这么多步才谈"成长停滞"
GROWTH_FLAT_RATIO = 0.01  # 尾部窗口相对增幅 ≤ 此值视为"没在涨"

# 通用 key-number 抽取：中文/英文指标名 + 邻近数字（如"实战经验: 12345"、"exp 800"）
_METRIC_KEY_RE = re.compile(r"([一-龥A-Za-z_]{2,10})\D{0,4}(\d{2,9})")


@dataclass
class MetricGrowthReport:
    """一次 run 的数值成长报告：跟踪到的指标里有没有任何一个在涨。"""

    tracked_keys: int          # 被跟踪的数值 key 数
    flat_keys: list[str]       # 尾部窗口没有增长的 key
    span_steps: int            # 轨迹总步数

    def is_stalled(self, min_span: int = GROWTH_MIN_SPAN) -> bool:
        return (
            self.span_steps >= min_span
            and self.tracked_keys > 0
            and len(self.flat_keys) == self.tracked_keys
        )


def analyze_metric_growth(
    steps,
    min_series: int = GROWTH_MIN_SERIES,
    flat_ratio: float = GROWTH_FLAT_RATIO,
) -> MetricGrowthReport:
    """任务无关的数值成长停滞检测：环境反馈里反复出现的数值指标全都不涨即停滞。

    序列来源：优先结构化 ``step.objective_progress``；同时从 environment_response
    通用抽取 key-number 对，仅保留高频出现的 key——阈值取 max(min_series, 步数/10)，
    自适应轨迹长度（真实实证：158 步 run 里 "look 2588" 之类偶发命令回显出现 5 步
    就骗过固定阈值，被当成"在增长的指标"掩盖真停滞）。
    停滞判定要求**无一 key 增长**而非"全部持平"——钱可合法下降，但若连经验/等级
    都没有任何一项在涨，说明 agent 在空转而非成长。增幅看尾部窗口（后半段），
    避免"开局涨过一次、之后长期平坦"被前期增长掩盖。
    """
    series: dict[str, list[float]] = {}
    for step in steps:
        per_step: dict[str, float] = {}
        op = getattr(step, "objective_progress", None)
        if isinstance(op, (int, float)) and not isinstance(op, bool):
            per_step["objective_progress"] = float(op)
        for key, num in _METRIC_KEY_RE.findall(
            getattr(step, "environment_response", "") or ""
        ):
            per_step[key] = float(num)  # 同步多次出现取最后一次
        for key, value in per_step.items():
            series.setdefault(key, []).append(value)

    effective_min = max(min_series, len(steps) // 10)
    tracked = {k: v for k, v in series.items() if len(v) >= effective_min}
    flat: list[str] = []
    for key, values in sorted(tracked.items()):
        tail = values[len(values) // 2:]
        rel = (max(tail) - tail[0]) / max(abs(tail[0]), 1.0)
        if rel <= flat_ratio:
            flat.append(key)
    return MetricGrowthReport(
        tracked_keys=len(tracked), flat_keys=flat, span_steps=len(steps),
    )


def analyze_plan_progress(steps) -> PlanProgressSummary:
    """从 step 轨迹算『声明子目标』停滞：完成的不同子目标长期不再新增即停滞。

    对计划改写鲁棒（按完成步骤文本去重）；从没用过 task_plan → used_plan=False 不触发。
    """
    completed: set[str] = set()
    used = False
    last_gain = 0
    max_gap = 0
    for index, step in enumerate(steps, 1):
        texts = _completed_plan_texts(step.action)
        if texts is not None:
            if not used:
                used = True
                last_gain = index
            before = len(completed)
            completed |= texts
            if len(completed) > before:
                last_gain = index
        if used:
            max_gap = max(max_gap, index - last_gain)
    return PlanProgressSummary(
        used_plan=used, distinct_completed=len(completed), max_flat_gap=max_gap,
    )
