"""fix_text 两条优化路径（Phase 3 · P3.6，《Decision Prompt 自动优化方法论》§6）。

- Rate₁ 优化 → **TextGrad-style 精炼**：触发于 promoted 状态或 validated relapse；**替换**
  fix_text 表达（语义不变），改善「Prompt→Thought」激活。改写由 LLM 完成（注入 refiner）。
- Rate₂ 优化 → 触发于 validated 且 binary Rate₁>0 且 Rate₂<0.4 且激活样本≥5；先做假阳性
  检测（意图可能经其他 JSON 字段落地），确认真实断裂后在 fix_text 末尾**追加**约束句（≤30 字）。
- 两条路径互不破坏：Rate₁ 走替换、Rate₂ 走追加。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from sn_agent.runtime.fragment_store import Chunk

MAX_CONSTRAINT_CHARS = 30
RATE2_TRIGGER_THRESHOLD = 0.4   # Rate₂ 低于此值才考虑优化
RATE2_MIN_ACTIVATED = 5         # 激活样本至少这么多，Rate₂ 才有统计意义


def should_refine_rate1(state: str) -> bool:
    """Rate₁ 精炼触发：promoted（含 relapse 后）状态。"""
    return state == "promoted"


def should_optimize_rate2(
    state: str,
    binary_rate1: float,
    rate2: float,
    activated: int,
) -> bool:
    """Rate₂ 优化触发（§6.2）：validated 且已激活但执行落地率偏低且样本足量。"""
    return (
        state == "validated"
        and binary_rate1 > 0
        and rate2 < RATE2_TRIGGER_THRESHOLD
        and activated >= RATE2_MIN_ACTIVATED
    )


def refine_for_rate1(
    chunk: Chunk,
    refiner: Callable[[Chunk], str] | None = None,
) -> Chunk:
    """Rate₁ 低：替换 fix_text（语义不变）。返回新 Chunk（不改原对象）。"""
    new_fix = refiner(chunk) if refiner is not None else chunk.fix_text
    return replace(chunk, fix_text=new_fix)


def is_rate2_false_positive(chunk: Chunk, alt_fields_filled: bool) -> bool:
    """Rate₂ 假阳性检测：意图已由其他 JSON 字段落地时，不算真实断裂。"""
    return bool(alt_fields_filled)


def append_output_constraint(chunk: Chunk, sentence: str) -> Chunk:
    """Rate₂ 真实断裂：在 fix_text 末尾追加输出约束句（截断至 ≤30 字）。"""
    constraint = (sentence or "").strip()[:MAX_CONSTRAINT_CHARS]
    if not constraint:
        return chunk
    new_fix = f"{chunk.fix_text}\n{constraint}".strip()
    return replace(chunk, fix_text=new_fix)
