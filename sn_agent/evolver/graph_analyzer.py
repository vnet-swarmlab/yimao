"""图分析器：Rate₁/Rate₂ 测量 + Coord 定位 + 版本事件（Phase 3 · P3.3/P3.4）。

依据《Decision Prompt 自动优化方法论》§3/§4：
- **binary Rate₁**（激活率，双信号：keyword_anchors 命中 **或** fix_text↔thought 相似度
  ≥ θ₁=0.50）与 **soft Rate₁**（thought↔chunk 平均 cosine，连续信号、不过阈）。
- **Rate₂**（Thought→Command 执行率）——**独立信号，不进状态机**（状态机只看 binary/soft）。
- **Trigger Oracle**：chunk 带 trigger_condition 时按谓词过滤分母降噪（§7）。
- **TRUE_FAILURE**：policy_required 规则 Rate₁<0.30 时告警（纠正型规则强制入精炼）。
- ``locate_coord``（C-1）：Coord 权威坐标来自目标系统 active chain。
- ``on_harness_version_change``（C-6）：切窗口、validated→pending；shadow 冷启动只积累样本。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from sn_agent.evolver.trigger_oracle import OracleCondition, should_activate
from sn_agent.runtime.fragment_store import Chunk, Coord, FragmentStore
from sn_agent.runtime.goal_structure import GoalStructure
from sn_agent.utils.text_similarity import token_cosine

THETA1 = 0.50  # binary Rate₁ 的 cosine 激活阈值
# 冷启动保护：这些部署阶段只积累样本、不触发 Recipe 升降级
_FROZEN_STAGES = ("shadow",)


@dataclass
class StepSample:
    """一步的测量样本。"""

    thought: str
    field_correct: bool | None = None  # 对应 JSON 字段是否正确填写（Rate₂）
    obs: str = ""                       # observation 文本（供 oracle）
    recent_commands: list[str] | None = None  # 近若干条命令（供 oracle）
    exposed_rule_ids: tuple[str, ...] = ()
    sample_id: str = ""


@dataclass
class RateReport:
    """一次测量的 Rate 结果。

    除 Rate₁/Rate₂ 外还带**三段漏斗计数**：一条规则从注入到起效要过三道关，
    只记一个激活率无法区分它卡在哪道——投放没覆盖（coord/trigger 定得太窄）、
    锚点写得不对（覆盖到了但没命中）、内容没说服力（命中了但没照做），
    三种病三种药。实测 23 条规则平均 Rate₁ 仅 3.3%，缺这组计数就只能盲调。
    """

    binary_rate1: float
    soft_rate1: float
    rate2: float
    activated: int
    total: int
    # ① 投放覆盖：trigger oracle 过滤前的候选步池（total 是过滤后的分母）
    sampled: int = 0
    # ② 激活来源：关键词锚点命中 / 语义相似度过阈，两者可重叠，并集即 activated
    keyword_hits: int = 0
    similarity_hits: int = 0
    # ③ 采纳正确：Rate₂ 的分子分母（activated 中能判定字段正确性的那部分）
    rate2_correct: int = 0
    rate2_total: int = 0

    def funnel(self) -> dict[str, float]:
        """三段留存率，供诊断「卡在哪一道」。分母为 0 的段记 0。"""
        return {
            "coverage": self.total / self.sampled if self.sampled else 0.0,
            "activation": self.activated / self.total if self.total else 0.0,
            "adoption": self.rate2_correct / self.rate2_total if self.rate2_total else 0.0,
        }


@dataclass
class AnalysisResult:
    """一次 analyze 的产物。"""

    report: RateReport
    state: str | None
    true_failure: bool = False


def _oracle_relevant(chunk: Chunk, samples: list[StepSample]) -> list[StepSample]:
    """按 chunk.trigger_condition 过滤应激活步（oracle 分母）。无条件则全量。"""
    condition = OracleCondition.from_dict(chunk.trigger_condition)
    if condition is None:
        return samples
    return [
        s for s in samples
        if should_activate(condition, s.obs, s.recent_commands or [])
    ]


def measure_rates(
    samples: list[StepSample],
    chunk: Chunk,
    similarity_fn: Callable[[str, str], float] | None = token_cosine,
    theta: float = THETA1,
) -> RateReport:
    """binary/soft Rate₁ + Rate₂。分母经 Trigger Oracle 过滤。无有效样本返回全 0。"""
    relevant = _oracle_relevant(chunk, samples)
    if not relevant:
        # 覆盖为 0 也要留下候选池大小，否则「没被投放到」和「没样本」分不开
        return RateReport(0.0, 0.0, 0.0, 0, 0, sampled=len(samples))

    sims = [
        similarity_fn(chunk.fix_text, s.thought) if similarity_fn is not None else 0.0
        for s in relevant
    ]
    keyword_flags = [
        any(kw.lower() in (s.thought or "").lower() for kw in chunk.keyword_anchors)
        for s in relevant
    ]
    similarity_flags = [sim >= theta for sim in sims]
    activated_flags = [k or s for k, s in zip(keyword_flags, similarity_flags)]
    total = len(relevant)
    activated = [s for s, flag in zip(relevant, activated_flags) if flag]
    binary_rate1 = len(activated) / total
    soft_rate1 = sum(sims) / total  # 平均 cosine，连续信号（不过阈）

    exec_samples = [s for s in activated if s.field_correct is not None]
    correct = sum(1 for s in exec_samples if s.field_correct)
    rate2 = correct / len(exec_samples) if exec_samples else 0.0
    return RateReport(
        binary_rate1, soft_rate1, rate2, len(activated), total,
        sampled=len(samples),
        keyword_hits=sum(keyword_flags),
        similarity_hits=sum(similarity_flags),
        rate2_correct=correct,
        rate2_total=len(exec_samples),
    )


class GraphAnalyzer:
    """按 Coord 测量 Rate 并驱动 FragmentStore 的 Recipe 状态机。"""

    def __init__(self, fragment_store: FragmentStore) -> None:
        self.fragment_store = fragment_store
        self.stage = "stable"

    def locate_coord(
        self,
        goal_structure: GoalStructure,
        segment_type: str = "default",
        ensure_init: bool = True,
    ) -> Coord:
        """C-1：从目标系统 active chain 取阶段子目标，组合 segment_type 得权威 Coord。"""
        chain = goal_structure.active_chain
        if len(chain) >= 2:
            phase = chain[1].description
        elif chain:
            phase = chain[-1].description
        else:
            phase = goal_structure.top_goal
        coord = (phase, segment_type)
        if ensure_init:
            self.fragment_store.ensure_coord_initialized(coord)  # C-7
        return coord

    def _transitions_enabled(self) -> bool:
        return self.stage not in _FROZEN_STAGES

    def analyze(
        self,
        coord: Coord,
        chunk: Chunk,
        samples: list[StepSample],
        similarity_fn: Callable[[str, str], float] | None = token_cosine,
        theta: float = THETA1,
    ) -> AnalysisResult:
        """测量该 Coord/Chunk 的 Rate 并按三路分流记入 Recipe。返回报告/新状态/TRUE_FAILURE。"""
        report = measure_rates(samples, chunk, similarity_fn, theta)
        state = self.fragment_store.record_round(
            coord, chunk.chunk_id, report.binary_rate1, report.soft_rate1,
            advance=self._transitions_enabled(),
        )
        recipe = self.fragment_store.get_recipe(coord, chunk.chunk_id)
        true_failure = bool(recipe and recipe.is_true_failure(report.binary_rate1))
        return AnalysisResult(report=report, state=state, true_failure=true_failure)

    def on_harness_version_change(self, new_version: str, deployment_stage: str) -> None:
        """C-6：由 version_manager.deploy 显式调用。切窗口 + 冷启动保护。"""
        self.stage = deployment_stage
        self.fragment_store.on_version_change(new_version, deployment_stage)
