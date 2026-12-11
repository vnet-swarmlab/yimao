"""验证门（Phase 1 进化层 · P1.E5，设计文档 §11 / §12「多 seed 配对检验」）。

未过 gate 的 patch 不上线。核心是**多 seed 配对统计检验**：同一组 seed 上分别测量
baseline 与 candidate 的得分，做配对比较，只有既有实际效应又统计显著时才接受。

统计方法：**配对符号检验（sign test）**——不依赖分布表/scipy：
- 每个 seed 计 delta = candidate - baseline；wins=Δ>0 数，losses=Δ<0 数，ties 排除。
- 单侧 p 值 = P(X ≥ wins | Binomial(wins+losses, 0.5))。
- 接受 = p ≤ alpha 且 平均 delta ≥ min_effect 且 wins > losses。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

DEFAULT_ALPHA = 0.05
DEFAULT_MIN_EFFECT = 0.0


@dataclass
class ValidationResult:
    """一次验证的结论与依据。"""

    accepted: bool
    method: str
    n_seeds: int
    mean_delta: float
    wins: int
    losses: int
    ties: int
    p_value: float
    detail: str = ""
    # 反向 p 值。符号秩检验必须由检验本身算出并带过来——秩信息在 wins/losses
    # 里已经丢了，事后无法重算；符号检验留空，由下方按二项分布现算。
    reversed_p_value: float | None = None
    decision: str = ""
    reason_code: str = ""
    evidence_level: str = "outcome"
    alpha: float = DEFAULT_ALPHA
    min_effect: float = DEFAULT_MIN_EFFECT

    def __post_init__(self) -> None:
        if not self.decision:
            self.decision = (
                "accept" if self.accepted else
                "abstain" if self.method.startswith("abstain") else "reject"
            )
        if self.decision not in {"accept", "reject", "abstain"}:
            raise ValueError(f"Invalid gate decision: {self.decision}")
        self.accepted = self.decision == "accept"
        if not self.reason_code:
            self.reason_code = self.method

    @property
    def permits_promotion(self) -> bool:
        return self.accepted and self.evidence_level == "outcome" and self.n_seeds > 0

    def p_value_reversed(self) -> float:
        """反向单侧 p 值：候选是否显著**更差**（两级 gate 的 L1 拒绝判据）。

        与放行判据必须同源:用符号秩放行却用二项分布拒绝，两个方向的严格程度会不一致。
        """
        if self.reversed_p_value is not None:
            return self.reversed_p_value
        return _binomial_tail(self.losses, self.wins + self.losses)


def _binomial_tail(wins: int, n: int) -> float:
    """P(X ≥ wins | Binomial(n, 0.5))，单侧。"""
    if n == 0:
        return 1.0
    total = math.fsum(math.comb(n, k) for k in range(wins, n + 1))
    return total / (2 ** n)


# 超过此样本量改用正态近似（精确枚举是 2^n）
_WILCOXON_EXACT_MAX_N = 20


def _average_ranks(values: list[float]) -> list[float]:
    """|delta| 的秩（从 1 起，并列取平均秩）。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j + 2) / 2  # 秩从 1 开始，故 +2
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _wilcoxon_tail(deltas: list[float], *, positive: bool = True) -> float:
    """Wilcoxon 符号秩检验的单侧 p 值。

    符号检验只看 delta 的**正负**，0.51 vs 0.50 和 0.90 vs 0.50 一样重；
    符号秩额外用上**差值大小**，同样样本量统计力高一档。实测意义：n=6 时符号检验
    必须 6 战全胜才达 p≤0.05，而符号秩允许输一场——只要那场输得最小
    （p=0.031）或次小（p=0.047）。

    ``positive=False`` 检验反方向（候选是否显著更差）。
    """
    nonzero = [d for d in deltas if d != 0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    if not positive:
        nonzero = [-d for d in nonzero]
    ranks = _average_ranks([abs(d) for d in nonzero])
    observed = math.fsum(r for d, r in zip(nonzero, ranks) if d > 0)

    if n <= _WILCOXON_EXACT_MAX_N:
        # 零假设下每个符号等概率 → 枚举 2^n 种分配求精确尾概率
        hits = 0
        for mask in range(1 << n):
            w = math.fsum(ranks[i] for i in range(n) if mask >> i & 1)
            if w >= observed - 1e-9:
                hits += 1
        return hits / (1 << n)

    # 大样本正态近似（带连续性校正）
    mu = n * (n + 1) / 4
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    if sigma == 0:
        return 1.0
    z = (observed - mu - 0.5) / sigma
    return 0.5 * math.erfc(z / math.sqrt(2))


def run_paired_validation(
    baseline_scores: list[float],
    candidate_scores: list[float],
    min_effect: float = DEFAULT_MIN_EFFECT,
    alpha: float = DEFAULT_ALPHA,
    test: str = "sign",
) -> ValidationResult:
    """对配对得分做检验。两序列长度必须一致（同一组 seed）。

    ``test="sign"``：符号检验（默认，仅用正负）。
    ``test="wilcoxon"``：符号秩检验，额外用上差值大小。得分是连续量（如 replay 的
    match_rate）时应选它——同样样本量统计力高一档，gate 才有可能给出正面结论。
    """
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError("baseline 与 candidate 得分必须一一配对（等长）")
    if test not in ("sign", "wilcoxon"):
        raise ValueError(f"未知检验方法：{test}")
    if not 0 < alpha < 1 or not math.isfinite(min_effect) or min_effect < 0:
        raise ValueError("alpha must be in (0, 1); min_effect must be finite and nonnegative")
    if any(not math.isfinite(v) for v in baseline_scores + candidate_scores):
        raise ValueError("Scores must be finite")
    n = len(baseline_scores)
    deltas = [c - b for b, c in zip(baseline_scores, candidate_scores)]
    wins = sum(1 for d in deltas if d > 0)
    losses = sum(1 for d in deltas if d < 0)
    ties = sum(1 for d in deltas if d == 0)
    mean_delta = math.fsum(deltas) / n if n else 0.0
    if test == "wilcoxon":
        p_value = _wilcoxon_tail(deltas)
        reversed_p = _wilcoxon_tail(deltas, positive=False)
        method = "paired_wilcoxon"
    else:
        p_value = _binomial_tail(wins, wins + losses)
        reversed_p = None  # 由 p_value_reversed() 按二项分布现算
        method = "paired_sign_test"

    accepted = (
        n > 0
        and wins > losses
        and mean_delta >= min_effect
        and p_value <= alpha
    )
    detail = (
        f"n={n} wins={wins} losses={losses} ties={ties} "
        f"mean_delta={mean_delta:.4f} p={p_value:.4f} "
        f"(test={test}, min_effect={min_effect}, alpha={alpha})"
    )
    return ValidationResult(
        accepted=accepted,
        method=method,
        n_seeds=n,
        mean_delta=mean_delta,
        wins=wins,
        losses=losses,
        ties=ties,
        p_value=p_value,
        detail=detail,
        reversed_p_value=reversed_p,
        decision="accept" if accepted else "reject" if losses > wins and mean_delta < -min_effect else "abstain",
        alpha=alpha,
        min_effect=min_effect,
    )


def validate(
    seeds: list[int],
    score_fn: Callable[[int, bool], float],
    min_effect: float = DEFAULT_MIN_EFFECT,
    alpha: float = DEFAULT_ALPHA,
) -> ValidationResult:
    """在每个 seed 上分别测 baseline / candidate 得分并跑配对检验。

    ``score_fn(seed, with_candidate) -> score``：由调用方提供（真实场景=跑一批任务）。
    """
    baseline = [score_fn(s, False) for s in seeds]
    candidate = [score_fn(s, True) for s in seeds]
    return run_paired_validation(baseline, candidate, min_effect, alpha)


def run_composed_validation(
    baseline_scores: list[float],
    composed_scores: list[float],
    min_effect: float = DEFAULT_MIN_EFFECT,
    alpha: float = DEFAULT_ALPHA,
) -> ValidationResult:
    """组合发布前对 composed release 再跑一次配对验证（同一机制）。"""
    result = run_paired_validation(baseline_scores, composed_scores, min_effect, alpha)
    result.method = "paired_sign_test_composed"
    return result
