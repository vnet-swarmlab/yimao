"""连续量配对检验:符号检验丢掉差值大小,n=6 必须全胜才显著。

实测两次线上门控全是 accepted=False——gate 事实上只有否决能力、没有肯定能力。
符号秩检验用上差值大小,同样样本量统计力高一档。
"""

from __future__ import annotations

import pytest

from sn_agent.evolver.validation_gate import (
    _binomial_tail,
    _wilcoxon_tail,
    run_paired_validation,
)


class TestWilcoxonExact:
    @pytest.mark.parametrize("deltas,expected", [
        # n=6 秩和为 21;负项排秩 k 时 W+ = 21-k,精确尾概率靠枚举 2^6=64 种符号分配
        ([0.5, 0.4, 0.3, 0.2, 0.15, 0.1], 1 / 64),    # 全胜
        ([0.5, 0.4, 0.3, 0.2, 0.15, -0.1], 2 / 64),   # 负项排秩 1
        ([0.5, 0.4, 0.3, 0.2, -0.15, 0.1], 3 / 64),   # 负项排秩 2
        ([0.5, 0.4, 0.3, -0.2, 0.15, 0.1], 5 / 64),   # 负项排秩 3
    ])
    def test_exact_tail_probabilities(self, deltas, expected):
        assert _wilcoxon_tail(deltas) == pytest.approx(expected)

    def test_ties_dropped_from_sample(self):
        """平局不进检验,与符号检验一致。"""
        assert _wilcoxon_tail([0.1, 0.0, 0.2]) == _wilcoxon_tail([0.1, 0.2])

    def test_empty_and_all_ties_are_not_significant(self):
        assert _wilcoxon_tail([]) == 1.0
        assert _wilcoxon_tail([0.0, 0.0]) == 1.0

    def test_reverse_direction_is_complementary(self):
        d = [0.5, 0.4, 0.3, 0.2, 0.15, -0.1]
        assert _wilcoxon_tail(d, positive=False) == pytest.approx(
            _wilcoxon_tail([-x for x in d]))

    def test_equal_magnitudes_get_average_ranks(self):
        """并列取平均秩,不能因输入顺序不同给出不同 p。"""
        assert _wilcoxon_tail([0.2, 0.2, -0.2]) == pytest.approx(
            _wilcoxon_tail([-0.2, 0.2, 0.2]))


class TestPowerGain:
    def test_small_loss_significant_under_wilcoxon_only(self):
        """本次改造的核心收益:输一场小的仍能放行,符号检验则一律拒。"""
        base = [0.5] * 6
        cand = [1.0, 0.9, 0.8, 0.7, 0.65, 0.4]  # 5 胜 1 负,负的最小
        sign = run_paired_validation(base, cand, test="sign")
        wil = run_paired_validation(base, cand, test="wilcoxon")
        assert sign.wins == wil.wins == 5 and sign.losses == wil.losses == 1
        assert sign.accepted is False and sign.p_value > 0.05
        assert wil.accepted is True and wil.p_value <= 0.05

    def test_large_loss_still_rejected(self):
        """输得大照样不放行——符号秩不是无脑放宽。"""
        base = [0.5] * 6
        cand = [1.0, 0.9, 0.8, 0.7, 0.65, 0.01]  # 那一负是最大幅度
        assert run_paired_validation(base, cand, test="wilcoxon").accepted is False

    def test_sign_test_remains_default(self):
        """默认不变,既有调用方行为不受影响。"""
        r = run_paired_validation([0.5] * 3, [0.6] * 3)
        assert r.method == "paired_sign_test"
        assert r.p_value == _binomial_tail(3, 3)


class TestReversedPValueConsistency:
    def test_wilcoxon_reversed_p_carried_not_recomputed(self):
        """秩信息在 wins/losses 里已丢失,反向 p 必须由检验本身带出来。"""
        base = [0.5] * 6
        cand = [0.1, 0.2, 0.3, 0.4, 0.45, 0.6]  # 5 负 1 胜
        r = run_paired_validation(base, cand, test="wilcoxon")
        assert r.reversed_p_value is not None
        assert r.p_value_reversed() == r.reversed_p_value
        # 与二项分布现算的结果不同——这正是必须带出来的原因
        assert r.p_value_reversed() != _binomial_tail(r.losses, r.wins + r.losses)

    def test_sign_test_reversed_p_computed_on_demand(self):
        r = run_paired_validation([0.5] * 4, [0.1, 0.2, 0.3, 0.9])
        assert r.reversed_p_value is None
        assert r.p_value_reversed() == _binomial_tail(3, 4)


class TestInputValidation:
    def test_unknown_test_rejected(self):
        with pytest.raises(ValueError, match="未知检验方法"):
            run_paired_validation([0.1], [0.2], test="t-test")
