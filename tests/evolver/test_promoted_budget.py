"""promoted 停留预算:打通淘汰口。

promoted 本该是精炼中间态,但没有出口就成了停车场——实证 23 条已部署规则 0 淘汰,
3 条连续三轮零激活仍靠 soft_rate1>=0.15 存活,平均 Rate₁ 只有 3.3%。
soft 衡量的是语义相关度,不是效果。
"""

from __future__ import annotations

from sn_agent.runtime.fragment_store import (
    PROMOTED_MAX_ROUNDS,
    SOFT_PROMOTE_THRESHOLD,
    Chunk,
    FragmentStore,
    Recipe,
)

HIGH_SOFT = SOFT_PROMOTE_THRESHOLD + 0.1


def _recipe(*, policy_required=False, state="promoted"):
    return Recipe(
        coord=("interactive_env", "default"),
        chunk=Chunk(chunk_id="c1", text="因", fix_text="果",
                    policy_required=policy_required),
        state=state,
    )


class TestStayBudget:
    def test_survives_within_budget(self):
        """预算内仍留在 promoted 精炼。"""
        r = _recipe()
        for _ in range(PROMOTED_MAX_ROUNDS):
            r.record_round(binary_rate1=0.0, soft_rate1=HIGH_SOFT)
        assert r.state == "promoted"
        assert r.promoted_rounds == PROMOTED_MAX_ROUNDS

    def test_removed_once_budget_exhausted(self):
        """超出预算即淘汰,soft 再高也不留——这是本次改造的核心。"""
        r = _recipe()
        for _ in range(PROMOTED_MAX_ROUNDS + 1):
            r.record_round(binary_rate1=0.0, soft_rate1=HIGH_SOFT)
        assert r.state == "removed"

    def test_activation_resets_budget(self):
        """激活成功即清零:间歇起作用的规则不该被累计计数拖死。"""
        r = _recipe()
        for _ in range(PROMOTED_MAX_ROUNDS):
            r.record_round(binary_rate1=0.0, soft_rate1=HIGH_SOFT)
        r.record_round(binary_rate1=0.5, soft_rate1=HIGH_SOFT)
        assert r.state == "validated"
        assert r.promoted_rounds == 0

    def test_low_nonzero_activation_does_not_revalidate(self):
        """重验证阈值必须与 relapse 阈值一致，避免低激活规则来回弹跳。"""
        r = _recipe()
        r.record_round(binary_rate1=0.05, soft_rate1=HIGH_SOFT)
        assert r.state == "promoted"
        assert r.promoted_rounds == 1

    def test_low_soft_still_removed_immediately(self):
        """soft 不达标仍是当轮直接淘汰,预算不给它续命。"""
        r = _recipe()
        r.record_round(binary_rate1=0.0, soft_rate1=0.0)
        assert r.state == "removed"


class TestPolicyRequiredExempt:
    def test_policy_rule_never_auto_removed(self):
        """纠正型规则「必须被遵守」,低 Rate₁ 走 TRUE_FAILURE 告警交人工,不自动摘除。"""
        r = _recipe(policy_required=True)
        for _ in range(PROMOTED_MAX_ROUNDS * 3):
            r.record_round(binary_rate1=0.0, soft_rate1=0.0)
        assert r.state == "promoted"

    def test_policy_rule_budget_not_accumulated(self):
        r = _recipe(policy_required=True)
        for _ in range(5):
            r.record_round(binary_rate1=0.0, soft_rate1=HIGH_SOFT)
        assert r.promoted_rounds == 0


class TestVersionChange:
    def test_budget_resets_on_version_change(self):
        """换 harness 版本后旧版的零激活不该算在新版头上。"""
        r = _recipe()
        for _ in range(PROMOTED_MAX_ROUNDS):
            r.record_round(binary_rate1=0.0, soft_rate1=HIGH_SOFT)
        r.on_version_change()
        assert r.promoted_rounds == 0
        r.record_round(binary_rate1=0.0, soft_rate1=HIGH_SOFT)
        assert r.state == "promoted"  # 重新起算,没被立刻淘汰


class TestPersistence:
    def test_budget_survives_roundtrip(self):
        """计数必须落盘,否则每次重启都白给一个完整窗口。"""
        store = FragmentStore()
        r = _recipe()
        r.record_round(binary_rate1=0.0, soft_rate1=HIGH_SOFT)
        store._recipes[(r.coord, "c1")] = r
        back = FragmentStore.from_dict(store.to_dict())
        assert next(iter(back._recipes.values())).promoted_rounds == 1

    def test_legacy_archive_defaults_to_zero(self):
        """旧存档无此字段 → 从 0 起算,给存量规则一个完整预算窗口。"""
        store = FragmentStore.from_dict({"recipes": [{
            "coord": ["interactive_env", "default"], "chunk_id": "c1",
            "chunk": {"chunk_id": "c1", "text": "因", "fix_text": "果",
                      "keyword_anchors": [], "trigger_condition": None,
                      "policy_required": False},
            "state": "promoted", "rate1_rounds": [0.0, 0.0, 0.0],
        }]})
        assert next(iter(store._recipes.values())).promoted_rounds == 0
