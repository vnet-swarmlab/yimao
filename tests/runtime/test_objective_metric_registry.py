"""完成契约的指标词表可注册化。

背景：``_METRIC_ALIASES`` 此前把整张表（含某个 MUD 专有的「实战经验」）硬编码在
核心里，与运行时自称的 domain-neutral 边界矛盾。结构性模式（「达到 N」这类语法）
属于核心，指标词表属于领域。
"""

from __future__ import annotations

import pytest

from sn_agent.runtime.completion_contract import (
    CompletionContract,
    register_objective_metrics,
    reset_objective_metrics,
)


@pytest.fixture(autouse=True)
def _isolated_registry():
    """词表是模块级全局状态，逐用例复位避免相互污染。"""
    reset_objective_metrics()
    yield
    reset_objective_metrics()


class TestGenericDefaults:
    """跨领域常见的计量名词仍然开箱可用。"""

    @pytest.mark.parametrize(("text", "key", "target"), [
        ("把积分积累到2万", "score", 20_000),
        ("将等级提升到30", "level", 30),
        ("把余额充到500", "balance", 500),
        ("reach 20k exp", "exp", 20_000),
        ("raise score to 900", "score", 900),
    ])
    def test_default_vocabulary_still_parses(self, text, key, target):
        contract = CompletionContract.from_task_text(text)
        assert contract is not None
        assert any(
            item.key == key and item.target == target for item in contract.criteria
        ), [item.key for item in contract.criteria]


class TestDomainTermsAreNotInCore:
    def test_mud_specific_term_is_gone_from_defaults(self):
        """领域专有词不再随核心发布。"""
        contract = CompletionContract.from_task_text("把实战经验积累到10万")
        assert contract is not None
        # 「经验」仍是通用词，会命中；但不应产出以「实战经验」为独立指标的判据
        assert all("实战" not in item.key for item in contract.criteria)

    def test_adapter_can_register_its_own_vocabulary(self):
        register_objective_metrics({"声望": ("reputation", "声望", "威望")})
        contract = CompletionContract.from_task_text("把声望刷到3000")
        assert contract is not None
        criterion = next(item for item in contract.criteria if item.key == "reputation")
        assert criterion.target == 3000
        assert "威望" in criterion.aliases

    def test_longer_alias_wins_over_a_shorter_prefix(self):
        """注册长别名后必须优先匹配，否则会被通用短词吃掉一半。"""
        register_objective_metrics({"实战经验": ("battle_exp", "实战经验")})
        contract = CompletionContract.from_task_text("把实战经验积累到10万")
        assert contract is not None
        assert any(item.key == "battle_exp" for item in contract.criteria)

    def test_registration_is_idempotent_and_last_write_wins(self):
        register_objective_metrics({"声望": ("reputation",)})
        register_objective_metrics({"声望": ("renown", "声望")})
        contract = CompletionContract.from_task_text("把声望刷到100")
        assert contract is not None
        assert any(item.key == "renown" for item in contract.criteria)

    def test_reset_restores_generic_defaults(self):
        register_objective_metrics({"声望": ("reputation",)})
        reset_objective_metrics()
        contract = CompletionContract.from_task_text("把声望刷到100")
        # 未注册的词不再是已知指标；通用词仍然可用
        assert contract is None or all(
            item.key != "reputation" for item in contract.criteria
        )
        assert CompletionContract.from_task_text("把积分积累到2万") is not None


class TestStructuralPatternStaysInCore:
    def test_unknown_metric_does_not_create_a_criterion(self):
        """只认识词表里的指标：否则「把文件压缩到500」会被读成 >=500 的目标。"""
        contract = CompletionContract.from_task_text("请把安装包压缩到500")
        assert contract is None or contract.criteria == ()
