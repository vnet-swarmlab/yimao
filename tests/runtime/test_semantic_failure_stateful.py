"""有状态环境的语义失败判据。"""

from __future__ import annotations

import pytest

from sn_agent.runtime.action_outcome import (
    normalize_action_outcome,
    register_semantic_failure,
)


def _kind(text: str) -> str | None:
    return normalize_action_outcome("remote_action", text).failure_kind


class TestStatefulRefusals:
    @pytest.mark.parametrize("text,expected", [
        ("你还没有坐骑！", "precondition_unmet"),
        ("你没有那么多的白银。", "precondition_unmet"),
        ("You don't have a mount.", "precondition_unmet"),
        ("这里没有这个人。", "target_absent"),
        ("你要向谁求教？", "target_absent"),
        ("No such person here.", "target_absent"),
        ("然而你今天太累了，无法再进行任何学习了。", "resource_exhausted"),
        ("You are exhausted.", "resource_exhausted"),
        ("五步蛇一口咬在你身上，你死了。", "fatal"),
        ("You died.", "fatal"),
        ("这个方向没有出路。", "no_effect"),
        ("这里不是你能睡的地方！", "no_effect"),
        ("Nothing happens.", "no_effect"),
        ("指令错误，请输入 help 查看游戏帮助。", "invalid_action"),
    ])
    def test_refusal_is_classified(self, text, expected):
        assert _kind(text) == expected

    @pytest.mark.parametrize("text", [
        "武庙\n    这里明显的方向有 east north。",
        "你目前的状态属性如下：\n精神： 100/100  经验： 79118",
        "扬州城大街\n    你来到一条繁华的大街上。",
        "你跟着段正淳学习了一会儿基本轻功。",
        "你运气周天，只觉内力增长了不少。",
        # 房间叙述里含否定措辞，不能误判（实证：曾把成功的 look 判成 target_absent）
        "御膳坊\n    这里是大理国皇宫的御膳坊。皇帝不在这里也就息火了，往东是长廊。",
    ])
    def test_success_not_misclassified(self, text):
        assert normalize_action_outcome("remote_action", text).failed is False

    def test_partial_success_then_exhaustion_is_failure(self):
        """先成功后被资源耗尽打断——必须报告耗尽,否则规划器会继续硬试。"""
        text = ("你开始向段正淳请教十句有关「段氏心法」的疑问。\n"
                "你听了段正淳的指导，似乎有些心得。\n"
                "但是你今天太累了，学习了七次以后只好先停下来。")
        assert _kind(text) == "resource_exhausted"


class TestFailureDrivesRunner:
    def test_failed_flag_set_for_stateful_refusal(self):
        """runner 按 outcome.failed 把事件状态改写为 error 并触发恢复注入。"""
        assert normalize_action_outcome("remote_action", "你还没有坐骑！").failed is True


class TestAdapterRegistration:
    def test_registered_pattern_applies(self):
        register_semantic_failure("custom_kind", r"环境特有的拒绝措辞")
        assert _kind("环境特有的拒绝措辞") == "custom_kind"

    def test_builtin_takes_precedence(self):
        """注册模式在内置之后匹配,不改变已有分类。"""
        register_semantic_failure("custom_kind", r"你还没有")
        assert _kind("你还没有坐骑！") == "precondition_unmet"
