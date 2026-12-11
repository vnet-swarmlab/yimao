"""对象绑定与作用域：换连接不等于换对象，换对象才作废依赖它的目标。

实证背景（2026-09-16）：两个 run 争用同一外部资源，一方的记忆是「已拜师、实战
经验 4510」，另一方实测「未拜师、经验 0」。仅凭记忆矛盾无法断定对象被重置还是
两边在看不同对象，所以核心不做这个判断——只维护绑定版本，由版本决定哪些既有
状态还算数。
"""

from __future__ import annotations

import pytest

from sn_agent.runtime.feasibility_ledger import Clause, FeasibilityLedger, TriggerCondition
from sn_agent.runtime.resource import (
    BINDING_ESTABLISHED,
    BINDING_UNCHANGED,
    STATE_CONFLICT,
    SUBJECT_CHANGED,
    BindingRegistry,
)

# 测试用占位服务器地址与账号（RFC 5737 文档保留 IP，非真实服务或账号）
_KEY = "mud://198.51.100.10:6666/demo_user_a"
_OTHER = "mud://198.51.100.10:6666/demo_user_b"


def _registry(tmp_path) -> BindingRegistry:
    return BindingRegistry(tmp_path / "bindings.json")


def test_first_observation_establishes_a_binding(tmp_path):
    event, binding = _registry(tmp_path).observe(_KEY, "role:杨玉萼")

    assert event == BINDING_ESTABLISHED
    assert binding.binding_epoch == 1


def test_reconnect_to_the_same_subject_keeps_the_binding_epoch(tmp_path):
    """连接重建只推进 connection_generation：断线重连不得作废既有进度。"""
    registry = _registry(tmp_path)
    registry.observe(_KEY, "role:杨玉萼")

    event, binding = registry.observe(_KEY, "role:杨玉萼", reconnected=True)

    assert event == BINDING_UNCHANGED
    assert binding.binding_epoch == 1
    assert binding.connection_generation == 2


def test_a_different_subject_opens_a_new_binding_epoch(tmp_path):
    registry = _registry(tmp_path)
    registry.observe(_KEY, "role:杨玉萼")

    event, binding = registry.observe(_KEY, "role:叶小婉")

    assert event == SUBJECT_CHANGED
    assert binding.binding_epoch == 2


def test_same_subject_with_a_new_incarnation_opens_a_new_epoch(tmp_path):
    """外部系统提供创建代次时，同名对象被重建也能被识别。"""
    registry = _registry(tmp_path)
    registry.observe(_KEY, "role:杨玉萼", incarnation="born-1")

    event, binding = registry.observe(_KEY, "role:杨玉萼", incarnation="born-2")

    assert event == SUBJECT_CHANGED
    assert binding.binding_epoch == 2


def test_suspected_reset_reports_a_conflict_without_guessing_a_new_epoch(tmp_path):
    """指纹相同但实测矛盾：发布 STATE_CONFLICT 重新观测，不擅自开新版本。"""
    registry = _registry(tmp_path)
    registry.observe(_KEY, "role:杨玉萼")

    event, binding = registry.observe(_KEY, "role:杨玉萼", suspect_reset=True)

    assert event == STATE_CONFLICT
    assert binding.binding_epoch == 1


def test_binding_survives_a_restart(tmp_path):
    _registry(tmp_path).observe(_KEY, "role:杨玉萼", incarnation="born-1")

    restored = _registry(tmp_path).current(_KEY)

    assert restored is not None
    assert restored.subject_fingerprint == "role:杨玉萼"
    assert restored.incarnation == "born-1"


def test_world_state_keys_are_per_resource(tmp_path):
    """一个任务用多个资源时各自独立，一个换对象不得牵连另一个。"""
    registry = _registry(tmp_path)
    registry.observe(_KEY, "role:杨玉萼")
    registry.observe(_OTHER, "role:叶小婉")
    registry.observe(_KEY, "role:另一个人")

    state = registry.world_state()

    assert state[f"binding_epoch:{_KEY}"] == 2
    assert state[f"binding_epoch:{_OTHER}"] == 1


@pytest.fixture
def ledger_with_two_resources(tmp_path):
    registry = _registry(tmp_path)
    registry.observe(_KEY, "role:杨玉萼")
    registry.observe(_OTHER, "role:叶小婉")
    ledger = FeasibilityLedger()
    ledger.record(
        "g-demo-a", "feasible", trigger=TriggerCondition(
            [Clause(f"binding_epoch:{_KEY}", "==", 1)]
        ),
    )
    ledger.record(
        "g-demo-b", "feasible", trigger=TriggerCondition(
            [Clause(f"binding_epoch:{_OTHER}", "==", 1)]
        ),
    )
    ledger.record("g-independent", "feasible")  # 未声明资源依赖
    return registry, ledger


def test_subject_change_retires_only_the_goals_bound_to_that_resource(
    ledger_with_two_resources,
):
    registry, ledger = ledger_with_two_resources
    registry.observe(_KEY, "role:另一个人")

    retired = ledger.retire_unmet(registry.world_state(), reason="目标对象已更换")

    assert retired == ["g-demo-a"]
    assert ledger.get("g-demo-b").state == "feasible"
    assert ledger.get("g-independent").state == "feasible"


def test_a_retired_goal_reactivates_when_the_original_object_returns(
    ledger_with_two_resources,
):
    """退回 needs_prerequisite 而非 obsolete：对象换回来就能原样恢复。"""
    registry, ledger = ledger_with_two_resources
    registry.observe(_KEY, "role:另一个人")
    ledger.retire_unmet(registry.world_state())
    assert ledger.get("g-demo-a").state == "needs_prerequisite"

    # 重新核验回到 epoch 1 所对应的世界状态
    reactivated = ledger.on_world_change({f"binding_epoch:{_KEY}": 1})

    assert reactivated == ["g-demo-a"]
    assert ledger.get("g-demo-a").state == "feasible"


def test_evidence_before_a_new_epoch_is_out_of_scope(tmp_path):
    """换对象后，旧对象的 step 不能再支撑当前验收。"""
    registry = _registry(tmp_path)
    registry.observe(_KEY, "role:杨玉萼", at_step=1)
    registry.observe(_KEY, "role:另一个人", at_step=300)

    assert registry.out_of_scope_steps(_KEY, [234, 251, 305, 320]) == [234, 251]


def test_scope_is_unrestricted_until_the_object_actually_changes(tmp_path):
    """没换过对象就没有旧作用域：不得凭空作废本 run 的既有证据。"""
    registry = _registry(tmp_path)
    registry.observe(_KEY, "role:杨玉萼", at_step=1)
    registry.observe(_KEY, "role:杨玉萼", reconnected=True, at_step=300)

    assert registry.out_of_scope_steps(_KEY, [234, 251]) == []


def test_scope_boundary_is_per_resource(tmp_path):
    """一个资源换了对象，另一个资源的证据不受影响。"""
    registry = _registry(tmp_path)
    registry.observe(_KEY, "role:杨玉萼", at_step=1)
    registry.observe(_OTHER, "role:叶小婉", at_step=1)
    registry.observe(_KEY, "role:另一个人", at_step=300)

    assert registry.out_of_scope_steps(_KEY, [234]) == [234]
    assert registry.out_of_scope_steps(_OTHER, [234]) == []


def test_unknown_resource_imposes_no_scope(tmp_path):
    assert _registry(tmp_path).out_of_scope_steps("browser://profile-1", [1, 2]) == []
