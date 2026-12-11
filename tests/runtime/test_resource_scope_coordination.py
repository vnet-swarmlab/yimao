"""作用域协调：一次观测 → 绑定版本 → 目标失效/恢复 → 证据拦截。

与 test_resource_binding_scope 的分工：那里验证各部件自身，这里验证串起来之后
的行为，并确认「没有适配器登记绑定时全链路静默」。
"""

from __future__ import annotations

from sn_agent.runtime.evidence_verifier import verify_step_references
from sn_agent.runtime.feasibility_ledger import Clause, FeasibilityLedger, TriggerCondition
from sn_agent.runtime.resource import BindingRegistry, ResourceScope
from sn_agent.runtime.trace import AgentStep, TraceRecorder

# 测试用占位服务器地址与角色标识（RFC 5737 文档保留 IP，非真实服务或账号）
_KEY = "mud://198.51.100.10:6666/session"
_QUOTE = "恭喜您成为峨嵋派的第五代弟子"


def _scope(tmp_path, ledger: FeasibilityLedger | None = None) -> ResourceScope:
    return ResourceScope(BindingRegistry(tmp_path / "bindings.json"), ledger)


def _ledger_bound_to_epoch(epoch: int) -> FeasibilityLedger:
    ledger = FeasibilityLedger()
    ledger.record(
        "g-master", "feasible",
        trigger=TriggerCondition([Clause(f"binding_epoch:{_KEY}", "==", epoch)]),
    )
    return ledger


def test_reconnect_does_not_trigger_replanning(tmp_path):
    ledger = _ledger_bound_to_epoch(1)
    scope = _scope(tmp_path, ledger)
    scope.observe(_KEY, "role:demo_user_a", at_step=20)

    event = scope.observe(_KEY, "role:demo_user_a", at_step=300, reconnected=True)

    assert not event.requires_replanning
    assert ledger.get("g-master").state == "feasible"


def test_subject_change_retires_the_bound_goal(tmp_path):
    ledger = _ledger_bound_to_epoch(1)
    scope = _scope(tmp_path, ledger)
    scope.observe(_KEY, "role:demo_user_a", at_step=20)

    event = scope.observe(_KEY, "role:demo_user_b", at_step=888)

    assert event.retired == ["g-master"]
    assert event.requires_replanning
    assert ledger.get("g-master").state == "needs_prerequisite"


def test_returning_to_the_known_subject_reactivates_the_goal(tmp_path):
    """真实序列：误读→切回。目标应原样恢复，不必重新规划成新目标。"""
    ledger = _ledger_bound_to_epoch(1)
    scope = _scope(tmp_path, ledger)
    scope.observe(_KEY, "role:demo_user_a", at_step=20)
    scope.observe(_KEY, "role:demo_user_b", at_step=888)

    event = scope.observe(_KEY, "role:demo_user_a", at_step=966)

    assert event.reactivated == ["g-master"]
    assert ledger.get("g-master").state == "feasible"


def test_suspected_reset_asks_for_adjudication_without_changing_epoch(tmp_path):
    scope = _scope(tmp_path, _ledger_bound_to_epoch(1))
    scope.observe(_KEY, "role:demo_user_a", at_step=20)

    event = scope.observe(_KEY, "role:demo_user_a", at_step=300, suspect_reset=True)

    assert event.needs_adjudication
    assert not event.requires_replanning
    assert event.binding.binding_epoch == 1


def _recorder_with_master_receipt(tmp_path) -> TraceRecorder:
    recorder = TraceRecorder(tmp_path)
    recorder.append_step(AgentStep(
        step=234, timestamp="t", action="execute", reasoning="",
        working_memory="", environment_response=_QUOTE, action_status="success",
    ))
    return recorder


def test_verifier_rejects_evidence_from_a_retired_binding(tmp_path):
    recorder = _recorder_with_master_receipt(tmp_path / "trace")
    scope = _scope(tmp_path)
    scope.observe(_KEY, "role:demo_user_a", at_step=20)
    scope.observe(_KEY, "role:demo_user_b", at_step=888)

    result = verify_step_references(
        recorder, [234], claim=_QUOTE, out_of_scope=scope.out_of_scope(_KEY),
    )

    assert not result.verified
    assert "retired object binding" in result.reason


def test_verifier_accepts_the_same_evidence_once_the_subject_returns(tmp_path):
    recorder = _recorder_with_master_receipt(tmp_path / "trace")
    scope = _scope(tmp_path)
    scope.observe(_KEY, "role:demo_user_a", at_step=20)
    scope.observe(_KEY, "role:demo_user_b", at_step=888)
    scope.observe(_KEY, "role:demo_user_a", at_step=966)

    result = verify_step_references(
        recorder, [234], claim=_QUOTE, out_of_scope=scope.out_of_scope(_KEY),
    )

    assert result.verified


def test_verification_is_unchanged_when_no_adapter_registered_a_binding(tmp_path):
    """没有适配器登记绑定时全链路静默：普通任务不多出任何门槛。"""
    recorder = _recorder_with_master_receipt(tmp_path / "trace")
    scope = _scope(tmp_path)

    with_predicate = verify_step_references(
        recorder, [234], claim=_QUOTE, out_of_scope=scope.out_of_scope(_KEY),
    )
    without_predicate = verify_step_references(recorder, [234], claim=_QUOTE)

    assert with_predicate.verified
    assert with_predicate == without_predicate
