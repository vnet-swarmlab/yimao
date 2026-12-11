"""进化编排：生成、静态筛、评测并暂存 shadow；晋级由独立发布流程负责。"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sn_agent.evolver import deployer
from sn_agent.evolver.attribution_engine import Attribution
from sn_agent.evolver.control_store import exclusive_writer
from sn_agent.evolver.patch_generator import PatchCandidate
from sn_agent.evolver.pipeline import run_evolution
from sn_agent.evolver.state import EvolverState, discover_new_runs
from sn_agent.evolver.static_gate import static_reject_reason
from sn_agent.evolver.validation_gate import ValidationResult

# 决策类型（传给 decide 回调，供其决定如何向人类提问）
DECISION_CONFIRM = "confirm_accept"   # 候选过 gate，是否放行部署
DECISION_INCONCLUSIVE = "inconclusive"  # gate 无法决策（弃权/无信号），请人工裁决


def pending_cycle_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "evolver" / "pending_cycle.json"


def _load_pending_cycle(data_dir: str | Path) -> dict | None:
    from sn_agent.evolver.control_store import read_document
    value = read_document(data_dir, "pending_cycle", legacy=pending_cycle_path(data_dir))
    return value if isinstance(value, dict) else None


def _write_pending_cycle(data_dir: str | Path, payload: dict | None) -> None:
    from sn_agent.evolver.control_store import write_document
    write_document(data_dir, "pending_cycle", payload, export=pending_cycle_path(data_dir))


@dataclass
class CandidateOutcome:
    """单个候选在本次进化中的去向。"""

    candidate: PatchCandidate
    gate: ValidationResult | None
    decision: str            # deployed / skipped / rejected / no_channel
    deployed_version: str | None = None
    note: str = ""


@dataclass
class CycleResult:
    """一次完整进化的结果。"""

    run_ids: list[str] = field(default_factory=list)
    verdicts: dict[str, str] = field(default_factory=dict)
    weaknesses: list[dict] = field(default_factory=list)
    outcomes: list[CandidateOutcome] = field(default_factory=list)
    injected_ok: bool | None = None  # 末步生效验证结果（None=未验证）

    @property
    def staged(self) -> list[CandidateOutcome]:
        return [o for o in self.outcomes if o.decision == "staged"]

    @property
    def deployed(self) -> list[CandidateOutcome]:
        return [o for o in self.outcomes if o.decision == "deployed"]


def _noop_step(phase: str, detail: str) -> None:  # pragma: no cover
    return None


def _default_decide(kind: str, candidate: PatchCandidate, gate: ValidationResult | None) -> str:
    """默认同意暂存；此回调不授权晋级 stable。"""
    return "deploy"


def _is_inconclusive(gate: ValidationResult | None) -> bool:
    return gate is None or gate.decision == "abstain"


def _gate_blocks(gate: ValidationResult | None) -> bool:
    """Rejected evidence blocks staging; abstention may only produce a draft."""
    return gate is not None and gate.decision == "reject"


@exclusive_writer(0)
def run_evolution_cycle(
    data_dir: str | Path,
    *,
    run_ids: list[str] | None = None,
    judge_fn: Callable[[list[str]], dict[str, str]] | None = None,
    content_fn: Callable[[Attribution, str], str] | None = None,
    gate_fn: Callable[[PatchCandidate], ValidationResult | None] | None = None,
    decide: Callable[[str, PatchCandidate, ValidationResult | None], str] = _default_decide,
    on_step: Callable[[str, str], None] = _noop_step,
    workspace: str | Path | None = None,
    min_samples: int = 1,
    verify_injection: Callable[[], bool] | None = None,
    stateful_task_types: tuple[str, ...] = ("interactive_env",),
) -> CycleResult:
    """跑一遍完整进化。``run_ids=None`` 时消费游标里的新 run。"""
    data_dir = Path(data_dir)
    result = CycleResult()
    pending = _load_pending_cycle(data_dir)

    # 目标 run
    state = EvolverState.load(data_dir)
    if pending is not None:
        run_ids = [str(item) for item in pending.get("run_ids", [])]
    elif run_ids is None:
        run_ids = discover_new_runs(data_dir, state)
    result.run_ids = list(run_ids)
    on_step("目标", f"{len(run_ids)} 个 run" + (f"：{', '.join(run_ids)}" if run_ids else "（无新 run）"))
    if not run_ids:
        return result

    def guarded(call):
        """Restore the pre-cycle cursor when an interrupt/error aborts the transaction."""
        try:
            return call()
        except BaseException:
            if _load_pending_cycle(data_dir) is None:
                # Generation failed before a resumable candidate batch was persisted.
                state.save(data_dir)
                on_step("恢复", "候选生成未完成，已恢复运行前游标")
            else:
                on_step("恢复", "进化未完成，已保存候选进度；下次从当前候选续跑")
            raise

    if pending is not None:
        result.verdicts = dict(pending.get("verdicts") or {})
        result.weaknesses = list(pending.get("weaknesses") or [])
        candidates = [PatchCandidate(**item) for item in pending.get("candidates", [])]
        start_index = max(0, min(int(pending.get("next_index") or 0), len(candidates)))
        on_step("恢复", f"未完成进化批次：候选 {start_index}/{len(candidates)}，从断点续跑")
    else:
        # 1) 判分
        if judge_fn is not None:
            result.verdicts = judge_fn(run_ids)
            passed = sum(1 for v in result.verdicts.values() if v == "pass")
            on_step("判分", f"judge {len(result.verdicts)} 个 | pass={passed} fail={len(result.verdicts) - passed}")
        else:
            on_step("判分", "跳过（未提供 judge，按 run 状态兜底）")

        # 2) 挖掘 + 3) 生成
        def persist_generated(summary):
            if summary["candidates"]:
                _write_pending_cycle(data_dir, {
                    "schema_version": 2, "cycle_id": uuid.uuid4().hex,
                    "run_ids": summary["run_ids"], "verdicts": result.verdicts,
                    "weaknesses": summary["weaknesses"], "candidates": summary["candidates"],
                    "next_index": 0,
                })

        summary = guarded(
            lambda: run_evolution(
                run_ids, data_dir, content_fn=content_fn,
                verdicts=result.verdicts or None, min_samples=min_samples,
                on_generated=persist_generated,
                stateful_task_types=stateful_task_types,
            )
        )
        result.run_ids = list(summary.get("run_ids", run_ids))
        result.weaknesses = summary["weaknesses"]
        on_step("挖掘", f"弱点 {len(result.weaknesses)}"
                + ("：" + "; ".join(f"{w['category']}/{w['signature'][:40]}" for w in result.weaknesses)
                   if result.weaknesses else ""))
        candidates = [PatchCandidate(**c) for c in summary["candidates"]]
        on_step("生成", f"候选补丁 {len(candidates)}"
                + (f"（去重跳过 {summary.get('deduped_candidates', 0)}）" if summary.get("deduped_candidates") else ""))
        start_index = 0
        if candidates:
            pending = _load_pending_cycle(data_dir) or {
                "schema_version": 2,
                "cycle_id": uuid.uuid4().hex,
                "run_ids": list(run_ids),
                "verdicts": result.verdicts,
                "weaknesses": result.weaknesses,
                "candidates": summary["candidates"],
                "next_index": 0,
            }
            _write_pending_cycle(data_dir, pending)
    if not candidates:
        return result

    # 4) 逐候选门控 + 决策（不能决策→人工）
    assert pending is not None
    for index, cand in enumerate(candidates[start_index:], start=start_index):
        if index != start_index:
            pending["next_index"] = index
            _write_pending_cycle(data_dir, pending)
        if cand.content_source == "placeholder":
            result.outcomes.append(CandidateOutcome(
                cand, None, "skipped",
                note="占位候选只能审阅，必须生成或人工填写真实内容后才能部署",
            ))
            on_step("门控", f"{cand.candidate_id[:40]}: 跳过（占位候选）")
            continue
        if not deployer.is_applicable(cand):
            result.outcomes.append(CandidateOutcome(
                cand, None, "no_channel",
                note=f"asset={cand.target_asset_type} 无自动落地通道",
            ))
            on_step("门控", f"{cand.candidate_id[:40]}: 跳过（无落地通道）")
            continue

        # 去重：按需技能也会占据目录预算，已有高度相似的技能就不重复上线。
        if cand.target_asset_type == "skill":
            dup = deployer.find_similar_deployed_skill(data_dir, cand.content)
            if dup:
                result.outcomes.append(CandidateOutcome(
                    cand, None, "skipped",
                    note=f"已有同类 skill（{dup}），相似度≥阈值，不重复部署"))
                on_step("去重", f"{cand.candidate_id[:40]}: 跳过（已有同类 {dup[:40]}）")
                continue

        # 静态质量筛（进化①）：零成本预筛，在昂贵 gate 之前拦掉明显劣质的候选。
        # 自动路径没有 gate_fn（配对复跑太贵），此前等于「生成即部署」。
        static_reason = static_reject_reason(cand)
        if static_reason:
            result.outcomes.append(CandidateOutcome(
                cand, None, "rejected", note=f"静态筛拒绝：{static_reason}"))
            on_step("静态筛", f"{cand.candidate_id[:40]}: 拒绝（{static_reason}）")
            continue

        capacity_reason = deployer.rule_capacity_reject_reason(data_dir, cand)
        if capacity_reason:
            result.outcomes.append(CandidateOutcome(
                cand, None, "capacity_blocked", note=capacity_reason,
            ))
            on_step("容量", f"{cand.candidate_id[:40]}: 延后（规则池已满）")
            continue

        gate = guarded(lambda: gate_fn(cand)) if gate_fn is not None else None
        gate_desc = gate.method if gate else "无 gate"
        on_step("门控", f"{cand.candidate_id[:40]}: {gate_desc}"
                + (f" accepted={gate.accepted}" if gate else ""))

        # 统一消费 gate 决策；弃权候选最多暂存 shadow。
        if _gate_blocks(gate):
            result.outcomes.append(CandidateOutcome(cand, gate, "rejected",
                                                    note=f"gate 证明退化：{gate.detail}"))
            on_step("门控", f"{cand.candidate_id[:40]}: 拒绝（证明更差）")
            continue

        kind = DECISION_CONFIRM if (gate and gate.accepted) else DECISION_INCONCLUSIVE
        choice = guarded(lambda: decide(kind, cand, gate))
        if choice != "deploy":
            result.outcomes.append(CandidateOutcome(cand, gate, "skipped", note="人工跳过"))
            on_step("部署", f"{cand.candidate_id[:40]}: 人工跳过")
            continue

        # 5) 暂存不可变 bundle；完整 bundle 的晋级单独评测。
        def deploy_candidate():
            rel = deployer.apply_candidate(
                data_dir, cand, gate or _unmeasured_gate(), workspace=workspace,
                operation_id=f"{pending.get('cycle_id', 'legacy')}:{index}",
            )
            return rel

        rel = guarded(deploy_candidate)
        note = "已暂存 shadow；需完整发布包评测后显式晋级"
        result.outcomes.append(CandidateOutcome(cand, gate, "staged",
                                                deployed_version=rel.version, note=note))
        on_step("部署", f"{cand.candidate_id[:40]} → {cand.target_asset_type} → v{rel.version} shadow")

    from sn_agent.evolver.control_store import candidate_record
    for outcome in result.outcomes:
        key = state.candidate_key(outcome.candidate.source_weakness_id, outcome.candidate.content)
        candidate_record(data_dir, key, {
            "stage": "repair_required" if outcome.decision == "no_channel" else outcome.decision,
            "reason": outcome.note, "gate": asdict(outcome.gate) if outcome.gate else None,
            "version": outcome.deployed_version,
        })

    pending["next_index"] = len(candidates)
    _write_pending_cycle(data_dir, pending)
    _write_pending_cycle(data_dir, None)
    pending_cycle_path(data_dir).unlink(missing_ok=True)

    return result


def _unmeasured_gate() -> ValidationResult:
    return ValidationResult(False, "abstain_no_evaluator", 0, 0.0, 0, 0, 0, 1.0,
                            detail="未提供评测器，仅暂存候选", evidence_level="none")
