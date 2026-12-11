"""补丁生成器（Phase 1 进化层 · P1.E4，设计文档 §11）。

``generate(attributions, ...) -> candidates``：为每条归因生成一个 harness 资产候选补丁。

v0 纪律（简洁优先）：补丁**内容**本质由 LLM 生成，此处通过依赖注入的 ``content_fn``
产出（默认给出结构化占位内容），骨架负责组织候选的元数据与去向。生成的候选**不直接
上线**——必须先过 validation_gate（多 seed 配对检验）。

C-7 下游：新 Coord 的 deductive_draft 空 Recipe 注入候选规则，由 Phase 3 的 FragmentStore
承接（此处不耦合 Phase 3 桩）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from loguru import logger

from sn_agent.eval.taxonomy import normalize as normalize_task_type
from sn_agent.evolver.asset_classifier import correct_asset_type
from sn_agent.evolver.attribution_engine import Attribution


@dataclass
class PatchCandidate:
    """一个待验证的 harness 资产候选补丁。"""

    candidate_id: str
    target_asset_type: str
    target_hint: str
    patch_kind: str          # add / modify
    content: str
    rationale: str
    source_weakness_id: str
    # Manually constructed/imported candidates remain deployable by default.
    # The built-in fallback generator marks its explanatory placeholder below.
    content_source: str = "external"
    # External applicability metadata. Asset location (target_hint) is not a Coord.
    applicability: dict | None = None


def _default_content(attribution: Attribution, evidence: str = "") -> str:
    """默认占位内容：结构化描述要改什么，供人工/LLM 后续替换。"""
    return (
        f"[{attribution.asset_type}] 针对 {attribution.asset_hint!r} 的候选修改："
        f"{attribution.rationale}"
    )


def _applicability_for(attribution: Attribution) -> dict:
    task_type = normalize_task_type(attribution.task_type) if attribution.task_type else ""
    coords = (
        [{"task_type": task_type, "segment_type": "default"}]
        if task_type
        else [{"segment_type": "default"}]
    )
    trigger = None
    if (
        attribution.weakness_category == "recurring_error"
        and attribution.weakness_signature.strip()
    ):
        trigger = {
            "obs_contains_any": [attribution.weakness_signature.strip()]
        }
    return {
        "eligibility_class": "conditional" if trigger else "advisory",
        "coords": coords,
        "scope": "task_epoch",
        "trigger": trigger,
        "source": "patch_generator",
    }


def generate(
    attributions: list[Attribution],
    content_fn: Callable[[Attribution, str], str] | None = None,
    rate_report: dict | None = None,  # Phase 3 Rate₁/Rate₂ 输入，v0 暂不深用
    evidence_map: dict[str, str] | None = None,
    failures: list[dict] | None = None,
) -> list[PatchCandidate]:
    """为每条归因生成一个候选补丁。

    ``content_fn(attribution, evidence)``：第二参是该弱点的证据包文本（失败轨迹摘录，
    方案A），由 ``evidence_map[weakness_id]`` 提供；未提供时为空串。
    """
    make_content = content_fn or _default_content
    content_source = "generated" if content_fn is not None else "placeholder"
    evidence_map = evidence_map or {}
    candidates: list[PatchCandidate] = []
    for i, attr in enumerate(attributions):
        # 内容生成失败（如 LLM 上游错误）→ 跳过该候选，绝不产出/部署垃圾内容。
        try:
            content = make_content(attr, evidence_map.get(attr.weakness_id, ""))
        except Exception as exc:
            if failures is not None:
                failures.append({"weakness_id": attr.weakness_id, "reason": str(exc)})
            logger.warning("候选 {} 内容生成失败，跳过：{}", attr.weakness_id, exc)
            continue
        if content_source == "generated" and not (content or "").strip():
            if failures is not None:
                failures.append({"weakness_id": attr.weakness_id, "reason": "empty_content"})
            logger.warning("候选 {} 生成内容为空，跳过", attr.weakness_id)
            continue
        # 资产类型校正（进化⑤）：归因在生成**之前**做，只能按签名猜；等内容写出来
        # 才知道它实际是「行为约束」还是「可复用流程」。真实数据里 12 个 skill 候选
        # 有 11 个是「禁止…必须…」的规则，却按 skill 落地成 always-on SKILL.md。
        # 只在 skill↔prompt_rule 间纠偏（同为文本注入通道，换类无落地风险）。
        asset_type, correction = correct_asset_type(attr.asset_type, content)
        if correction:
            logger.info("候选 {} {}", attr.weakness_id, correction)
        patch_kind = "modify" if asset_type in ("tool", "skill") else "add"
        candidates.append(PatchCandidate(
            candidate_id=f"patch-{i}-{attr.weakness_id}",
            target_asset_type=asset_type,
            target_hint=attr.asset_hint,
            patch_kind=patch_kind,
            content=content,
            rationale=(f"{attr.rationale}（{correction}）" if correction
                       else attr.rationale),
            source_weakness_id=attr.weakness_id,
            content_source=content_source,
            applicability=(
                _applicability_for(attr)
                if asset_type == "prompt_rule"
                else None
            ),
        ))
    return candidates
