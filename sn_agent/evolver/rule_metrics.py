"""已部署规则的离线度量与淘汰（方案C：统一注入通道的生命周期闭环）。

对 ``evolver/recipes.json`` 里的 Coord 化规则，用历史 runs 的 **reasoning（thought）**
跑 Rate₁ 度量（binary/soft，token_cosine + keyword 双信号），驱动 Recipe 三路分流：
持续激活的留（validated）、语义相关未命中的进精炼（promoted）、彻底无关的 removed。
度量状态按 stable 版本独立存储；淘汰会派生新的 shadow maintenance release，不改写 stable。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from sn_agent.evolver.control_store import (
    exclusive_writer,
    read_document,
    transaction,
    write_document,
)
from sn_agent.evolver.deployer import (
    channel_version,
    recipes_store_path,
    stage_rule_retirement,
)
from sn_agent.evolver.fix_text_refiner import refine_for_rate1, should_refine_rate1
from sn_agent.evolver.graph_analyzer import GraphAnalyzer, StepSample
from sn_agent.runtime.fragment_store import Chunk, FragmentStore
from sn_agent.runtime.trace import TraceRecorder, is_valid_run_dir, utc_now_iso


@dataclass
class RuleMetricsReport:
    """一次规则度量的结果。"""

    measured: dict[str, dict] = field(default_factory=dict)  # chunk_id -> {state,binary,soft}
    removed_chunk_ids: list[str] = field(default_factory=list)
    samples: int = 0
    staged_release_version: str | None = None
    review_rule_ids: list[str] = field(default_factory=list)
    refined_chunk_ids: list[str] = field(default_factory=list)  # 本轮被精炼的规则
    evidence_reused: bool = False  # 相同证据批次只报告，不重复推进生命周期


def _evidence_ledger_path(data_dir: Path, version: str | None) -> Path:
    return data_dir / "evolver" / "rule_metrics" / f"{version or 'legacy'}.evidence.json"


def _evidence_signature(data_dir: Path, run_ids: list[str]) -> str:
    """标识一批不可重复计轮的轨迹证据；运行追加新 step 后签名自然变化。"""
    digest = hashlib.sha256()
    for run_id in sorted(set(run_ids)):
        history = data_dir / "runs" / run_id / "history.jsonl"
        digest.update(run_id.encode("utf-8"))
        if history.exists():
            stat = history.stat()
            digest.update(f":{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    return digest.hexdigest()


def _load_evidence_signatures(path: Path) -> set[str]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {str(item) for item in raw.get("signatures", [])}
    except (OSError, ValueError, TypeError, AttributeError):
        return set()


def _save_evidence_signatures(path: Path, signatures: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"signatures": sorted(signatures)}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _collect_samples(data_dir: Path, run_ids: list[str] | None) -> list[StepSample]:
    """从 runs 的 history.jsonl 收集 StepSample（thought=reasoning）。"""
    runs_root = data_dir / "runs"
    if run_ids is None:
        run_ids = sorted(d.name for d in runs_root.iterdir() if is_valid_run_dir(d)) \
            if runs_root.exists() else []
    samples: list[StepSample] = []
    for rid in run_ids:
        recorder = TraceRecorder(runs_root / rid)
        run = recorder.read_run()
        if run is None or run.release_version != channel_version(data_dir, "stable"):
            continue
        for step in recorder.read_steps():
            if step.reasoning.strip():
                samples.append(StepSample(
                    thought=step.reasoning,
                    exposed_rule_ids=step.exposed_rule_ids,
                    sample_id=f"{rid}:{step.step}",
                    obs=step.environment_response,
                ))
    return samples


def _strip_rule_section(md_text: str, candidate_id: str) -> str:
    """从 deployed_rules.md 删除某 candidate 的 section（``## ... · <id>`` 到下一个 ##）。"""
    pattern = re.compile(
        rf"(?ms)^## [^\n]*·\s*{re.escape(candidate_id)}\s*$.*?(?=^## |\Z)"
    )
    return pattern.sub("", md_text).strip() + "\n" if md_text.strip() else md_text


def rule_metrics_store_path(data_dir: str | Path, version: str | None = None) -> Path:
    version = version or channel_version(data_dir, "stable") or "legacy"
    return Path(data_dir) / "evolver" / "rule_metrics" / f"{version}.json"


def rule_funnel_log_path(data_dir: str | Path) -> Path:
    """规则激活漏斗的逐轮追加日志。"""
    return Path(data_dir) / "evolver" / "rule_funnel.jsonl"


def _append_funnel_log(data_dir: Path, version: str, measured: dict) -> None:
    """把本轮漏斗追加落盘。

    每轮一行而非只存最新快照：要判断精炼有没有让激活率往上走，必须看**趋势**，
    单点快照看不出来。写失败只告警——诊断数据丢一轮不该让度量整体失败。
    """
    path = rule_funnel_log_path(data_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ts = utc_now_iso()
        with path.open("a", encoding="utf-8") as f:
            for chunk_id, m in measured.items():
                f.write(json.dumps({
                    "timestamp": ts,
                    "version": version,
                    "chunk_id": chunk_id,
                    "state": m.get("state"),
                    "binary_rate1": m.get("binary_rate1"),
                    "soft_rate1": m.get("soft_rate1"),
                    **(m.get("funnel") or {}),
                }, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("漏斗日志写入失败（不影响度量）：{}", exc)


@exclusive_writer()
def measure_deployed_rules(
    data_dir: str | Path,
    run_ids: list[str] | None = None,
    *,
    allow_transitions: bool = False,
    allow_retirement: bool = False,
    refiner: "Callable[[Chunk], str] | None" = None,
) -> RuleMetricsReport:
    """度量 stable Coord 规则并推进遥测状态；removed 派生 shadow release。

    无样本（没有带 reasoning 的 step）时不做任何状态迁移（无证据不动）。
    """
    data_dir = Path(data_dir)
    stable_version = channel_version(data_dir, "stable")
    metrics_path = rule_metrics_store_path(data_dir, stable_version)
    metrics_key = f"rule_metrics:{stable_version or 'legacy'}"
    saved_metrics = read_document(data_dir, metrics_key)
    store = (FragmentStore.from_dict(saved_metrics) if saved_metrics is not None else
             FragmentStore.load(metrics_path if metrics_path.exists() else recipes_store_path(data_dir, "stable")))
    runs_root = data_dir / "runs"
    explicit_run_ids = run_ids is not None
    selected_run_ids = run_ids
    if selected_run_ids is None:
        selected_run_ids = sorted(
            d.name for d in runs_root.iterdir() if is_valid_run_dir(d)
        ) if runs_root.exists() else []
    signature = _evidence_signature(data_dir, selected_run_ids)
    ledger_path = _evidence_ledger_path(data_dir, stable_version)
    signatures = _load_evidence_signatures(ledger_path)
    # 旧版本已有生命周期轮次但没有证据账本。缺省全量度量正是旧 CLI 的行为，
    # 因此首次升级时把当前全量快照登记为已使用，不能凭一次升级再计一轮。
    if (not ledger_path.exists() and not explicit_run_ids
            and any(recipe.rate1_rounds for recipe in store.all_recipes())):
        signatures.add(signature)
        _save_evidence_signatures(ledger_path, signatures)
    evidence_reused = signature in signatures

    # 重复证据仍返回诊断指标，但在临时副本上分析，不能改写状态、轮次或规则文本。
    analysis_store = FragmentStore.from_dict(store.to_dict()) if evidence_reused else store
    analyzer = GraphAnalyzer(analysis_store)
    if not allow_transitions:
        analyzer.stage = "shadow"
    if evidence_reused:
        analyzer.stage = "shadow"
    samples = _collect_samples(data_dir, selected_run_ids)
    report = RuleMetricsReport(samples=len(samples), evidence_reused=evidence_reused)
    if not samples:
        return report

    recipes = [r for r in analysis_store.all_recipes() if r.chunk is not None]
    pending_exposures = {}
    for recipe in recipes:
        exposed = [sample for sample in samples if recipe.chunk.chunk_id in sample.exposed_rule_ids]
        if not exposed:
            report.measured[recipe.chunk.chunk_id] = {
                "state": recipe.state, "binary_rate1": None, "soft_rate1": None,
                "rate2": None, "exposure_count": 0, "reason_code": "no_verified_exposure",
            }
            continue
        exposure_key = f"exposures:{stable_version}:{recipe.chunk.chunk_id}"
        consumed = set(read_document(data_dir, exposure_key) or [])
        fresh = [sample for sample in exposed if sample.sample_id not in consumed]
        analyzer.stage = "stable" if allow_transitions and fresh and not evidence_reused else "shadow"
        result = analyzer.analyze(recipe.coord, recipe.chunk, fresh or exposed)
        if allow_transitions and fresh and not evidence_reused:
            pending_exposures[exposure_key] = sorted(consumed | {sample.sample_id for sample in fresh})
        rr = result.report
        report.measured[recipe.chunk.chunk_id] = {
            "state": result.state,
            "binary_rate1": rr.binary_rate1,
            "soft_rate1": rr.soft_rate1,
            "rate2": rr.rate2 if rr.rate2_total else None,
            "exposure_count": len(exposed),
            "true_failure": result.true_failure,
            # 三段漏斗：定位规则卡在「没投放到 / 没命中 / 没照做」哪一环
            "funnel": {
                "sampled": rr.sampled,          # 候选步池
                "relevant": rr.total,           # 过 trigger oracle（投放覆盖）
                "keyword_hits": rr.keyword_hits,
                "similarity_hits": rr.similarity_hits,
                "activated": rr.activated,
                "rate2_correct": rr.rate2_correct,
                "rate2_total": rr.rate2_total,
                **rr.funnel(),                  # coverage / activation / adoption
            },
        }
        if result.true_failure:
            report.review_rule_ids.append(recipe.chunk.chunk_id)
        if result.state == "removed":
            report.removed_chunk_ids.append(recipe.chunk.chunk_id)
        # promoted 是**精炼中间态**（语义相关但未被激活），不是停车场。
        # 此前 fix_text_refiner 已实现却无人调用，规则进了 promoted 就永远卡在
        # 那里（实证：22 条规则全为 promoted）。这里补上精炼动作：重写 fix_text
        # 让它更容易在对应 Coord 命中，下一轮度量重新判定。
        elif (not evidence_reused and refiner is not None
              and should_refine_rate1(result.state)):
            try:
                refined = refine_for_rate1(recipe.chunk, refiner)
            except Exception as exc:  # noqa: BLE001 - 精炼失败不阻断度量
                logger.warning("规则精炼失败（跳过）{}：{}", recipe.chunk.chunk_id, exc)
                continue
            if refined.fix_text and refined.fix_text != recipe.chunk.fix_text:
                recipe.chunk = refined
                report.refined_chunk_ids.append(refined.chunk_id)

    if not evidence_reused:
        with transaction(data_dir):
            write_document(data_dir, metrics_key, store.to_dict(), export=metrics_path)
            for key, sample_ids in pending_exposures.items():
                write_document(data_dir, key, sample_ids)
            if allow_transitions:
                signatures.add(signature)
                write_document(data_dir, metrics_key + ":signatures",
                               {"signatures": sorted(signatures)}, export=ledger_path)
    _append_funnel_log(data_dir, stable_version or "legacy", report.measured)

    # Diagnostic slow feedback: low Rate₁ on policy-required rules asks the
    # content/task owner to review the binding or wording. It never removes or
    # deactivates the rule automatically.
    if report.review_rule_ids and not evidence_reused:
        review_path = data_dir / "evolver" / "policy_review_queue.jsonl"
        review_path.parent.mkdir(parents=True, exist_ok=True)
        with review_path.open("a", encoding="utf-8") as stream:
            for chunk_id in report.review_rule_ids:
                stream.write(json.dumps({
                    "chunk_id": chunk_id,
                    "stable_version": stable_version,
                    "reason": "policy_required rule has persistently low observed Rate1",
                    "metrics": report.measured[chunk_id],
                    "decision": "external_review_required",
                    "created_at": utc_now_iso(),
                }, ensure_ascii=False) + "\n")

    # 淘汰只派生新的 shadow release，stable bundle 保持字节不变。
    if (report.removed_chunk_ids and not evidence_reused
            and stable_version is not None and allow_retirement):
        release = stage_rule_retirement(data_dir, report.removed_chunk_ids, store)
        report.staged_release_version = release.version if release else None
    return report
