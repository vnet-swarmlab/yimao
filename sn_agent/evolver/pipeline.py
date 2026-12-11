"""进化管道编排（循环④的运行入口，设计文档 §2.2 / §7）。

串联 观察构建 → 弱点挖掘 → 归因 → 候选补丁生成，把候选写到
``<data_dir>/evolver/candidates.jsonl`` 并返回摘要。

诚实边界（不造假）：validation gate 需要真实重跑任务的 score_fn，本入口**不自动跑 gate、
不部署**。它只产出候选 + 一个**待发布**版本记录（compose_release，未 deploy）。补丁**内容**
由注入的 ``content_fn`` 产出（有 provider 时接 llm_backends），缺省用结构化占位。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from sn_agent.eval.run_recovery import recover_run_meta
from sn_agent.evolver.attribution_engine import Attribution, attribute
from sn_agent.evolver.control_store import exclusive_writer
from sn_agent.evolver.evidence import build_evidence_map
from sn_agent.evolver.observation_builder import build_batch_from_runs
from sn_agent.evolver.patch_generator import PatchCandidate, generate
from sn_agent.evolver.version_manager import VersionManager
from sn_agent.evolver.weakness_miner import (
    DEFAULT_FAILURE_THRESHOLD,
    DEFAULT_MIN_SAMPLES,
    mine,
)


def candidates_path(data_dir: str | Path) -> Path:
    """候选补丁落盘路径。"""
    return Path(data_dir) / "evolver" / "candidates.jsonl"


def _write_candidates(path: Path, candidates: list[PatchCandidate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(c), ensure_ascii=False) for c in candidates]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


@exclusive_writer(1)
def run_evolution(
    run_ids: list[str] | None,
    data_dir: str | Path,
    *,
    content_fn: Callable[[Attribution, str], str] | None = None,
    verdicts: dict[str, str] | None = None,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    failure_threshold: float = DEFAULT_FAILURE_THRESHOLD,
    base_version: str = "0.1.0",
    on_generated: Callable[[dict], None] | None = None,
    stateful_task_types: tuple[str, ...] = ("interactive_env",),
) -> dict:
    """跑一遍进化管道，产出候选补丁与待发布版本记录。返回摘要 dict。

    增量与幂等（方案D）：``run_ids=None`` 时自动消费**自上次进化以来的新 runs**（游标
    存 ``evolver/state.json``）；已生成过的候选（同弱点同内容）去重跳过。
    ``content_fn(attribution, evidence)``：第二参为该弱点的失败轨迹证据包（方案A）。
    """
    from sn_agent.evolver.state import EvolverState, discover_new_runs

    data_dir = Path(data_dir)
    state = EvolverState.load(data_dir)
    if run_ids is None:
        run_ids = discover_new_runs(data_dir, state)
    from sn_agent.evolver.control_store import candidate_record
    from sn_agent.evolver.exam_set import build_exam_set, training_run_ids

    build_exam_set(data_dir, train_size=12, frozen_size=6, refresh=True,
                   stateful_task_types=stateful_task_types)
    run_ids = training_run_ids(data_dir, run_ids)
    run_dirs = [data_dir / "runs" / rid for rid in run_ids]

    # 中断/未终结 run 的元信息修复：回填 task/task_type、finalize status。否则弱点归到
    # "general" → skill 部署错坐标。通用、幂等（已完整的 run 不动）。
    for run_dir in run_dirs:
        recover_run_meta(run_dir, data_dir)

    batch = build_batch_from_runs(run_dirs, verdicts=verdicts)
    weaknesses = mine(batch, min_samples=min_samples, failure_threshold=failure_threshold)
    from sn_agent.evolver.weakness_miner import mine_successes
    # 正向经验（进化②）：从高效成功轨迹提炼可复用套路，与弱点同管线产出候选。
    # 此前进化只从失败学习，pass 的 run 对进化零贡献。
    weaknesses += mine_successes(batch)
    attributions = attribute(weaknesses)
    evidence_map = build_evidence_map(weaknesses, data_dir)
    failures: list[dict] = []
    generate_content = content_fn
    cache_version = getattr(content_fn, "cache_version", None)
    generation_calls = 0
    if content_fn is not None and cache_version:
        from sn_agent.evolver.control_store import read_document, write_document
        def generate_content(attr, evidence):
            nonlocal generation_calls
            identity = json.dumps([cache_version, asdict(attr), evidence], ensure_ascii=False, sort_keys=True)
            key = "generation_cache:" + hashlib.sha256(identity.encode()).hexdigest()
            cached = read_document(data_dir, key)
            if cached:
                return cached["content"]
            if generation_calls >= getattr(content_fn, "max_calls", 8):
                raise RuntimeError("Generation call budget exhausted; retry remaining jobs")
            generation_calls += 1
            content = content_fn(attr, evidence)
            if content and content.strip():
                write_document(data_dir, key, {"content": content, "generator_version": cache_version})
            return content
    candidates = generate(attributions, content_fn=generate_content, evidence_map=evidence_map,
                          failures=failures)
    for failure in failures:
        candidate_record(data_dir, "generation:" + failure["weakness_id"],
                         {**failure, "stage": "generation_failed", "run_ids": run_ids})

    # 候选去重（方案D）：同弱点同内容不重复产出
    fresh = [
        c for c in candidates
        if not state.is_duplicate_candidate(c.source_weakness_id, c.content)
    ]
    deduped = len(candidates) - len(fresh)
    candidates = fresh
    state.mark_candidates([
        state.candidate_key(c.source_weakness_id, c.content) for c in candidates
    ])
    # 记录消费时步数：续跑增长的 run 会被 discover_new_runs 重新入选（方案D游标）
    state.mark_processed(
        [] if failures else list(run_ids),
        steps={o.task_id: o.n_steps for o in batch.observations},
    )
    out_path = candidates_path(data_dir)
    _write_candidates(out_path, candidates)
    for candidate in candidates:
        key = state.candidate_key(candidate.source_weakness_id, candidate.content)
        candidate_record(data_dir, key, {"stage": "generated", "candidate": asdict(candidate), "run_ids": run_ids})

    # 待发布版本记录（未过 gate、未部署）：给出若这批候选全部通过将组成的版本号
    vm = VersionManager(initial_version=base_version)
    proposed = vm.compose_release([c.candidate_id for c in candidates]) if candidates else None

    summary = {
        "candidates_path": str(out_path),
        "run_ids": list(run_ids),
        "deduped_candidates": deduped,
        "generation_failures": failures,
        "generation_calls": generation_calls,
        "observations": len(batch.observations),
        "weaknesses": [asdict(w) for w in weaknesses],
        "attributions": [asdict(a) for a in attributions],
        "candidates": [asdict(c) for c in candidates],
        "proposed_release": (
            {"version": proposed.version, "base_version": proposed.base_version,
             "candidate_ids": proposed.candidate_ids, "deployed": False}
            if proposed else None
        ),
    }

    from sn_agent.evolver.control_store import transaction
    with transaction(data_dir):
        if on_generated is not None:
            on_generated(summary)
        state.save(data_dir)
    return summary
