"""离线批量 judge（方案A：判分回路，设计文档 §11 / §12）。

对盘上的 run 批量判分：读 RunTrace 的 task + final_content（+末尾轨迹摘录），交给
LLMJudge 产出 verdict，并把 ``judge_verdict / judge_version`` **写回 session.json**——
下游观察链（observation_builder 的 verdicts）与 gate 打分链由此拿到真实判分，替代
「自称完成即 pass」的代理信号。

写回方式：读原 dict、只更新两个键、写回（不经 RunTrace 转换，未知字段零丢失）。
已有同版本 judge 判定的 run 默认跳过（幂等）；``final_content`` 缺失时回退用末尾轨迹。
"""

from __future__ import annotations

import json
from pathlib import Path

from sn_agent.eval.judge import EvalSample, Judge
from sn_agent.eval.outcomes import evaluation_scope
from sn_agent.eval.records import append_evaluation_record, build_evaluation_record
from sn_agent.eval.run_recovery import recover_run_meta
from sn_agent.runtime.trace import TraceRecorder

_TAIL_STEPS = 3
_TAIL_CHARS = 1200


def _tail_trajectory(recorder: TraceRecorder) -> str:
    """末尾 N 步轨迹摘录（action + 环境响应截断），judge 的补充证据。"""
    steps = recorder.read_steps()[-_TAIL_STEPS:]
    parts = [
        f"[step {s.step}] action: {s.action[:200]}\nenv: {s.environment_response[:200]}"
        for s in steps
    ]
    return "\n".join(parts)[:_TAIL_CHARS]


async def judge_runs(
    run_ids: list[str],
    data_dir: str | Path,
    judge: Judge,
    *,
    force: bool = False,
    skip_error_verdicts: bool = False,
    evaluator: str = "llm_judge",
    include_progress: bool = False,
) -> dict[str, str]:
    """Write scoped assessments; return completion verdicts by default.

    Progress results live in progress_* fields, never judge_*. Callers displaying
    fitness may opt into include_progress; completion consumers must not do so.

    ``force=False`` 时跳过已有同版本判定的 run（幂等，避免重复花钱）。
    ``skip_error_verdicts=True`` 时 verdict=error（如无客观信号）不写回——自动
    判分路径用：宁缺毋滥，留给之后更强的 judge 补判。
    """
    data_dir = Path(data_dir)
    verdicts: dict[str, str] = {}
    scope = evaluation_scope(judge.version, scope=judge.scope)
    verdict_key = "progress_verdict" if scope == "progress" else "judge_verdict"
    version_key = "progress_version" if scope == "progress" else "judge_version"
    for run_id in run_ids:
        run_dir = data_dir / "runs" / run_id
        recorder = TraceRecorder(run_dir)
        # 中断 run 的 session.json 是残桩（无 task）→ 先修复，否则 judge 拿空 task 判无意义
        run = recover_run_meta(run_dir, data_dir)
        if run is None:
            continue
        existing = getattr(run, verdict_key, None)
        if not force and existing and getattr(run, version_key, None) == judge.version:
            if scope == "completion" or include_progress:
                verdicts[run_id] = existing
            continue

        candidate = (run.final_content or "").strip() or _tail_trajectory(recorder)
        if not candidate:
            continue  # 无任何可判内容
        verdict = await judge.evaluate(EvalSample(
            task_id=run_id,
            task=run.task,
            candidate=candidate,
            task_type=run.task_type or "general",
            run_dir=run_dir,
        ))
        if skip_error_verdicts and verdict.verdict == "error":
            continue
        # Preserve unknown fields and any independent completion assessment.
        raw = json.loads(recorder.session_path.read_text(encoding="utf-8"))
        raw[verdict_key] = verdict.verdict
        raw[version_key] = verdict.judge_version
        if scope == "progress":
            raw["progress_score"] = verdict.score
            raw["progress_metrics"] = verdict.metrics
            if evaluation_scope(raw.get("judge_version"), scope=raw.get("judge_scope")) == "progress":
                for key in ("judge_verdict", "judge_version", "judge_scope"):
                    raw.pop(key, None)
        else:
            raw["judge_scope"] = scope
        recorder.write_session_meta(raw)
        append_evaluation_record(
            run_dir,
            build_evaluation_record(
                run_id=run_id,
                task=run.task,
                task_type=run.task_type or "general",
                stop_reason=run.status,
                error=run.error,
                verdict=verdict.verdict,
                score=verdict.score,
                evaluator=evaluator,
                evaluator_version=verdict.judge_version,
                evidence=[verdict.rationale] if verdict.rationale else [],
                scope=scope,
            ),
        )
        if scope == "completion" or include_progress:
            verdicts[run_id] = verdict.verdict
    return verdicts


def auto_judge_run(run_id: str, data_dir: str | Path, config) -> str | None:
    """run 收尾自动客观判分（零 LLM）：给每个 run 一个 fitness 信号。

    用 ProgressJudge 的客观进度提取器判 fitness 并写回独立的 progress_* 字段；
    无客观信号（verdict=error）不写——宁缺毋滥，留给离线 judge-runs 补判。
    不改变完成判定：异常记日志，不打断主流程。
    同步阻塞（内部 asyncio.run）；async 上下文的调用方须放 to_thread。
    """
    try:
        import asyncio

        from sn_agent.eval.judge import ProgressJudge

        jc = config.evolution.judge
        judge = ProgressJudge(
            None, "",  # 零 LLM：process_llm=False 下内层 LLMJudge 永不被调用
            extractors=jc.extractors,
            pass_threshold=jc.pass_threshold,
            process_llm=False,
            reference=jc.progress_reference,
            primary_by_task=jc.primary_by_task, reference_by_task=jc.reference_by_task,
        )
        # Refresh per turn; fitness and completion now have independent fields.
        verdicts = asyncio.run(judge_runs(
            [run_id], data_dir, judge, force=True, include_progress=True,
            skip_error_verdicts=True, evaluator="progress_objective",
        ))
    except Exception as exc:
        from loguru import logger
        logger.warning("自动客观判分失败（run {}，不影响 run）：{}", run_id, exc)
        return None
    verdict = verdicts.get(run_id)
    return f"进度评测：{verdict}（不代表任务完成）" if verdict else None
