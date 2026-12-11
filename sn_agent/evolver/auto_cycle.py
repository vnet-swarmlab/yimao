"""Run-end candidate generation and diagnostic maintenance.

Automatic work only stages shadow drafts. Stable promotion requires an explicit
release operation; evaluator absence is never recorded as human authorization.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import threading
import time
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from sn_agent.evolver.cycle import _load_pending_cycle, run_evolution_cycle
from sn_agent.evolver.state import EvolverState, discover_new_runs


class AutoCycleCancelled(BaseException):
    """Cooperative cancellation for auto-cycle work running in a worker thread."""


class _LLMContentGenerator:
    """Reuse one event loop and HTTP client for every candidate in a cycle."""

    def __init__(self, config: Any, cancel_event: threading.Event | None) -> None:
        from sn_agent.evolver.llm_backends import llm_generate_patch_content
        from sn_agent.runtime.providers.factory import make_evolver_provider

        self._provider, self._model = make_evolver_provider(config)
        self._generate_content = llm_generate_patch_content
        self._cancel_event = cancel_event
        self._runner = asyncio.Runner()
        from sn_agent.evolver.llm_backends import _PATCH_SYSTEM
        self.cache_version = hashlib.sha256(f"{type(self._provider).__name__}:{self._model}:{_PATCH_SYSTEM}".encode()).hexdigest()
        cfg = config.evolution.auto_cycle
        self.max_calls = getattr(cfg, "max_generation_calls", 8)
        self._deadline = time.monotonic() + getattr(cfg, "max_generation_seconds", 180)

    async def _generate(self, attribution, evidence: str) -> str:
        task = asyncio.create_task(
            self._generate_content(
                self._provider,
                self._model,
                attribution,
                evidence,
            )
        )
        if self._cancel_event is None:
            return await task
        while not task.done():
            if self._cancel_event.is_set():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                raise AutoCycleCancelled()
            await asyncio.sleep(0.1)
        return await task

    def __call__(self, attribution, evidence=""):
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise AutoCycleCancelled()
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Generation time budget exhausted")
        return self._runner.run(asyncio.wait_for(self._generate(attribution, evidence), remaining))

    def close(self) -> None:
        async def _close_provider() -> None:
            client = getattr(self._provider, "_client", None)
            close = getattr(client, "close", None) or getattr(client, "aclose", None)
            if callable(close):
                result = close()
                if inspect.isawaitable(result):
                    await result

        try:
            self._runner.run(_close_provider())
        except Exception as exc:
            logger.debug("关闭自动进化 LLM provider 失败：{}", exc)
        finally:
            self._runner.close()


def _make_llm_content_fn(
    config: Any,
    cancel_event: threading.Event | None = None,
) -> Callable:
    return _LLMContentGenerator(config, cancel_event)


def auto_cycle_if_due(
    data_dir: str | Path,
    config: Any,
    content_fn: Callable | None = None,
    cancel_event: threading.Event | None = None,
    gate_fn: Callable | None = None,
) -> str | None:
    """新 run 凑满阈值则跑一次自动进化，返回给终端的一行摘要；未触发/失败返回 None。

    ``content_fn`` 仅测试注入用；缺省用 LLM 生成补丁内容。
    """
    evolution_cfg = getattr(config, "evolution", None)
    if evolution_cfg is None or not getattr(evolution_cfg, "enable", True):
        return None
    cfg = getattr(evolution_cfg, "auto_cycle", None)
    if cfg is None or not cfg.enable:
        return None
    data_dir = Path(data_dir)
    from sn_agent.evolver.governance import refresh_policy

    refresh_policy(data_dir)
    new_runs = discover_new_runs(data_dir, EvolverState.load(data_dir))
    if len(new_runs) < cfg.min_new_runs and _load_pending_cycle(data_dir) is None:
        # 资产维护独立于「这次是否进化」：新 run 不够时也要度量/淘汰，否则
        # 规则只进不出（实证：度量停在 0.1.85 而 stable 已 0.1.152，落后 67 版）。
        note = _auto_rule_maintenance(data_dir, config)
        return f"规则维护{note}" if note else None
    if cancel_event is not None and cancel_event.is_set():
        raise AutoCycleCancelled()
    generated_content_fn = (
        _make_llm_content_fn(config, cancel_event)
        if content_fn is None
        else None
    )
    try:
        result = run_evolution_cycle(
            data_dir,
            run_ids=new_runs,
            content_fn=content_fn or generated_content_fn,
            workspace=config.agents.defaults.workspace,
            gate_fn=gate_fn,
            stateful_task_types=tuple(getattr(config.evolution, "stateful_task_types", ["interactive_env"])),
        )
    except AutoCycleCancelled:
        raise
    except Exception as exc:
        logger.warning("自动进化循环失败（不影响 run）：{}", exc)
        # 进化失败（如撞配额上限）恰恰最需要维护腾空间，不能一起跳过
        note = _auto_rule_maintenance(data_dir, config)
        return f"进化失败但已执行规则维护{note}" if note else None
    finally:
        if generated_content_fn is not None:
            generated_content_fn.close()
    maintenance = _auto_rule_maintenance(data_dir, config)
    plateau = _stagnation_note(data_dir, config)
    deployed = result.deployed
    if not deployed:
        return (f"自动进化：消费 {len(new_runs)} 个 run，弱点 {len(result.weaknesses)}，"
                f"无候选部署；暂存 {len(result.staged)} 个 shadow 候选{maintenance}{plateau}")
    names = ", ".join(o.candidate.candidate_id[:40] for o in deployed)
    return (
        f"自动进化：消费 {len(new_runs)} 个 run，部署 {len(deployed)} 个候选（{names}），"
        f"回归哨兵监控中{maintenance}{plateau}"
    )


def _stagnation_note(data_dir: Path, config: Any = None) -> str:
    """平台期播报：连续多次部署没推进最好成绩就说出来，否则没人会发现。

    放在进化循环收尾而非 run 收尾——平台期是「部署级」现象，按 run 播报会刷屏。
    失败不影响进化结果（与哨兵同纪律）。
    """
    sentinel_cfg = getattr(getattr(config, "evolution", None), "sentinel", None)
    if sentinel_cfg is not None and not sentinel_cfg.enable:
        return ""
    kwargs: dict[str, Any] = {}
    if sentinel_cfg is not None:
        kwargs = {
            "min_deploys": sentinel_cfg.stagnation_min_deploys,
            "min_runs_per_version": sentinel_cfg.stagnation_min_runs_per_version,
            "epsilon": sentinel_cfg.stagnation_epsilon,
        }
    try:
        from sn_agent.evolver.sentinel import check_stagnation

        signal = check_stagnation(data_dir, **kwargs)
    except Exception as exc:
        logger.warning("平台期检测失败（不影响进化）：{}", exc)
        return ""
    if not signal:
        return ""
    if signal["saturated"]:
        # 触顶与平台期的处方相反：前者要换更难的考卷，后者才是调搜索策略
        return (
            f"；⚠ 指标触顶：success_rate 已达 {signal['best_success_rate']:.2f}"
            f"（自 {signal['best_version']} 起 {signal['deploys_since_gain']} 次部署），"
            "考卷已无区分度，继续进化无法被度量——需要更难的任务集"
        )
    return (
        f"；⚠ 平台期：最近 {signal['deploys_since_gain']} 次部署未推进最好成绩"
        f"（{signal['best_success_rate']:.2f} @ {signal['best_version']}），"
        "当前搜索方向可能已榨干，建议换弱点来源或放宽候选生成"
    )


def _make_refiner(config: Any):
    """构造 fix_text 精炼器（LLM 改写，语义不变）；config 缺失或构造失败则返回 None。

    返回 None 时 measure_deployed_rules 跳过精炼、只做度量——保持「维护不可炸 run」。
    """
    if config is None:
        return None
    try:
        import asyncio

        from sn_agent.evolver.llm_backends import llm_refine_fix_text
        from sn_agent.runtime.providers.factory import make_evolver_provider

        provider, model = make_evolver_provider(config)
    except Exception as exc:  # noqa: BLE001 - 无可用 provider 时静默降级
        logger.debug("精炼器不可用（跳过精炼）：{}", exc)
        return None
    return lambda chunk: asyncio.run(llm_refine_fix_text(provider, model, chunk))


def _auto_rule_maintenance(data_dir: Path, config: Any = None) -> str:
    """Collect exposure/Rate1 diagnostics without rewriting or promoting rules."""
    try:
        from sn_agent.evolver.rule_metrics import measure_deployed_rules

        report = measure_deployed_rules(data_dir, allow_transitions=False, allow_retirement=False)
        notes = []
        if report.refined_chunk_ids:
            notes.append(f"精炼 {len(report.refined_chunk_ids)} 条低激活规则")
        if report.staged_release_version:
            notes.append(f"暂存规则淘汰候选 {len(report.removed_chunk_ids)} 条，等待评测晋级")
        return ("；已" + "、".join(notes)) if notes else ""
    except Exception as exc:
        logger.warning("规则维护收尾失败（不影响 run）：{}", exc)
        return ""
