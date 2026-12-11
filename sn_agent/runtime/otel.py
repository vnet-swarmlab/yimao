"""轨迹层的 OpenTelemetry 导出（可选依赖，默认关闭）。

存在的理由：自研的 ``AgentStep`` / ``RunTrace`` 格式接不进任何现成分析生态——
Datadog、Langfuse、Phoenix 等一律认 OpenTelemetry 的 GenAI semantic conventions，
而自进化闭环最需要的恰恰是海量轨迹分析。

刻意**不替换**自研格式：本模块只在 ``TraceRecorder.append_step`` 落盘旁挂一路
导出，两边并存。自研格式仍是唯一事实来源（进化闭环读它），OTel 只是给外部工具
看的镜像。这样既接上生态，又不用把 replay/gate 的读取路径全部改写。

依赖策略：``opentelemetry`` 不进 ``pyproject`` 主依赖（本项目只有 16 个运行时依赖，
精简是刻意选择）。未安装或未启用时，本模块所有入口都是 no-op，零开销。
安装方式：``pip install opentelemetry-sdk opentelemetry-exporter-otlp``。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from loguru import logger

_tracer: Any | None = None
_warned = False


def _parse_epoch_ns(timestamp: str) -> int | None:
    """把 trace 里的 ISO 时间戳转成 OTel 要的纳秒 epoch。解析失败返回 None。"""
    try:
        text = timestamp.replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1_000_000_000)
    except (ValueError, TypeError, AttributeError):
        return None


def configure(
    *,
    enabled: bool = False,
    service_name: str = "sn-agent",
    endpoint: str | None = None,
) -> bool:
    """初始化导出器。返回是否真的启用了。

    ``endpoint`` 为空时只装 SDK 不配导出器，由环境变量
    （``OTEL_EXPORTER_OTLP_ENDPOINT`` 等）决定去向——这是 OTel 的惯例，
    也让运维不必改代码就能换后端。
    """
    global _tracer, _warned
    if not enabled:
        _tracer = None
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        if not _warned:
            logger.warning(
                "OTel 已启用但未安装依赖，轨迹导出跳过（不影响 run）。"
                "安装：pip install opentelemetry-sdk opentelemetry-exporter-otlp"
            )
            _warned = True
        _tracer = None
        return False

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
            )
        except ImportError:
            logger.warning("未安装 OTLP exporter，span 只留在进程内不外发")
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("sn_agent.runtime.trace")
    logger.info("OTel 轨迹导出已启用（service={}，endpoint={}）", service_name, endpoint or "环境变量")
    return True


def is_active() -> bool:
    return _tracer is not None


def shutdown() -> None:
    """刷出缓冲区里的 span。进程退出前调用，否则最后一批会丢。"""
    global _tracer
    if _tracer is None:
        return
    try:
        from opentelemetry import trace

        provider = trace.get_tracer_provider()
        if hasattr(provider, "shutdown"):
            provider.shutdown()
    except Exception:  # pragma: no cover - 关闭失败不该影响退出码
        logger.debug("OTel shutdown 失败（忽略）")
    _tracer = None


def emit_step_span(step: Any, *, run_id: str = "", task_type: str = "") -> None:
    """把一条 AgentStep 导出成一个 span。未启用时直接返回。

    属性名遵循 OpenTelemetry GenAI semantic conventions（``gen_ai.*``），
    这样 Datadog / Langfuse / Phoenix 等无需自定义映射就能识别。
    失败只记 debug 日志——遥测永远不该影响主链路。
    """
    if _tracer is None:
        return
    try:
        end_ns = _parse_epoch_ns(getattr(step, "timestamp", "") or "")
        duration_ms = getattr(step, "duration_ms", None) or 0
        start_ns = (end_ns - int(duration_ms) * 1_000_000) if end_ns else None

        attributes: dict[str, Any] = {
            "gen_ai.operation.name": getattr(step, "action", "") or "step",
            "sn_agent.step": getattr(step, "step", 0),
            "sn_agent.run_id": run_id,
        }
        if task_type:
            attributes["sn_agent.task_type"] = task_type
        if model := getattr(step, "model", None):
            attributes["gen_ai.request.model"] = model
        if segment := getattr(step, "segment_id", None):
            attributes["sn_agent.segment_id"] = segment
        if status := getattr(step, "action_status", None):
            attributes["sn_agent.action_status"] = status
        if failure := getattr(step, "failure_category", None):
            attributes["sn_agent.failure_category"] = failure
        progress = getattr(step, "objective_progress", None)
        if progress is not None:
            attributes["sn_agent.objective_progress"] = progress
        usage = getattr(step, "usage", None) or {}
        if isinstance(usage, dict):
            if (v := usage.get("prompt_tokens")) is not None:
                attributes["gen_ai.usage.input_tokens"] = v
            if (v := usage.get("completion_tokens")) is not None:
                attributes["gen_ai.usage.output_tokens"] = v

        span = _tracer.start_span(
            name=f"agent.step.{attributes['gen_ai.operation.name']}",
            attributes=attributes,
            start_time=start_ns,
        )
        # 工具调用记成 span 事件：保留调用名与状态，不复制可能很大的 detail
        for event in (getattr(step, "tool_events", None) or []):
            if not isinstance(event, dict):
                continue
            span.add_event(
                "tool_call",
                {
                    "gen_ai.tool.name": str(event.get("name", "")),
                    "sn_agent.tool.status": str(event.get("status", "")),
                },
            )
        if failure := getattr(step, "failure_category", None):
            try:
                from opentelemetry.trace import Status, StatusCode

                span.set_status(Status(StatusCode.ERROR, str(failure)))
            except ImportError:  # pragma: no cover
                pass
        span.end(end_time=end_ns)
    except Exception:  # pragma: no cover - 遥测不可影响主链路
        logger.debug("OTel span 导出失败（忽略）")
