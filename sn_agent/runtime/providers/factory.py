"""Provider 工厂：根据配置创建 LLM provider（仅保留 anthropic 与 openai_compat 两个后端）。"""

from __future__ import annotations

from typing import Any

from loguru import logger

from sn_agent.runtime.providers.base import GenerationSettings, LLMProvider


def make_provider(
    config: Any,
    *,
    request_timeout_seconds: float = 180.0,
) -> LLMProvider:
    """从配置创建 LLM provider。"""
    from sn_agent.runtime.providers.registry import find_by_name

    model = config.effective_model()
    provider_name = config.get_provider_name(model)
    p = config.get_provider(model)
    spec = find_by_name(provider_name) if provider_name else None
    backend = spec.backend if spec else "openai_compat"

    if backend == "openai_compat" and not model.startswith("bedrock/"):
        needs_key = not (p and p.api_key)
        exempt = spec and (spec.is_oauth or spec.is_local or spec.is_direct)
        if needs_key and not exempt:
            raise ValueError(f"No API key configured for provider '{provider_name}'.")

    if backend == "anthropic":
        from sn_agent.runtime.providers.anthropic_provider import AnthropicProvider

        provider: LLMProvider = AnthropicProvider(
            api_key=p.api_key if p else None,
            api_base=config.get_api_base(model),
            default_model=model,
            extra_headers=p.extra_headers if p else None,
            request_timeout_seconds=request_timeout_seconds,
        )
    else:
        from sn_agent.runtime.providers.openai_compat_provider import OpenAICompatProvider

        provider = OpenAICompatProvider(
            api_key=p.api_key if p else None,
            api_base=config.get_api_base(model),
            default_model=model,
            extra_headers=p.extra_headers if p else None,
            extra_body=p.extra_body if p else None,
            spec=spec,
            request_timeout_seconds=request_timeout_seconds,
        )

    provider.model_capabilities = {
        name: value.model_dump() for name, value in getattr(p, "model_capabilities", {}).items()
    }
    defaults = config.agents.defaults
    provider.generation = GenerationSettings(
        temperature=defaults.temperature,
        max_tokens=defaults.max_tokens,
        reasoning_effort=defaults.reasoning_effort,
    )
    return provider


def goal_model_config(config: Any) -> Any:
    """Project Goal overrides onto a private config; never mutate Action settings."""
    goal = config.agents.goal.llm
    if not any(value is not None for value in goal.model_dump().values()):
        return config
    cfg = config.model_copy(deep=True)
    goal = cfg.agents.goal.llm
    if goal.model is not None:
        cfg.agents.defaults.model = goal.model
        # An independent model must not inherit Action's forced provider.
        cfg.agents.defaults.provider = goal.provider or "auto"
    elif goal.provider is not None:
        cfg.agents.defaults.provider = goal.provider
    transport = {key: value for key, value in {
        "api_key": goal.api_key, "api_base": goal.api_base, "extra_headers": goal.extra_headers,
        "extra_body": goal.extra_body,
    }.items() if value is not None}
    if transport:
        provider = cfg.get_provider(cfg.effective_model())
        if provider is None:
            raise ValueError("Goal LLM endpoint overrides require a valid provider in agents.goal.llm.provider")
        for key, value in transport.items():
            setattr(provider, key, value)
    return cfg


def make_evolver_provider(config: Any) -> tuple[LLMProvider, str]:
    """进化闭环专用 provider（judge/补丁生成/校准/replay 步进）。

    未配置 evolution.llm.model 时与主模型完全一致；配置后深拷贝 config
    覆盖 model/provider 再走 make_provider，路由逻辑零重复且不污染原 config
    ——任务执行内核不受任何影响。
    """
    ev = config.evolution.llm
    if ev.model is None:
        provider, model = make_provider(config), config.agents.defaults.model
    else:
        cfg = config.model_copy(deep=True)
        cfg.agents.defaults.model = ev.model
        cfg.agents.defaults.provider = ev.provider
        provider, model = make_provider(cfg), cfg.agents.defaults.model
    _apply_evolver_timeout(provider)
    return provider, model


# 进化侧单次请求超时：SDK 默认 600s，一次挂起就足以拖死整条进化链
# （实测：replay gate 挂在一个连接上 54 分钟、0 候选部署）。进化是旁路，
# 宁可快失败重试，也不能阻塞。
_EVOLVER_REQUEST_TIMEOUT_SECONDS = 90.0


def apply_short_request_timeout(provider: Any) -> None:
    """给 provider 的底层 client 设较短请求超时；不支持则静默跳过。

    用于**所有进化旁路**：replay gate 的单步决策，以及 L2 gate 的真跑
    （``run_task(evaluation_mode=True)``）。正常任务执行不该用它。
    """
    client = getattr(provider, "_client", None)
    if client is None:
        return
    try:
        provider._client = client.with_options(
            timeout=_EVOLVER_REQUEST_TIMEOUT_SECONDS
        )
    except Exception as exc:  # noqa: BLE001 - 超时是加固项，设不上不影响功能
        logger.debug("provider 短超时设置失败（沿用默认）：{}", exc)


# 兼容旧调用名
_apply_evolver_timeout = apply_short_request_timeout
