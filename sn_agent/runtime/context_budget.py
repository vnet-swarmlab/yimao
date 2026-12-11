"""Shared input limits and read-only counting of the provider view."""

from copy import deepcopy

from sn_agent.utils.helpers import estimate_prompt_tokens, estimate_prompt_tokens_chain


def estimate_context_tokens(provider, model, messages, tools=None):
    from sn_agent.runtime.providers.openai_compat_provider import OpenAICompatProvider

    # Use the existing serializer only when even thinking requests use Chat
    # Completions. Unknown/native Responses routes keep conservative counting.
    if isinstance(provider, OpenAICompatProvider):
        try:
            if not provider._should_use_responses_api(model, "high"):
                view = provider._sanitize_messages(provider._sanitize_empty_content(deepcopy(messages)))
                count = estimate_prompt_tokens(view, tools)
                if count > 0 or not messages:
                    return count, "chat_completions_view:tiktoken_estimate"
        except (AttributeError, TypeError, ValueError):
            pass
    count, source = estimate_prompt_tokens_chain(provider, model, messages, tools)
    return count, "conservative:" + source


def hard_input_budget(window, output_reserve, *caps, settings=None, recovery_discount=0.0):
    if getattr(settings, "budget_mode", "fixed") == "window":
        return window_budget_plan(window, output_reserve, *caps, settings=settings,
                                  recovery_discount=recovery_discount)["hard_input_limit"]
    margin = max(getattr(settings, "provider_margin_min_tokens", 1024),
                 int(window * getattr(settings, "provider_margin_ratio", .02)))
    effective = int(window * getattr(settings, "effective_window_ratio", .95))
    limits = [effective, window - output_reserve - margin]
    limits.extend(cap for cap in (*caps, getattr(settings, "configured_input_cap", None))
                  if isinstance(cap, int) and cap > 0)
    return max(256, int(min(limits) * max(.5, 1 - recovery_discount)))


def window_budget_plan(window, output_reserve, *caps, settings=None, recovery=False, recovery_discount=None):
    """One total-window budget; allocation ceilings never trigger compression."""
    margin = max(getattr(settings, "provider_margin_min_tokens", 1024),
                 int(window * getattr(settings, "provider_margin_ratio", .02)))
    limits = {"window_minus_output_and_margin": window - output_reserve - margin}
    limits.update({("request_input_cap" if i == 0 else f"input_cap_{i}"): cap for i, cap in enumerate(caps)
                   if isinstance(cap, int) and cap > 0})
    configured = getattr(settings, "configured_input_cap", None)
    if configured is not None and configured > 0:
        limits["engine_input_cap"] = configured
    discount = getattr(settings, "retry_limit_discount", .05) if recovery else 0
    if recovery_discount is not None:
        discount = recovery_discount
    hard = max(0, int(min(limits.values()) * max(.5, 1 - discount)))
    return {"mode": "window", "window_tokens": window, "output_reserve_tokens": output_reserve,
            "safety_margin_tokens": margin, "hard_input_limit": hard,
            "trigger_tokens": hard, "target_tokens": int(hard * .85),
            "recent_tail_tokens": int(hard * .60), "summary_tokens": int(hard * .20),
            "evidence_tokens": int(hard * .15), "input_limit_sources": limits,
            "recovery_discount": discount}
