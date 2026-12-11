"""Charge Goal calls, including background observation, to the v2 session budget."""

from sn_agent.runtime.goal.startup_memory_context import strip_query_messages
from sn_agent.runtime.llm_usage_monitor import usage_category


class MeteredGoalProvider:
    def __init__(self, provider, driver):
        self.provider, self.driver = provider, driver

    async def _call(self, method, messages, **kwargs):
        self.driver._check_budget()
        # Strip mem_query receipt bodies; keep the startup memory block initial planning attached.
        messages = strip_query_messages(messages)
        with usage_category("goal"):
            response = await method(messages, **kwargs)
        self.driver._consume_usage(getattr(response, "usage", {}) or {})
        return response

    async def chat_stream_with_retry(self, messages, **kwargs):
        return await self._call(self.provider.chat_stream_with_retry, messages, **kwargs)

    async def chat_with_retry(self, messages, **kwargs):
        return await self._call(self.provider.chat_with_retry, messages, **kwargs)

    async def aclose(self):
        await self.provider.aclose()
