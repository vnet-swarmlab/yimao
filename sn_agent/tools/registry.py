"""Tool registry for dynamic tool management."""

import inspect
import logging
from typing import Any

from sn_agent.tools.base import Tool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    Registry for agent tools.

    Allows dynamic registration and execution of tools.
    """

    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._cached_definitions: list[dict[str, Any]] | None = None
        self._hide_mcp_from_definitions: bool = False
        from sn_agent.runtime.external_task_state import ExternalTaskTracker
        from sn_agent.runtime.runtime_fact_state import RuntimeFactStore

        self.external_tasks = ExternalTaskTracker()
        self.runtime_facts = RuntimeFactStore()

    @property
    def mcp_code_mode(self) -> bool:
        """Whether MCP tools are folded out of top-level LLM tool schemas (called via Python bridge)."""
        return self._hide_mcp_from_definitions

    def set_mcp_code_mode(self, enabled: bool) -> None:
        """Toggle hiding mcp_* tools from top-level LLM tool definitions."""
        flag = bool(enabled)
        if self._hide_mcp_from_definitions != flag:
            self._hide_mcp_from_definitions = flag
            self._cached_definitions = None

    def register(self, tool: Tool) -> None:
        """Register a tool."""
        self._tools[tool.name] = tool
        self._cached_definitions = None

    def unregister(self, name: str) -> None:
        """Unregister a tool by name."""
        self._tools.pop(name, None)
        self._cached_definitions = None

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def has(self, name: str) -> bool:
        """Check if a tool is registered."""
        return name in self._tools

    @staticmethod
    def _schema_name(schema: dict[str, Any]) -> str:
        """Extract a normalized tool name from either OpenAI or flat schemas."""
        fn = schema.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
            if isinstance(name, str):
                return name
        name = schema.get("name")
        return name if isinstance(name, str) else ""

    def get_definitions(self) -> list[dict[str, Any]]:
        """Get tool definitions with stable ordering for cache-friendly prompts.

        Built-in tools are sorted first as a stable prefix, then MCP tools are
        sorted and appended.  The result is cached until the next
        register/unregister call.
        """
        if self._cached_definitions is not None:
            return self._cached_definitions

        definitions = [tool.to_schema() for tool in self._tools.values()]
        builtins: list[dict[str, Any]] = []
        mcp_tools: list[dict[str, Any]] = []
        for schema in definitions:
            name = self._schema_name(schema)
            if name.startswith("mcp_"):
                mcp_tools.append(schema)
            else:
                builtins.append(schema)

        builtins.sort(key=self._schema_name)
        mcp_tools.sort(key=self._schema_name)
        if self._hide_mcp_from_definitions:
            self._cached_definitions = builtins
        else:
            self._cached_definitions = builtins + mcp_tools
        return self._cached_definitions

    def prepare_call(
        self,
        name: str,
        params: dict[str, Any],
    ) -> tuple[Tool | None, dict[str, Any], str | None]:
        """Resolve, cast, and validate one tool call."""
        # Guard against invalid parameter types (e.g., list instead of dict)
        if not isinstance(params, dict) and name in ('write_file', 'read_file'):
            return None, params, (
                f"Error: Tool '{name}' parameters must be a JSON object, got {type(params).__name__}. "
                "Use named parameters: tool_name(param1=\"value1\", param2=\"value2\")"
            )

        tool = self._tools.get(name)
        if not tool:
            return None, params, (
                f"Error: Tool '{name}' not found. Available: {', '.join(self.tool_names)}"
            )

        try:
            cast_params = tool.cast_params(params)
            errors = tool.validate_params(cast_params)
        except Exception as exc:
            logger.debug("tool '%s' parameter preparation failed", name, exc_info=True)
            return tool, params, f"Error: Invalid parameters for tool '{name}': {exc}"
        if errors:
            return tool, cast_params, (
                f"Error: Invalid parameters for tool '{name}': " + "; ".join(errors)
            )
        return tool, cast_params, None

    def has_trusted_observer(self) -> bool:
        """是否存在能单独判定任务终局的适配器工具。

        没有任何适配器时，要求「适配器报告的终局证据」的严格完成契约在数学上
        无法满足，只能耗尽预算——完成契约据此降级。
        """
        return any(
            getattr(tool, "trusted_observer", False) for tool in self._tools.values()
        )

    def read_only_tools(self) -> set[str]:
        """自声明只读的工具名集合（每次现取，含运行时注册的工具）。"""
        return {
            name for name, tool in self._tools.items()
            if getattr(tool, "read_only", False)
        }

    def interactive_session_tools(self) -> set[str]:
        """自声明「每次调用续写同一段活会话」的工具名集合。

        每次现取而非缓存：``define_tool`` 可在 run 中途注册会话工具，快照会漏掉它。
        """
        return {
            name for name, tool in self._tools.items()
            if getattr(tool, "interactive_session", False)
        }

    def normalized_arguments(self, name: str, params: dict[str, Any]) -> dict[str, Any]:
        """只做规范化、不做校验的单一入口。

        门禁（承诺匹配、策略闸）与执行器必须比对**同一个**规范化对象，否则
        「双重编码的 JSON」「字符串化的数字」这类可修复的写法会先被门禁拒掉，
        而 prepare_call 里的修复能力永远轮不到生效。

        尽力而为：工具不存在、参数非法或规范化抛错时原样返回，错误语义完全交给
        ``prepare_call``，本方法不制造新的失败。
        """
        if not isinstance(params, dict):
            return params
        try:
            _, cast_params, prep_error = self.prepare_call(name, params)
        except Exception:
            return params
        if prep_error is not None or not isinstance(cast_params, dict):
            return params
        return cast_params

    async def execute(self, name: str, params: dict[str, Any]) -> Any:
        """Execute a tool by name with given parameters."""
        hint = "\n\n[Analyze the error above and try a different approach.]"
        tool, params, error = self.prepare_call(name, params)
        if error:
            return error + hint

        try:
            assert tool is not None  # guarded by prepare_call()
            result = await tool.execute(**params)
            self.external_tasks.observe(result)
            self.runtime_facts.observe(result, source_tool=name)
            if isinstance(result, str) and result.startswith("Error"):
                return result + hint
            return result
        except Exception as e:
            return f"Error executing {name}: {str(e)}" + hint

    async def stop_running_work(self) -> None:
        """Tell tools that keep work running after a call returns that the turn was cancelled."""
        for tool in list(self._tools.values()):
            handler = getattr(tool, "on_turn_cancelled", None)
            if not callable(handler):
                continue
            try:
                result = handler()
                if inspect.isawaitable(result):
                    await result
            except Exception:
                logger.debug("tool '%s' cancel handler error", tool.name, exc_info=True)

    async def aclose(self) -> None:
        """Close stateful tools without requiring runtime knowledge of their type."""
        tools, self._tools = list(self._tools.values()), {}
        self._cached_definitions = None
        for tool in tools:
            closer = getattr(tool, "aclose", None) or getattr(tool, "close", None)
            if not callable(closer):
                continue
            try:
                result = closer()
                if inspect.isawaitable(result):
                    await result
            except Exception:
                logger.debug("tool '%s' cleanup error", tool.name, exc_info=True)

    @property
    def tool_names(self) -> list[str]:
        """Get list of registered tool names."""
        return list(self._tools.keys())

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
