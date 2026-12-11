"""Persistent Python interpreter tool."""

from typing import Any

from sn_agent.runtime.python_kernel import PythonKernel
from sn_agent.tools.base import Tool, tool_parameters
from sn_agent.tools.schema import BooleanSchema, IntegerSchema, StringSchema, tool_parameters_schema

_MAX_RUN_SECONDS = 3600
_DEFAULT_RUN_SECONDS = 1800


@tool_parameters(
    tool_parameters_schema(
        code=StringSchema(
            "Python source to run in the persistent interpreter. Omit or leave empty to poll a run "
            "that is still executing and to collect new output.",
            nullable=True,
        ),
        wait_ms=IntegerSchema(
            120000,
            description=(
                "How long this call waits for the code to finish before returning status=running "
                "(default 120000, max 300000). Pass a larger value for multi-minute loops so the "
                "call finishes in one turn without polling. It is only the wait for the result, "
                "never a delay between operations inside the code."
            ),
            minimum=0,
            maximum=300000,
        ),
        timeout=IntegerSchema(
            description=(
                f"Optional run limit in seconds (default {_DEFAULT_RUN_SECONDS}, max {_MAX_RUN_SECONDS}); "
                "the run is interrupted when it is exceeded."
            ),
            minimum=1,
            maximum=_MAX_RUN_SECONDS,
            nullable=True,
        ),
        interrupt=BooleanSchema(
            description="Stop the run that is executing (KeyboardInterrupt); the interpreter and its state stay.",
            nullable=True,
        ),
        reset=BooleanSchema(
            description="Discard the interpreter and start clean; variables, threads and connections are lost.",
            nullable=True,
        ),
    )
)
class PythonTool(Tool):
    """Run Python in an interpreter that keeps its state between calls."""

    _MAX_OUTPUT = 10_000

    def __init__(self, kernel: PythonKernel, *, max_output: int = _MAX_OUTPUT) -> None:
        self.kernel = kernel
        self.max_output = max_output

    @property
    def name(self) -> str:
        return "python"

    @property
    def description(self) -> str:
        return (
            "Run Python in a persistent interpreter for this session. Variables, functions, threads and open "
            "connections survive across calls and goal switches, so define a client or helper once and reuse it "
            "in later calls. Use it to automate a repeated workflow inside one call: write a function that "
            "sends an operation, reads the reply, decides, waits for completion or a busy state to clear, and "
            "continues, instead of issuing each step as a separate tool call. Sending several operations "
            "back-to-back does not wait for earlier ones to finish; the loop must do that itself. "
            "stdout and stderr are returned, plus the value of a final expression. The working directory is "
            "the task workspace, which is also on sys.path: save reusable multi-step helpers or clients as "
            ".py files so you can import or inspect them cleanly across steps, or read in-memory functions "
            "with inspect.getsource. A call returns when its code finishes or after wait_ms (default 120000, "
            "up to 300000) with status=running; pass a large wait_ms for multi-minute loops instead of "
            "polling repeatedly. If still running, poll with empty code or stop it with interrupt=true. "
            "Bound every loop and print progress checkpoints. When MCP servers are connected, call them "
            "directly from Python in loops using `mcp_tools()`, `mcp_call(tool_name, **kwargs)` "
            "(or `mcp_call(server, tool, **kwargs)`), or `mcp.<server>.<tool>(**kwargs)` to batch multi-step "
            "MCP workflows in one turn. If the interpreter is reset or "
            "the program restarts, its state is gone and must be rebuilt."
        )

    @property
    def exclusive(self) -> bool:
        return True

    @property
    def result_kind(self) -> str:
        return "process"

    async def execute(
        self, code: str | None = None, wait_ms: int = 120000, timeout: int | None = None,
        interrupt: bool | None = None, reset: bool | None = None, **kwargs: Any,
    ) -> Any:
        wait = max(0, wait_ms) / 1000
        if reset:
            return await self.kernel.reset()
        if interrupt:
            return await self.kernel.interrupt(wait=wait, max_output=self.max_output)
        if code is None or not code.strip():
            return await self.kernel.poll(wait=wait, max_output=self.max_output)
        return await self.kernel.run(
            code, wait=wait, timeout=timeout or _DEFAULT_RUN_SECONDS, max_output=self.max_output,
        )

    async def on_turn_cancelled(self) -> None:
        """The user stopped the agent: do not leave an unattended loop running."""
        await self.kernel.stop_run()

    async def aclose(self) -> None:
        await self.kernel.aclose()
