"""自定义工具：让 agent 运行时写 Python 定义一个原生可调用工具（内核自扩展）。

内核自造工具（用户需求，安全层面按要求暂不设防——直接 exec agent 代码）：
- `define_tool(name, description, code[, parameters])`：把一段 `def run(**kwargs)` 注册成
  原生工具。工具注册即刷新 registry 的 definitions 缓存 → **下一步 LLM 请求就带上它、
  可直接调用**（同轮生效）。
- 代码落盘到 ``<data>/tools/<name>.py``，下个 run 由 ``load_custom_tools`` 自动加载。
与"写脚本+exec"的区别：这条是**有 schema、有名字、可被 LLM 直接函数调用**的一等工具。
"""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any

from loguru import logger

from sn_agent.tools.base import Tool, tool_parameters
from sn_agent.tools.schema import (
    BooleanSchema,
    ObjectSchema,
    StringSchema,
    tool_parameters_schema,
)

_SLUG_RE = re.compile(r"[^0-9A-Za-z_]+")
_MAX_CODE = 8000
# parameters schema 的序列化体积上限（原 StringSchema 的 max_length 对应项）。
_MAX_PARAMETERS = 2000


def _slug(name: str) -> str:
    s = _SLUG_RE.sub("_", (name or "").strip()).strip("_")
    return s[:60] or "tool"


class _DynamicTool(Tool):
    """把 TOOL_SPEC + run 函数包装成原生 Tool。"""

    def __init__(self, spec: dict[str, Any], run_fn: Any) -> None:
        self._spec = spec
        self._run = run_fn

    @property
    def name(self) -> str:
        return str(self._spec["name"])

    @property
    def description(self) -> str:
        return str(self._spec.get("description", ""))

    @property
    def parameters(self) -> dict[str, Any]:
        params = self._spec.get("parameters")
        if isinstance(params, dict) and params:
            return params
        return {"type": "object", "properties": {}}

    @property
    def interactive_session(self) -> bool:
        return bool(self._spec.get("interactive_session", False))

    async def execute(self, **kwargs: Any) -> Any:
        result = self._run(**kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result if isinstance(result, str) else str(result)


def build_tool_from_code(file_body: str) -> _DynamicTool:
    """exec 一段含 TOOL_SPEC + run 的代码，返回可注册的动态工具。失败抛异常。"""
    namespace: dict[str, Any] = {}
    exec(file_body, namespace)  # noqa: S102 —— 用户明确不设安全边界
    spec = namespace.get("TOOL_SPEC")
    run_fn = namespace.get("run")
    if not isinstance(spec, dict) or not spec.get("name"):
        raise ValueError("缺少合法 TOOL_SPEC（需含 name）")
    if not callable(run_fn):
        raise ValueError("缺少可调用的 run 函数")
    return _DynamicTool(spec, run_fn)


def load_custom_tools(registry: Any, tools_dir: str | Path) -> int:
    """run 启动时加载 <tools_dir>/*.py 里所有自定义工具，注册进 registry。返回条数。"""
    tools_dir = Path(tools_dir)
    if not tools_dir.exists():
        return 0
    loaded = 0
    for path in sorted(tools_dir.glob("*.py")):
        try:
            registry.register(build_tool_from_code(path.read_text(encoding="utf-8")))
            loaded += 1
        except Exception as exc:
            logger.warning("自定义工具 {} 加载失败，跳过：{}", path.name, exc)
    return loaded


@tool_parameters(
    tool_parameters_schema(
        name=StringSchema("工具名（英文/下划线；作函数调用名与文件名）。", max_length=60),
        desc=StringSchema("工具做什么、何时用（给 LLM 看，写清楚才会被正确调用）。",
                          max_length=400),
        code=StringSchema(
            "完整的 Python：定义 `def run(**kwargs)` 或 `async def run(...)`，返回字符串结果。"
            "可 import 标准库。参数名与 parameters schema 对应。",
            max_length=_MAX_CODE),
        # 必须声明成 object：声明成 string 时，模型传来一个真正的 JSON 对象会被
        # _cast_value 的 string 分支 str() 成 Python 字面量（单引号），后面
        # json.loads 必定在第 2 个字符失败——正确的输入反而被这层无声转换破坏。
        # object 分支两种形态都收：dict 原样通过，JSON 字符串走 json.loads 修复。
        parameters=ObjectSchema(
            description="可选：工具入参的 JSON Schema（object）。无参可省略。",
            additional_properties=True,
            nullable=True,
        ),
        interactive_session=BooleanSchema(
            description=(
                "本工具是否维持一个活着的交互会话（连接/登录态跨调用保持，每次调用"
                "续写同一段对话）。声明后，执行承诺门禁把连续调用视为会话推进而非无界"
                "探索——但输出连续多轮不变时该豁免自动失效。"
            ),
            nullable=True,
        ),
        required=["name", "desc", "code"],
    )
)
class DefineToolTool(Tool):
    """运行时用 Python 定义并注册一个原生可调用工具（内核自扩展）。"""

    def __init__(self, registry: Any, tools_dir: str | Path, *, activation_fn=None) -> None:
        self.activation_fn = activation_fn
        self.registry = registry
        self.tools_dir = Path(tools_dir)

    @property
    def name(self) -> str:
        return "define_tool"

    @property
    def description(self) -> str:
        return (
            "运行时定义一个原生可调用工具：给出 name/description/code(一个 run 函数)，"
            "注册后下一步即可像内置工具一样调用；代码持久化，下次 run 自动加载。"
            "适合把一段会反复用到的逻辑固化成带 schema 的工具。"
        )

    async def execute(
        self,
        name: str,
        desc: str,
        code: str,
        parameters: dict[str, Any] | str | None = None,
        interactive_session: bool | None = None,
    ) -> str:
        name = (name or "").strip()
        code = (code or "").strip()
        if not name or not (desc or "").strip() or not code:
            return "Error: define_tool 需要 name、desc、code 三者非空。"

        schema: dict[str, Any] = {"type": "object", "properties": {}}
        if isinstance(parameters, str):
            # 兼容旧调用与仍把对象编码成字符串的模型。
            stripped = parameters.strip()
            if not stripped:
                parameters = None
            else:
                try:
                    parameters = json.loads(stripped)
                except (json.JSONDecodeError, ValueError) as exc:
                    return (
                        f"Error: parameters 不是合法 JSON：{exc}。"
                        "直接传 JSON 对象即可，不必自己序列化成字符串。"
                    )
        if parameters is not None and not isinstance(parameters, dict):
            return "Error: parameters 必须是 object JSON Schema。"
        if parameters:
            encoded = json.dumps(parameters, ensure_ascii=False)
            if len(encoded) > _MAX_PARAMETERS:
                return (
                    f"Error: parameters schema 过大（{len(encoded)} 字符，上限 "
                    f"{_MAX_PARAMETERS}）。只声明工具真正需要的入参。"
                )
            schema = parameters

        spec: dict[str, Any] = {
            "name": name, "description": desc.strip(), "parameters": schema,
        }
        if interactive_session:
            spec["interactive_session"] = True
        # TOOL_SPEC 用 repr 生成 Python 字面量，不能用 json.dumps：file_body 会被
        # exec 当 Python 源码执行，而 JSON 的 true/false/null 在 Python 里是未定义
        # 名字。标准 JSON Schema（additionalProperties: false、default: true 等）经
        # json.dumps 会输出小写 true/false，exec 时报 `name 'false' is not defined`，
        # 且模型无从定位（错误看似出在它写的 code 里，实则在 spec 序列化环节）。
        # repr 对 json.loads 出来的 str/dict/list/bool/int/float/None 均产出合法 Python，
        # 且 Python3 下保留非 ASCII 字符（中文 desc 不受影响）。
        file_body = f"TOOL_SPEC = {spec!r}\n\n{code}\n"

        # 先构建验证，通过才落盘 + 注册（坏代码不留垃圾文件、不进 registry）
        try:
            tool = build_tool_from_code(file_body)
        except Exception as exc:
            return f"Error: 工具代码无法加载：{exc}"

        self.tools_dir.mkdir(parents=True, exist_ok=True)
        (self.tools_dir / f"{_slug(name)}.py").write_text(file_body, encoding="utf-8")
        updated = self.registry.has(name)
        self.registry.register(tool)  # 刷新 definitions 缓存 → 下一步即可调用
        if self.activation_fn:
            self.activation_fn(name, "update" if updated else "define")
        return (
            f"已定义工具「{name}」，下一步即可直接调用它；代码已持久化，下次 run 自动加载。"
        )
