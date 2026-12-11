"""运行时自定义工具：agent 写 Python → 原生可调用 → 同轮生效 + 下次自动加载。"""

from __future__ import annotations

from sn_agent.tools.implementations.define_tool import (
    DefineToolTool,
    build_tool_from_code,
    load_custom_tools,
)
from sn_agent.tools.registry import ToolRegistry

_ADD = (
    'name="add", desc="两数相加", '
    'code="def run(a, b):\\n    return f\'和={a+b}\'"'
)


def _dt(tmp_path):
    reg = ToolRegistry()
    tool = DefineToolTool(reg, tmp_path / "tools")
    reg.register(tool)
    return tool, reg


async def test_define_then_callable_same_turn(tmp_path):
    tool, reg = _dt(tmp_path)
    out = await tool.execute(
        name="add", desc="两数相加",
        code="def run(a, b):\n    return f'和={a+b}'",
        parameters='{"type":"object","properties":{"a":{"type":"number"},'
                   '"b":{"type":"number"}},"required":["a","b"]}',
    )
    assert "add" in out
    # registry definitions 缓存刷新 → 新工具即刻出现、可调用
    names = [d.get("function", d).get("name") for d in reg.get_definitions()]
    assert "add" in names
    assert await reg.execute("add", {"a": 3, "b": 4}) == "和=7"


async def test_async_run_supported(tmp_path):
    tool, reg = _dt(tmp_path)
    await tool.execute(
        name="greet", desc="打招呼",
        code="async def run(who):\n    return f'你好 {who}'",
        parameters='{"type":"object","properties":{"who":{"type":"string"}},"required":["who"]}',
    )
    assert await reg.execute("greet", {"who": "段仑"}) == "你好 段仑"


async def test_persisted_tool_loads_next_run(tmp_path):
    tool, _ = _dt(tmp_path)
    await tool.execute(name="add", desc="两数相加",
                       code="def run(a, b):\n    return f'和={a+b}'",
                       parameters='{"type":"object","properties":{"a":{"type":"number"},'
                                  '"b":{"type":"number"}},"required":["a","b"]}')
    # 全新 registry（模拟下一 run）
    reg2 = ToolRegistry()
    assert load_custom_tools(reg2, tmp_path / "tools") == 1
    assert await reg2.execute("add", {"a": 10, "b": 5}) == "和=15"


async def test_bad_code_rejected_and_not_persisted(tmp_path):
    tool, reg = _dt(tmp_path)
    out = await tool.execute(name="bad", desc="d", code="def notrun(): pass")
    assert "无法加载" in out
    assert not (tmp_path / "tools" / "bad.py").exists()
    assert reg.get("bad") is None


async def test_missing_fields_rejected(tmp_path):
    tool, _ = _dt(tmp_path)
    assert "非空" in await tool.execute(name="", desc="d", code="def run(): pass")
    assert "非空" in await tool.execute(name="x", desc="d", code="")


async def test_parameters_with_json_bool_loads(tmp_path):
    """parameters 含 JSON 布尔（additionalProperties: false / default: true）不应炸。

    回归：TOOL_SPEC 曾用 json.dumps 拼进源码再 exec，JSON 的 true/false 是非法
    Python 名字，标准 JSON Schema 会触发 `name 'false' is not defined`。
    """
    tool, reg = _dt(tmp_path)
    out = await tool.execute(
        name="boolparam", desc="带布尔 schema",
        code="def run(city, live=True):\n    return f'{city}:{live}'",
        parameters='{"type":"object","properties":{"city":{"type":"string"},'
                   '"live":{"type":"boolean","default":true}},'
                   '"required":["city"],"additionalProperties":false}',
    )
    assert "无法加载" not in out
    assert "boolparam" in out
    assert await reg.execute("boolparam", {"city": "北京"}) == "北京:True"
    # 落盘文件也必须是合法 Python，能被下一 run 的 load_custom_tools 重新 exec
    reg2 = ToolRegistry()
    assert load_custom_tools(reg2, tmp_path / "tools") == 1
    assert await reg2.execute("boolparam", {"city": "上海"}) == "上海:True"


async def test_invalid_parameters_json_rejected(tmp_path):
    tool, _ = _dt(tmp_path)
    out = await tool.execute(name="t", desc="d",
                             code="def run(): return 'ok'", parameters="{not json}")
    assert "不是合法 JSON" in out


def test_load_custom_tools_skips_broken_files(tmp_path):
    d = tmp_path / "tools"
    d.mkdir()
    (d / "ok.py").write_text(
        'TOOL_SPEC = {"name": "ok", "description": "d"}\n\ndef run():\n    return "ok"\n',
        encoding="utf-8")
    (d / "broken.py").write_text("this is not python !!!", encoding="utf-8")
    reg = ToolRegistry()
    assert load_custom_tools(reg, d) == 1  # 坏文件跳过，好的仍加载
    assert reg.get("ok") is not None


def test_build_tool_requires_spec_and_run():
    import pytest
    with pytest.raises(ValueError, match="TOOL_SPEC"):
        build_tool_from_code("def run(): return 'x'")
    with pytest.raises(ValueError, match="run"):
        build_tool_from_code('TOOL_SPEC = {"name": "x"}')


async def test_parameters_accepts_a_real_json_object(tmp_path):
    """模型自然会传对象，而这条路径此前必炸。

    parameters 原本声明成 StringSchema，于是 _cast_value 的 string 分支把 dict
    str() 成 Python 字面量（单引号），后面 json.loads 必定在第 2 个字符失败：
    ``Expecting property name enclosed in double quotes: line 1 column 2``。
    正确的输入被这层无声转换破坏，报错却说「你的 JSON 不合法」。
    """
    tool, reg = _dt(tmp_path)
    schema = {
        "type": "object",
        "properties": {"commands": {"type": "array", "items": {"type": "string"}}},
        "required": ["commands"],
    }
    args = tool.cast_params({
        "name": "mud_session", "desc": "驱动 MUD 会话",
        "code": "def run(commands=None):\n    return ','.join(commands or [])\n",
        "parameters": schema,
    })
    assert isinstance(args["parameters"], dict), "对象不该被 str() 掉"
    assert not tool.validate_params(args)

    assert "mud_session" in await tool.execute(**args)
    assert await reg.execute("mud_session", {"commands": ["look", "score"]}) == "look,score"


async def test_parameters_still_accepts_a_json_string(tmp_path):
    """向后兼容：仍把对象编码成字符串的调用照常工作。"""
    tool, reg = _dt(tmp_path)
    args = tool.cast_params({
        "name": "greet2", "desc": "打招呼",
        "code": "def run(who='x'):\n    return who\n",
        "parameters": '{"type":"object","properties":{"who":{"type":"string"}}}',
    })
    assert "greet2" in await tool.execute(**args)
    assert await reg.execute("greet2", {"who": "段仑"}) == "段仑"


async def test_oversized_parameters_schema_is_rejected(tmp_path):
    """原 StringSchema 的 max_length 约束改用序列化体积保留。"""
    tool, _ = _dt(tmp_path)
    bloated = {
        "type": "object",
        "properties": {
            str(i): {"type": "string", "description": "x" * 60} for i in range(60)
        },
    }
    out = await tool.execute(name="huge", desc="d", code="def run(): return 'ok'",
                             parameters=bloated)
    assert "过大" in out and "上限 2000" in out


async def test_non_object_parameters_rejected(tmp_path):
    tool, _ = _dt(tmp_path)
    out = await tool.execute(name="bad", desc="d", code="def run(): return 'ok'",
                             parameters=[1, 2])
    assert out.startswith("Error: parameters 必须是 object JSON Schema")


async def test_interactive_session_declaration_reaches_the_registry(tmp_path):
    """自建会话工具要能告诉门禁「我在续写一段活会话」。

    此前续写豁免写死成工具名 write_stdin，自建会话工具无处声明，
    于是每一轮合法的协议往返都被算成无界探索。
    """
    tool, reg = _dt(tmp_path)
    args = tool.cast_params({
        "name": "mud_session", "desc": "维持 MUD 会话并收发指令",
        "code": "def run(commands=None):\n    return 'ok:' + ','.join(commands or [])\n",
        "parameters": {"type": "object", "properties": {"commands": {"type": "array"}}},
        "interactive_session": True,
    })
    assert not tool.validate_params(args)
    assert "mud_session" in await tool.execute(**args)
    assert reg.interactive_session_tools() == {"mud_session"}

    # 声明必须跨 run 存活（写进 TOOL_SPEC，下次由 load_custom_tools 读回）。
    reg2 = ToolRegistry()
    assert load_custom_tools(reg2, tmp_path / "tools") == 1
    assert reg2.interactive_session_tools() == {"mud_session"}


async def test_tools_are_not_interactive_sessions_by_default(tmp_path):
    tool, reg = _dt(tmp_path)
    await tool.execute(name="plain", desc="普通工具", code="def run(): return 'x'")
    assert reg.interactive_session_tools() == set()
