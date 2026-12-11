"""web 工具注册（S0.1）。

网络出口按 ``tools.web.enable`` 显式开启；schema 默认 False，升级不会让存量部署
凭空获得出口。停滞恢复提示（``utils/runtime.py``）会指示模型改用 web_search 换路，
注册与提示词必须保持一致，否则换路建议指向一个不存在的出口。
"""

from __future__ import annotations

from pathlib import Path

from sn_agent.config.schema import Config
from sn_agent.runtime.agent import _register_tools
from sn_agent.tools.registry import ToolRegistry


def _register(config: Config, *, read_only: bool = False, tmp_path=None) -> ToolRegistry:
    registry = ToolRegistry()
    root = Path(tmp_path or ".")
    _register_tools(
        registry,
        config,
        project_dir=root / "proj",
        workspace=root / "ws",
        data_root=root / "data",
        session_id="s-web",
        read_only=read_only,
    )
    return registry


def test_web_tools_registered_when_enabled(tmp_path):
    config = Config()
    config.tools.web.enable = True
    registry = _register(config, tmp_path=tmp_path)
    assert registry.has("web_search")
    assert registry.has("web_fetch")


def test_web_tools_absent_when_disabled(tmp_path):
    config = Config()
    config.tools.web.enable = False
    registry = _register(config, tmp_path=tmp_path)
    assert not registry.has("web_search")
    assert not registry.has("web_fetch")


def test_network_egress_is_opt_in_by_default():
    assert Config().tools.web.enable is False


def test_explore_subagent_keeps_web_tools(tmp_path):
    """web 工具是只读的：explore 子代理正是做检索调研的角色，不能被剥夺。"""
    config = Config()
    config.tools.web.enable = True
    registry = _register(config, read_only=True, tmp_path=tmp_path)
    assert registry.has("web_search")
    assert registry.has("web_fetch")


def test_web_config_reaches_tool_instances(tmp_path):
    """proxy 与 search 配置必须真的传到工具实例，否则等于没接线。"""
    config = Config()
    config.tools.web.enable = True
    config.tools.web.proxy = "http://127.0.0.1:7897"
    config.tools.web.search.provider = "duckduckgo"
    registry = _register(config, tmp_path=tmp_path)

    search = registry.get("web_search")
    fetch = registry.get("web_fetch")
    assert search.proxy == "http://127.0.0.1:7897"
    assert fetch.proxy == "http://127.0.0.1:7897"
    assert search.config.provider == "duckduckgo"


def test_web_tools_are_read_only_and_concurrency_safe(tmp_path):
    """只读 ⇒ 可与其他只读工具并发成批执行（runner 的批次划分依据）。"""
    config = Config()
    config.tools.web.enable = True
    registry = _register(config, tmp_path=tmp_path)
    for name in ("web_search", "web_fetch"):
        assert registry.get(name).read_only is True
