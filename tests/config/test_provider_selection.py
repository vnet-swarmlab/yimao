"""provider 强制指定与 effective_model 前缀剥离测试。"""

from __future__ import annotations

from sn_agent.config.schema import Config


def _config(model: str, provider: str = "auto") -> Config:
    c = Config()
    c.agents.defaults.model = model
    c.agents.defaults.provider = provider
    return c


def test_effective_model_auto_keeps_prefix():
    # auto 模式：前缀是自动路由依据，保持原样
    assert _config("zhipu/glm-5.2").effective_model() == "zhipu/glm-5.2"


def test_effective_model_forced_strips_known_prefix():
    # 强制 custom + 前缀是已知 provider 名 → 剥去前缀
    c = _config("zhipu/glm-5.2", provider="custom")
    assert c.effective_model() == "glm-5.2"


def test_effective_model_forced_keeps_unknown_prefix():
    # 前缀非已知 provider 名（属于真实模型 id 的一部分）→ 不剥离
    c = _config("moonshotai/kimi-k2", provider="custom")
    assert c.effective_model() == "moonshotai/kimi-k2"


def test_effective_model_forced_no_prefix():
    c = _config("glm-5.2", provider="custom")
    assert c.effective_model() == "glm-5.2"


def test_forced_provider_wins_over_model_prefix():
    # 强制 custom：即便 model 前缀是 zhipu，也匹配到 custom 的配置
    c = _config("zhipu/glm-5.2", provider="custom")
    c.providers.custom.api_key = "sk-x"
    c.providers.custom.api_base = "https://gw.example.com/v1"
    assert c.get_provider_name(c.effective_model()) == "custom"
    assert c.get_api_base(c.effective_model()) == "https://gw.example.com/v1"
