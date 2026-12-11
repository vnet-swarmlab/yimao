"""进化闭环专用 LLM 分离：make_evolver_provider 与主模型解耦，不影响任务内核。"""

from __future__ import annotations

from sn_agent.config.schema import Config
from sn_agent.runtime.providers.factory import make_evolver_provider, make_provider


def _base_config() -> Config:
    config = Config()
    config.agents.defaults.model = "deepseek/deepseek-chat"
    config.providers.deepseek.api_key = "sk-main"
    return config


def test_default_falls_back_to_main_model():
    """未配置 evolution.llm.model 时与主模型完全一致。"""
    config = _base_config()
    provider, model = make_evolver_provider(config)
    assert model == "deepseek/deepseek-chat"
    assert provider.default_model == make_provider(config).default_model


def test_override_uses_evolver_model_and_routes_credentials():
    """配置后进化侧走独立模型，凭证按前缀自动路由到 providers 区块。"""
    config = _base_config()
    config.providers.zhipu.api_key = "sk-evolver"
    config.evolution.llm.model = "zhipu/glm-5"
    provider, model = make_evolver_provider(config)
    assert model == "zhipu/glm-5"
    assert provider.default_model == "zhipu/glm-5"
    assert provider.api_key == "sk-evolver"


def test_override_does_not_mutate_main_config():
    """深拷贝隔离：原 config 的主模型/主 provider 不被污染（任务内核不受影响）。"""
    config = _base_config()
    config.evolution.llm.model = "zhipu/glm-5"
    config.providers.zhipu.api_key = "sk-evolver"
    make_evolver_provider(config)
    assert config.agents.defaults.model == "deepseek/deepseek-chat"
    assert config.agents.defaults.provider == "auto"
    main_provider = make_provider(config)
    assert main_provider.default_model == "deepseek/deepseek-chat"
    assert main_provider.api_key == "sk-main"


def test_make_judge_uses_evolver_model():
    """gate/judge 判分走 evolver 配置的模型。"""
    from sn_agent.cli import _make_judge

    config = _base_config()
    config.providers.zhipu.api_key = "sk-evolver"
    config.evolution.llm.model = "zhipu/glm-5"
    config.evolution.judge.mode = "completion"
    judge = _make_judge(config)
    assert judge._model == "zhipu/glm-5"
    assert judge._provider.default_model == "zhipu/glm-5"


def test_forced_provider_strips_model_prefix():
    """provider 强制指定（非 auto）时剥 model 前缀发送，与主配置 effective_model 语义一致。"""
    config = _base_config()
    config.providers.custom.api_key = "sk-gw"
    config.providers.custom.api_base = "http://localhost:8080/v1"
    config.evolution.llm.model = "zhipu/glm-5"
    config.evolution.llm.provider = "custom"
    provider, model = make_evolver_provider(config)
    assert model == "zhipu/glm-5"  # 对外仍报路由名
    assert provider.default_model == "glm-5"  # 发送给端点的剥前缀
    assert provider.api_key == "sk-gw"
