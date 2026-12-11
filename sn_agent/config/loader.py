"""Configuration loading utilities."""

import json
import os
import re
import sys
import tempfile
from pathlib import Path

import pydantic
from loguru import logger

from sn_agent.config.schema import Config

# Global variable to store current config path (for multi-instance support)
_current_config_path: Path | None = None
_IS_WINDOWS = sys.platform == "win32"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_BRANCH_CONFIG_PATH = _PROJECT_ROOT / "configs" / "context-governance-active-ready.json"


def _windows_project_config_path() -> Path:
    """Resolve the default Windows configuration file inside the project directory."""
    cwd_config = Path.cwd() / "config.json"
    if cwd_config.is_file():
        return cwd_config
    if (_PROJECT_ROOT / "pyproject.toml").is_file():
        return _PROJECT_ROOT / "config.json"
    return cwd_config


def set_config_path(path: Path | None) -> None:
    """Set the current config path (used to derive data directory)."""
    global _current_config_path
    _current_config_path = path


def get_config_path() -> Path:
    """Get the configuration file path.

    On Windows, loads ``config.json`` from the project directory instead of
    ``%USERPROFILE%\\.sn_agent\\config.json``. Set ``SN_AGENT_CONFIG`` or call
    ``set_config_path()`` to override explicitly on any platform.
    """
    if _current_config_path:
        return _current_config_path
    if env_path := os.environ.get("SN_AGENT_CONFIG"):
        return Path(env_path).expanduser()
    if _IS_WINDOWS:
        return _windows_project_config_path()
    return Path.home() / ".sn_agent" / "config.json"


def get_branch_config_path() -> Path:
    """Get the optional configuration overlay tracked by the current branch."""
    return _BRANCH_CONFIG_PATH


def load_config(config_path: Path | None = None) -> Config:
    """
    Load configuration from file or create default.

    Args:
        config_path: Optional path to config file. Uses default if not provided.

    Returns:
        Loaded configuration object.
    """
    path = config_path or get_config_path()

    config = Config()
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            config = Config.model_validate(_without_retired(data))
        except (json.JSONDecodeError, ValueError, pydantic.ValidationError) as e:
            logger.warning(f"Failed to load config from {path}: {e}")
            logger.warning("Using default configuration.")

    branch_path = get_branch_config_path()
    if branch_path.exists():
        try:
            with open(branch_path, encoding="utf-8") as f:
                branch_data = json.load(f)
            if not isinstance(branch_data, dict):
                raise ValueError("branch configuration must be a JSON object")
            data = _merge_dicts(
                config.model_dump(mode="json", by_alias=True),
                _without_retired(branch_data),
            )
            config = Config.model_validate(data)
        except (json.JSONDecodeError, ValueError, pydantic.ValidationError) as e:
            logger.warning(f"Failed to load branch config from {branch_path}: {e}")
            logger.warning("Keeping the local/default configuration.")

    _apply_ssrf_whitelist(config)
    return config


# Retired sections are dropped (with a warning) so the rest of a file still loads.
# Context governance v3 replaced contextResearch/contextEngine (R-51).
_RETIRED_FIELDS = ("worldKnowledgeQuery", "world_knowledge_query", "contextResearch",
                   "context_research", "contextEngine", "context_engine")


def _without_retired(data: object) -> object:
    if not isinstance(data, dict):
        return data
    for retired in _RETIRED_FIELDS:
        if retired in data:
            data = {key: value for key, value in data.items() if key != retired}
            logger.warning("Ignoring retired configuration field: {}", retired)
    return data


def _merge_dicts(base: dict[str, object], overlay: dict[str, object]) -> dict[str, object]:
    """Recursively overlay branch-owned settings without dropping local secrets."""
    merged = base.copy()
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _merge_dicts(current, value)
        else:
            merged[key] = value
    return merged


def _apply_ssrf_whitelist(config: Config) -> None:
    """Apply SSRF whitelist from config to the network security module."""
    from sn_agent.utils.network import configure_ssrf_whitelist

    configure_ssrf_whitelist(config.tools.ssrf_whitelist)


def save_config(config: Config, config_path: Path | None = None) -> None:
    """
    Save configuration to file.

    Args:
        config: Configuration to save.
        config_path: Optional path to save to. Uses default if not provided.
    """
    path = config_path or get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    data = config.model_dump(mode="json", by_alias=True)

    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", delete=False,
        ) as f:
            temporary = f.name
            if not _IS_WINDOWS:
                os.chmod(f.name, 0o600)
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def resolve_config_env_vars(config: Config) -> Config:
    """Return a copy of *config* with ``${VAR}`` env-var references resolved.

    Only string values are affected; other types pass through unchanged.
    Unset variables are replaced with an empty string and a warning is logged.
    """
    data = config.model_dump(mode="json", by_alias=True)
    data = _resolve_env_vars(data)
    return Config.model_validate(data)


def _resolve_env_vars(obj: object) -> object:
    """Recursively resolve ``${VAR}`` patterns in string values."""
    if isinstance(obj, str):
        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", _env_replace, obj)
    if isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_env_vars(v) for v in obj]
    return obj


def _env_replace(match: re.Match[str]) -> str:
    name = match.group(1)
    value = os.environ.get(name)
    if value is None:
        # 未设置时留空并告警，而非中断启动：允许「配了多个 provider、只用其一」——
        # 未使用 provider 的占位符不应阻断整体加载。真正用到该 provider 时，
        # make_provider 仍会因空 api_key 报错，不会静默出错。
        logger.warning(
            f"配置引用的环境变量 '{name}' 未设置，已按空字符串处理"
        )
        return ""
    return value
