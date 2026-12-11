"""Registry for task-time activation of optional runtime capabilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True, slots=True)
class CapabilityInstallContext:
    config: Any
    registry: Any
    project_dir: Path
    run_dir: Path
    assets_data_root: Path
    # 有状态资源的对象作用域。适配器用它登记绑定与取租约；为 None 时适配器应
    # 退化为不做资源协调，而不是自建一份——两份内存态指向同一文件会丢更新。
    resource_scope: Any = None


@dataclass(frozen=True, slots=True)
class RuntimeCapability:
    """Adapter-owned activation contract understood by the generic runtime."""

    name: str
    detect: Callable[[str | None], bool]
    enabled: Callable[[Any], bool]
    install: Callable[[CapabilityInstallContext], None]
    prompt: Callable[[], str] | None = None


_CAPABILITIES: dict[str, RuntimeCapability] = {}


def register_runtime_capability(capability: RuntimeCapability) -> None:
    """Register or replace an adapter without changing AgentSession."""
    _CAPABILITIES[capability.name] = capability


def available_runtime_capabilities() -> tuple[RuntimeCapability, ...]:
    """Return capabilities registered by integrations or application bootstrap."""
    return tuple(_CAPABILITIES.values())


def resolve_runtime_capability(name: str) -> RuntimeCapability | None:
    return next(
        (capability for capability in available_runtime_capabilities() if capability.name == name),
        None,
    )


def detect_runtime_capabilities(task_text: str | None) -> set[str]:
    return {
        capability.name
        for capability in available_runtime_capabilities()
        if capability.detect(task_text)
    }
