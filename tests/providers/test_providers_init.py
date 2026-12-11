"""Tests for lazy provider exports from sn_agent.runtime.providers."""

from __future__ import annotations

import subprocess
import sys


def _assert_in_clean_interpreter(source: str) -> None:
    subprocess.run([sys.executable, "-c", source], check=True)


def test_importing_providers_package_is_lazy() -> None:
    _assert_in_clean_interpreter(
        """
import sys
import sn_agent.runtime.providers as providers
assert "sn_agent.runtime.providers.anthropic_provider" not in sys.modules
assert "sn_agent.runtime.providers.openai_compat_provider" not in sys.modules
assert providers.__all__ == [
    "LLMProvider", "LLMResponse", "AnthropicProvider", "OpenAICompatProvider",
]
"""
    )


def test_explicit_provider_import_still_works() -> None:
    _assert_in_clean_interpreter(
        """
import sys
from sn_agent.runtime.providers import AnthropicProvider
assert AnthropicProvider.__name__ == "AnthropicProvider"
assert "sn_agent.runtime.providers.anthropic_provider" in sys.modules
"""
    )
