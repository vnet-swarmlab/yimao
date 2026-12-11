"""Build and bundle the Rust host for platform-specific wheels."""

import sys
import sysconfig
from pathlib import Path
from runpy import run_path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from packaging.tags import platform_tags


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        if version != "standard":
            return

        root = Path(self.root)
        # Load the standard-library-only build helper without importing sn_agent
        # and its application dependencies in the isolated build environment.
        host_module = run_path(str(root / "sn_agent" / "runtime" / "rust_host.py"))
        binary = host_module["_cargo_build_host"](root / "rust" / "Cargo.toml", release=True)
        build_data["force_include"][str(binary)] = f"sn_agent/_bin/{binary.name}"
        build_data["pure_python"] = False
        # A native Linux build may depend on the build system's libc. Only an
        # audited build can claim a manylinux or musllinux platform tag.
        if sys.platform == "linux":
            platform = sysconfig.get_platform().replace("-", "_")
        else:
            platform = next(platform_tags())
        build_data["tag"] = f"py3-none-{platform}"
