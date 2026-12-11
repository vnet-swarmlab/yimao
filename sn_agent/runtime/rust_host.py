"""Locate the Rust host shipped with the wheel or build it from a checkout."""

import json
import os
import shutil
import subprocess
from functools import cache
from pathlib import Path

_OVERRIDE = "SN_AGENT_RUST_HOST"
_BIN_NAME = "sn-agent-host"
_EXECUTABLE = f"{_BIN_NAME}.exe" if os.name == "nt" else _BIN_NAME


@cache
def _cargo_build_host(manifest: Path, *, release: bool = False) -> Path:
    cargo = shutil.which("cargo")
    if cargo is None:
        raise RuntimeError(
            "Cargo is needed to build sn-agent-host from source. Install Rust or use a built wheel."
        )

    try:
        version = subprocess.run(
            [cargo, "-vV"],
            cwd=manifest.parent,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Could not query Cargo: {exc}") from exc
    target = next((line[6:] for line in version.splitlines() if line.startswith("host: ")), None)
    if not target:
        raise RuntimeError("Cargo did not report its native target.")

    command = [
        cargo,
        "build",
        "--locked",
        "--manifest-path",
        str(manifest),
        "--bin",
        _BIN_NAME,
        "--target",
        target,
        "--message-format=json-render-diagnostics",
    ]
    if release:
        command.append("--release")

    try:
        result = subprocess.run(
            command, cwd=manifest.parent, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except OSError as exc:
        raise RuntimeError(f"Could not start Cargo: {exc}") from exc
    binary = None
    errors = []
    for line in result.stdout.splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("reason") == "compiler-message":
            diagnostic = message["message"]
            if diagnostic.get("level") == "error" and diagnostic.get("rendered"):
                errors.append(diagnostic["rendered"])
        if (
            message.get("reason") == "compiler-artifact"
            and message.get("target", {}).get("name") == _BIN_NAME
            and message.get("executable")
        ):
            binary = Path(message["executable"])
    if result.returncode:
        diagnostics = "\n".join([*errors, result.stderr]).strip()
        raise RuntimeError(f"Could not build sn-agent-host:\n{diagnostics}")
    if binary is not None and binary.is_file():
        return binary
    raise RuntimeError("Cargo did not report the sn-agent-host executable.")


def host_binary() -> Path:
    """Return the executable for this process, building a source checkout as needed."""
    if override := os.environ.get(_OVERRIDE):
        path = Path(override).expanduser().resolve()
        if path.is_file() and os.access(path, os.X_OK):
            return path
        raise RuntimeError(f"{_OVERRIDE} must point to an executable file: {path}")

    package = Path(__file__).resolve().parents[1]
    bundled = package / "_bin" / _EXECUTABLE
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return bundled

    manifest = package.parent / "rust" / "Cargo.toml"
    if manifest.is_file():
        return _cargo_build_host(manifest)
    raise RuntimeError(f"sn-agent-host is missing. Reinstall a native wheel or set {_OVERRIDE}.")
