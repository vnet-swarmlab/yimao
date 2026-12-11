"""Cross-platform and Windows compatibility unit tests."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn_agent.cli import _configure_windows_stdio
from sn_agent.evolver.control_store import exclusive_writer
from sn_agent.runtime.execution_kernel import ExecutionKernel
from sn_agent.runtime.resource.lock import FileLock
from sn_agent.runtime.tool_visibility import visibility_state
from sn_agent.tools.implementations import shell as shell_mod
from sn_agent.utils import atomic_file, file_lock


def test_file_lock_posix_exclusive_and_shared(tmp_path: Path):
    if os.name == "nt":
        pytest.skip("POSIX flock test")
    lock_path = tmp_path / "res.lock"
    with lock_path.open("a+", encoding="utf-8") as first, lock_path.open("a+", encoding="utf-8") as second:
        file_lock.lock_file(first, shared=False, blocking=False)
        with pytest.raises(BlockingIOError):
            file_lock.lock_file(second, shared=False, blocking=False)
        file_lock.unlock_file(first)

        file_lock.lock_file(first, shared=True, blocking=False)
        file_lock.lock_file(second, shared=True, blocking=False)
        file_lock.unlock_file(first)
        file_lock.unlock_file(second)


def test_file_lock_windows_backend_flags_and_contention(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple] = []
    last_error = {"code": 0}
    lock_ok = {"value": 1}
    unlock_ok = {"value": 1}

    class FakeOverlapped:
        pass

    class FakeKernel32:
        def LockFileEx(self, handle, flags, reserved, nbytes_low, nbytes_high, overlapped):  # noqa: N802
            calls.append(("lock", handle, flags, nbytes_low, nbytes_high))
            return lock_ok["value"]

        def UnlockFileEx(self, handle, reserved, nbytes_low, nbytes_high, overlapped):  # noqa: N802
            calls.append(("unlock", handle, nbytes_low, nbytes_high))
            return unlock_ok["value"]

    fake_ctypes = SimpleNamespace(
        byref=lambda obj: obj,
        get_last_error=lambda: last_error["code"],
    )
    fake_wintypes = SimpleNamespace(HANDLE=lambda h: h)
    fake_msvcrt = SimpleNamespace(get_osfhandle=lambda fd: fd + 1000)

    monkeypatch.setattr(file_lock.os, "name", "nt")
    monkeypatch.setattr(
        file_lock,
        "_win32_lock_backend",
        lambda: (fake_ctypes, fake_wintypes, fake_msvcrt, FakeKernel32(), FakeOverlapped),
    )

    file_lock.lock_file(7, shared=False, blocking=False)
    file_lock.lock_file(8, shared=True, blocking=True)
    file_lock.unlock_file(7)

    assert calls == [
        ("lock", 1007, file_lock._LOCKFILE_EXCLUSIVE_LOCK | file_lock._LOCKFILE_FAIL_IMMEDIATELY, 1, 0),
        ("lock", 1008, 0, 1, 0),
        ("unlock", 1007, 1, 0),
    ]

    lock_ok["value"] = 0
    last_error["code"] = file_lock._ERROR_LOCK_VIOLATION
    with pytest.raises(BlockingIOError):
        file_lock.lock_file(7, shared=False, blocking=False)

    unlock_ok["value"] = 0
    last_error["code"] = file_lock._ERROR_NOT_LOCKED
    file_lock.unlock_file(7)  # already unlocked should not fail

    last_error["code"] = 5  # ERROR_ACCESS_DENIED
    with pytest.raises(OSError):
        file_lock.unlock_file(7)


def test_atomic_write_text_retries_permission_error_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "state.json"
    real_replace = Path.replace
    attempts = {"count": 0}

    def flaky_replace(self: Path, dest: Path) -> Path:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise PermissionError("transient antivirus lock")
        return real_replace(self, dest)

    monkeypatch.setattr(atomic_file, "_IS_WINDOWS", True)
    monkeypatch.setattr(atomic_file.time, "sleep", lambda _: None)
    monkeypatch.setattr(Path, "replace", flaky_replace)

    atomic_file.atomic_write_text(target, '{"msg": "中文测试"}')
    assert attempts["count"] == 3
    assert target.read_text(encoding="utf-8") == '{"msg": "中文测试"}'


def test_tool_visibility_works_without_fcntl_and_preserves_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    locked: list[int] = []
    unlocked: list[int] = []
    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.setattr(atomic_file, "lock_file", lambda s, **kw: locked.append(s.fileno()))
    monkeypatch.setattr(atomic_file, "unlock_file", lambda s: unlocked.append(s.fileno()))

    state_path = tmp_path / "visibility.json"
    state = visibility_state(
        state_path,
        epoch=1,
        step=3,
        activate=("中文工具", "web_search"),
    )
    assert state["activated"] == ["web_search", "中文工具"]
    assert len(locked) == 1 and len(unlocked) == 1
    reloaded = visibility_state(state_path, epoch=1, step=4, persist=False)
    assert reloaded["activated"] == ["web_search", "中文工具"]


def test_resource_file_lock_and_evolver_writer_handle_blocking_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def always_contended(*args, **kwargs):
        raise BlockingIOError("locked")

    monkeypatch.setattr("sn_agent.runtime.resource.lock.lock_file", always_contended)
    lock = FileLock(tmp_path / "session.lock", subject="session")
    with pytest.raises(RuntimeError, match="already active"):
        lock.acquire()

    monkeypatch.setattr(file_lock, "lock_file", always_contended)

    @exclusive_writer()
    def _dummy(data_dir: Path) -> str:
        return "ok"

    with pytest.raises(RuntimeError, match="Another evolution writer is active"):
        _dummy(tmp_path)


def test_shell_build_env_windows_sets_utf8(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(shell_mod, "_IS_WINDOWS", True)
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    env = shell_mod.ExecTool()._build_env()
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert "COMSPEC" in env
    assert "SYSTEMROOT" in env


def test_cli_configure_windows_stdio(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[str, dict]] = []

    class FakeStream:
        def __init__(self, name: str):
            self.name = name

        def reconfigure(self, **kwargs):
            calls.append((self.name, kwargs))

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "stdout", FakeStream("stdout"))
    monkeypatch.setattr(sys, "stderr", FakeStream("stderr"))
    _configure_windows_stdio()
    assert calls == [
        ("stdout", {"encoding": "utf-8", "errors": "replace"}),
        ("stderr", {"encoding": "utf-8", "errors": "replace"}),
    ]


def test_kill_windows_process_tree_invokes_taskkill(monkeypatch: pytest.MonkeyPatch):
    invoked: list[tuple] = []

    def fake_run(argv, **kwargs):
        invoked.append((argv, kwargs))

    monkeypatch.setattr("sn_agent.runtime.execution_kernel.os.name", "nt")
    monkeypatch.setattr("sn_agent.runtime.execution_kernel.subprocess.run", fake_run)
    ExecutionKernel.kill_windows_process_tree(43210)
    assert len(invoked) == 1
    assert invoked[0][0] == ["taskkill", "/F", "/T", "/PID", "43210"]


def test_no_top_level_fcntl_imports_in_sn_agent():
    """Ensure Windows never hits ModuleNotFoundError('fcntl') at import time."""
    root = Path(__file__).resolve().parents[2] / "sn_agent"
    offenders: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                if any(alias.name == "fcntl" for alias in node.names):
                    offenders.append(str(path.relative_to(root)))
            elif isinstance(node, ast.ImportFrom) and node.module == "fcntl":
                offenders.append(str(path.relative_to(root)))
    assert offenders == []


def test_windows_config_path_uses_project_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from sn_agent.config import loader

    monkeypatch.setattr(loader, "_current_config_path", None)
    monkeypatch.delenv("SN_AGENT_CONFIG", raising=False)
    monkeypatch.setattr(loader, "_IS_WINDOWS", True)

    # 1. Source checkout fallback when cwd has no config.json
    project_root = tmp_path / "repo"
    project_root.mkdir()
    (project_root / "pyproject.toml").write_text("[project]\nname='sn-agent'\n", encoding="utf-8")
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.setattr(loader, "_PROJECT_ROOT", project_root)
    monkeypatch.chdir(other_cwd)
    assert loader.get_config_path() == project_root / "config.json"

    # 2. Existing config.json in current working directory takes precedence
    cwd_cfg = other_cwd / "config.json"
    cwd_cfg.write_text("{}", encoding="utf-8")
    assert loader.get_config_path() == cwd_cfg

    # 3. Wheel install (no pyproject.toml at _PROJECT_ROOT) falls back to cwd/config.json
    wheel_cwd = tmp_path / "wheel_proj"
    wheel_cwd.mkdir()
    monkeypatch.setattr(loader, "_PROJECT_ROOT", tmp_path / "site-packages")
    monkeypatch.chdir(wheel_cwd)
    assert loader.get_config_path() == wheel_cwd / "config.json"

    # 4. SN_AGENT_CONFIG overrides platform default
    override = tmp_path / "custom.json"
    monkeypatch.setenv("SN_AGENT_CONFIG", str(override))
    assert loader.get_config_path() == override

    # 5. POSIX default stays ~/.sn_agent/config.json
    monkeypatch.delenv("SN_AGENT_CONFIG", raising=False)
    monkeypatch.setattr(loader, "_IS_WINDOWS", False)
    assert loader.get_config_path() == Path.home() / ".sn_agent" / "config.json"


def test_windows_config_template_is_valid():
    from sn_agent.config.loader import load_config

    template = Path(__file__).resolve().parents[2] / "config.windows.example.json"
    assert template.is_file()
    cfg = load_config(template)
    assert cfg.agents.defaults.workspace == "./workspace"
    assert cfg.agents.defaults.data_dir == "./data"
    assert cfg.tools.exec.sandbox == ""
    assert cfg.providers.openai.api_key == "sk-your-openai-api-key"
