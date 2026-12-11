"""Tests for exec tool internal URL blocking."""

from __future__ import annotations

import socket
from unittest.mock import patch

import pytest

from sn_agent.tools.implementations.shell import ExecTool


def _fake_resolve_private(hostname, port, family=0, type_=0):
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("169.254.169.254", 0))]


def _fake_resolve_localhost(hostname, port, family=0, type_=0):
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 0))]


def _fake_resolve_public(hostname, port, family=0, type_=0):
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))]


@pytest.mark.asyncio
async def test_exec_blocks_curl_metadata():
    tool = ExecTool()
    with patch("sn_agent.utils.network.socket.getaddrinfo", _fake_resolve_private):
        result = await tool.execute(
            command='curl -s -H "Metadata-Flavor: Google" http://169.254.169.254/computeMetadata/v1/'
        )
    assert "Error" in result
    assert "internal" in result.lower() or "private" in result.lower()


@pytest.mark.asyncio
async def test_exec_blocks_wget_localhost():
    tool = ExecTool()
    with patch("sn_agent.utils.network.socket.getaddrinfo", _fake_resolve_localhost):
        result = await tool.execute(command="wget http://localhost:8080/secret -O /tmp/out")
    assert "Error" in result


@pytest.mark.asyncio
async def test_exec_allows_normal_commands():
    tool = ExecTool(timeout=5)
    result = await tool.execute(command="echo hello")
    assert "hello" in result["output"]
    assert result["status"] == "exited" and result["exit_code"] == 0


@pytest.mark.asyncio
async def test_exec_can_yield_and_continue_long_command():
    tool = ExecTool(timeout=5)
    try:
        started = await tool.execute(
            command="printf first; sleep 0.3; printf second",
            yield_time_ms=50,
        )
        assert started["status"] == "running"
        assert started["process_id"].startswith("proc-")
        finished = await tool.kernel.poll(
            started["process_id"], cursor=started["next_cursor"], wait=1.0
        )
        assert finished["status"] == "exited"
        assert "second" in finished["output"]
    finally:
        await tool.aclose()


@pytest.mark.asyncio
async def test_yielded_exec_forces_python_descendants_unbuffered():
    captured_env = {}

    class CapturingKernel:
        async def start(self, command, spawn, **kwargs):
            await spawn()
            return {"process_id": "proc-test", "status": "running", "output": ""}

    async def capture_spawn(command, cwd, env, *, tty=False):
        captured_env.update(env)
        return object()

    tool = ExecTool(kernel=CapturingKernel(), owns_kernel=False)
    with patch.object(tool, "_spawn", side_effect=capture_spawn):
        await tool.execute(command="python3 worker.py", yield_time_ms=50)

    assert captured_env["PYTHONUNBUFFERED"] == "1"


@pytest.mark.asyncio
async def test_exec_allows_curl_to_public_url():
    """Commands with public URLs should not be blocked by the internal URL check."""
    tool = ExecTool()
    with patch("sn_agent.utils.network.socket.getaddrinfo", _fake_resolve_public):
        guard_result = tool._guard_command("curl https://example.com/api", "/tmp")
    assert guard_result is None


@pytest.mark.asyncio
async def test_exec_blocks_chained_internal_url():
    """Internal URLs buried in chained commands should still be caught."""
    tool = ExecTool()
    with patch("sn_agent.utils.network.socket.getaddrinfo", _fake_resolve_private):
        result = await tool.execute(
            command="echo start && curl http://169.254.169.254/latest/meta-data/ && echo done"
        )
    assert "Error" in result


# --- #2826: working_dir must not escape the configured workspace ---------


@pytest.mark.asyncio
async def test_exec_blocks_working_dir_outside_workspace(tmp_path):
    """An LLM-supplied working_dir outside the workspace must be rejected."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tool = ExecTool(working_dir=str(workspace), restrict_to_workspace=True)
    result = await tool.execute(command="rm calendar.ics", working_dir="/etc")
    assert "outside the configured workspace" in result


@pytest.mark.asyncio
async def test_exec_blocks_absolute_rm_via_hijacked_working_dir(tmp_path):
    """Regression for #2826: `rm /abs/path` via working_dir hijack."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    victim_dir = tmp_path / "outside"
    victim_dir.mkdir()
    victim = victim_dir / "file.ics"
    victim.write_text("data")

    tool = ExecTool(working_dir=str(workspace), restrict_to_workspace=True)
    # pytest tmp_path 位于系统临时目录下，清空临时锚点以隔离测试锚点逻辑本身
    tool._temp_allowed_dirs = []
    result = await tool.execute(
        command=f"rm {victim}",
        working_dir=str(victim_dir),
    )
    assert "outside the configured workspace" in result
    assert victim.exists(), "victim file must not have been deleted"


@pytest.mark.asyncio
async def test_exec_allows_working_dir_within_workspace(tmp_path):
    """A working_dir that is a subdirectory of the workspace is fine."""
    workspace = tmp_path / "workspace"
    subdir = workspace / "project"
    subdir.mkdir(parents=True)
    tool = ExecTool(working_dir=str(workspace), restrict_to_workspace=True, timeout=5)
    result = await tool.execute(command="echo ok", working_dir=str(subdir))
    assert "ok" in result["output"]
    assert "outside the configured workspace" not in result


@pytest.mark.asyncio
async def test_exec_allows_working_dir_equal_to_workspace(tmp_path):
    """Passing working_dir equal to the workspace root must be allowed."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tool = ExecTool(working_dir=str(workspace), restrict_to_workspace=True, timeout=5)
    result = await tool.execute(command="echo ok", working_dir=str(workspace))
    assert "ok" in result["output"]
    assert "outside the configured workspace" not in result


@pytest.mark.asyncio
async def test_exec_ignores_workspace_check_when_not_restricted(tmp_path):
    """Without restrict_to_workspace, the LLM may still choose any working_dir."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    tool = ExecTool(working_dir=str(workspace), restrict_to_workspace=False, timeout=5)
    result = await tool.execute(command="echo ok", working_dir=str(other))
    assert "ok" in result["output"]
    assert "outside the configured workspace" not in result


# --- rm deny 只拦「毁灭级」递归删除（/、/*、~、$HOME）；普通递归删除放行 ---


def test_guard_blocks_catastrophic_recursive_rm():
    tool = ExecTool()
    for cmd in ("rm -rf /", "rm -rf /*", "rm -rf ~", "rm -r ~/",
                "rm -rf $HOME", "sudo rm -rf /", "echo a; rm -rf /",
                "rm -rf / --no-preserve-root"):
        assert tool._guard_command(cmd, "/tmp") is not None, cmd


def test_guard_allows_ordinary_recursive_rm():
    """rm -r build、rm -rf /tmp/x 等常规清理属正常工作流，不再一刀切拦截。"""
    tool = ExecTool()
    for cmd in ("rm -r build", "rm -rf /tmp/x", "rm -fr dist",
                "rm --recursive node_modules", "rm -rf ~/cache/x",
                "rm -rf $HOME/.cache/pip"):
        assert tool._guard_command(cmd, "/tmp") is None, cmd


def test_guard_allows_non_recursive_rm():
    tool = ExecTool()
    for cmd in ("rm -f /tmp/worker_sock", "rm file.txt", "rm -f a.log b.log",
                "pkill -f worker_server.py 2>/dev/null; sleep 1; rm -f /tmp/worker_sock"):
        assert tool._guard_command(cmd, "/tmp") is None, cmd


def test_guard_deny_error_names_matched_fragment():
    """拦截信息标明命中片段，模型才能定位真正的问题部分。"""
    tool = ExecTool()
    result = tool._guard_command("rm -rf /", "/tmp")
    assert "rm -rf /" in result


def test_guard_rm_dash_in_filename_not_flag():
    """文件名里的连字符不是标志：rm my-archive.txt 不应误拦。"""
    tool = ExecTool()
    assert tool._guard_command("rm my-archive.txt", "/tmp") is None
    assert tool._guard_command("rm -f my-report.csv", "/tmp") is None


# --- extra_allowed_dirs：workspace 沉淀家在 restrict 模式下放行 ---


@pytest.mark.asyncio
async def test_exec_extra_dir_path_allowed(tmp_path):
    """restrict 模式下 extra_allowed_dirs 内的绝对路径应放行。"""
    project = tmp_path / "project"
    home = tmp_path / "sn_home"
    (home / "scripts").mkdir(parents=True)
    project.mkdir()
    tool = ExecTool(
        working_dir=str(project), restrict_to_workspace=True, timeout=5,
        extra_allowed_dirs=[str(home)],
    )
    result = await tool.execute(command=f"ls {home / 'scripts'}")
    assert "outside working dir" not in result


@pytest.mark.asyncio
async def test_exec_read_only_command_can_inspect_other_paths(tmp_path):
    """只读命令不受 workspace 路径锚点限制。"""
    project = tmp_path / "project"
    home = tmp_path / "sn_home"
    other = tmp_path / "other"
    for d in (project, home, other):
        d.mkdir()
    tool = ExecTool(
        working_dir=str(project), restrict_to_workspace=True,
        extra_allowed_dirs=[str(home)],
    )
    # pytest tmp_path 位于系统临时目录下，清空临时锚点以隔离测试锚点逻辑本身
    tool._temp_allowed_dirs = []
    target = other / "x.txt"
    target.write_text("external data", encoding="utf-8")
    result = await tool.execute(command=f"cat {target}")
    assert "external data" in result["output"]
    assert "outside working dir" not in result


# --- 系统临时目录默认放行：/tmp 重定向、临时克隆等高频合法用途不再被拦 ---


def test_guard_allows_safe_device_paths_in_restrict_mode(tmp_path):
    """/dev/null 等安全伪设备是标准 shell 用法，restrict 模式下放行。"""
    project = tmp_path / "project"
    project.mkdir()
    tool = ExecTool(working_dir=str(project), restrict_to_workspace=True)
    assert tool._guard_command("pkill -f x 2>/dev/null; echo ok", str(project)) is None
    # 磁盘设备写入仍由 deny 清单兜底
    assert tool._guard_command("echo x >/dev/sda", str(project)) is not None


def test_guard_allows_tmp_paths_in_restrict_mode(tmp_path):
    """真实 run 实证场景：git clone 到 /tmp + 输出重定向到 /tmp 应放行。"""
    project = tmp_path / "project"
    project.mkdir()
    tool = ExecTool(working_dir=str(project), restrict_to_workspace=True)
    with patch("sn_agent.utils.network.socket.getaddrinfo", _fake_resolve_public):
        for cmd in (
            "git clone --depth 1 https://github.com/example/project /tmp/project_sparse"
            " >/tmp/project_sparse.out 2>/tmp/project_sparse.err",
            "cat /tmp/project_sparse.err",
            "rm -rf /tmp/project_sparse",
        ):
            assert tool._guard_command(cmd, str(project)) is None, cmd


@pytest.mark.asyncio
async def test_exec_allows_tmp_as_working_dir(tmp_path):
    """restrict 模式下 /tmp 可作为 working_dir。"""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tool = ExecTool(working_dir=str(workspace), restrict_to_workspace=True, timeout=5)
    result = await tool.execute(command="echo ok", working_dir="/tmp")
    assert "ok" in result["output"]
    assert "outside the configured workspace" not in result


@pytest.mark.asyncio
async def test_exec_extra_dir_as_working_dir(tmp_path):
    """extra_allowed_dirs 目录可以作为 working_dir。"""
    project = tmp_path / "project"
    home = tmp_path / "sn_home"
    project.mkdir()
    home.mkdir()
    tool = ExecTool(
        working_dir=str(project), restrict_to_workspace=True, timeout=5,
        extra_allowed_dirs=[str(home)],
    )
    result = await tool.execute(command="echo ok", working_dir=str(home))
    assert "ok" in result["output"]
    assert "outside the configured workspace" not in result


class TestSystemPathReferences:
    """标准系统目录始终允许被引用：agent 本就能按名字执行其中程序，拦绝对路径纯属摩擦。"""

    def _tool(self, tmp_path):
        from sn_agent.tools.implementations.shell import ExecTool
        return ExecTool(working_dir=str(tmp_path), restrict_to_workspace=True)

    def test_system_bin_allowed(self, tmp_path):
        tool = self._tool(tmp_path)
        for cmd in (
            "ls -l /opt/homebrew/bin/frotz",          # 符号链接(resolve 会指向 Cellar)
            "ls /opt/homebrew/bin/*frotz",
            "/usr/bin/python3 --version",
            "ls /bin/sh",
            "ls /usr/share/zoneinfo",
        ):
            assert tool._guard_command(cmd, str(tmp_path)) is None, cmd

    def test_non_system_paths_are_allowed_for_read_only_commands(self, tmp_path):
        tool = self._tool(tmp_path)
        for cmd in (
            "ls /Users/someone/Desktop",
            "ls /opt/homebrew/Cellar",   # 实际存放目录不在白名单，范围更紧
            "cat /Volumes/external/x",
        ):
            assert tool._guard_command(cmd, str(tmp_path)) is None, cmd

    def test_prefix_lookalike_is_allowed_only_because_command_is_read_only(self, tmp_path):
        tool = self._tool(tmp_path)
        assert tool._guard_command("ls /usr/binfoo/secret", str(tmp_path)) is None

    def test_destructive_still_denied_in_system_dirs(self, tmp_path):
        # 白名单只放行「引用」，毁灭级命令仍由 deny 清单兜底
        tool = self._tool(tmp_path)
        assert "dangerous pattern" in (tool._guard_command("rm -rf /", str(tmp_path)) or "")


def test_guard_allows_read_only_commands_outside_workspace(tmp_path):
    tool = ExecTool(working_dir=str(tmp_path), restrict_to_workspace=True)
    commands = (
        "cat /Users/other/run.log",
        "head -50 /var/log/system.log | tail -10",
        "rg -n error /Users/other/project",
        "find /Users/other/project -type f -maxdepth 3",
        "stat /Users/other/project/file.txt",
        "sed -n '1,20p' /Users/other/project/file.txt",
        "awk '{print $1}' /Users/other/project/file.txt",
        "git -C /Users/other/project status --short",
        "git -C /Users/other/project diff -- README.md",
        "git -C /Users/other/project branch --show-current",
        "git -C /Users/other/project tag --list",
        "unzip -l /Users/other/archive.zip",
        "cd /Users/other/project && rg TODO .",
    )
    for command in commands:
        assert tool._guard_command(command, str(tmp_path)) is None, command


def test_guard_allows_read_only_external_search_with_output_separators(tmp_path):
    """Output-only echo/printf separators must not turn inspection into a write."""
    tool = ExecTool(working_dir=str(tmp_path), restrict_to_workspace=True)
    commands = (
        "find /Users/other -name 'sample*.c' 2>/dev/null | head; echo ===",
        "cd /Users/other/.sn_agent/workspace/scripts && cat sample2.c; "
        "printf '%s\\n' ====; ls | grep -i sample",
    )
    for command in commands:
        assert tool._guard_command(command, str(tmp_path)) is None, command


def test_guard_keeps_external_write_commands_restricted(tmp_path):
    tool = ExecTool(working_dir=str(tmp_path), restrict_to_workspace=True)
    commands = (
        "rm /Users/other/file.txt",
        "mv /Users/other/a /Users/other/b",
        "cp README.md /Users/other/README.md",
        "sed -i '' 's/a/b/' /Users/other/file.txt",
        "find /Users/other/project -type f -delete",
        "find /Users/other/project -type f -fprint /Users/other/results.txt",
        "git -C /Users/other/project branch new-branch",
        "git -C /Users/other/project tag v1.0",
        "git -C /Users/other/project diff --output=/Users/other/diff.txt",
        "unzip /Users/other/archive.zip -d /Users/other/output",
        "sort /Users/other/input.txt -o /Users/other/output.txt",
        "sort --compress-program=/Users/other/filter /Users/other/input.txt",
        "tar -tf /Users/other/archive.tar --use-compress-program=/Users/other/filter",
        "rg --pre 'rm /Users/other/file.txt' pattern /Users/other/project",
        "cat README.md > /Users/other/README.md",
        "cat README.md | tee /Users/other/README.md",
    )
    for command in commands:
        error = tool._guard_command(command, str(tmp_path))
        assert error is not None and "outside working dir" in error, command


def test_guard_resolves_parent_paths_after_a_leading_cd(tmp_path):
    # learn4: `cd …/scripts && python3 x.py > ../work1.log` writes inside the workspace.
    tool = ExecTool(working_dir=str(tmp_path), restrict_to_workspace=True)
    (tmp_path / "scripts").mkdir()
    assert tool._guard_command(f"cd {tmp_path}/scripts && python3 x.py > ../work1.log", str(tmp_path)) is None
    assert tool._guard_command("cd scripts && python3 x.py > ../work1.log", str(tmp_path)) is None
    error = tool._guard_command("cd /Users/other/a && python3 x.py > ../work1.log", str(tmp_path))
    assert error is not None and "outside working dir" in error


def test_guard_blocks_state_changing_hostname_command(tmp_path):
    tool = ExecTool(working_dir=str(tmp_path), restrict_to_workspace=True)
    error = tool._guard_command("hostname new-hostname", str(tmp_path))
    assert error is not None and "dangerous pattern" in error


def test_exec_schema_describes_the_configured_default_deadline(tmp_path):
    configured = ExecTool(working_dir=str(tmp_path), timeout=60)
    unlimited = ExecTool(working_dir=str(tmp_path), timeout=None)

    configured_schema = configured.to_schema()["function"]
    unlimited_schema = unlimited.to_schema()["function"]
    assert "default process-lifetime deadline is 60s" in configured_schema["description"]
    assert "configured 60s deadline" in configured_schema["parameters"]["properties"]["timeout"]["description"]
    assert "No default process-lifetime deadline" in unlimited_schema["description"]
    assert "no deadline for tty=true or stdin_open=true" in configured_schema["parameters"]["properties"]["timeout"]["description"]
    capped = ExecTool(timeout=6000).to_schema()["function"]
    assert "deadline is 600s" in capped["description"]


@pytest.mark.parametrize("interaction", [{"stdin_open": True}, {"tty": True}])
async def test_interactive_exec_survives_configured_timeout_and_keeps_same_process(interaction):
    tool = ExecTool(timeout=1)
    try:
        started = await tool.execute(
            command="while read line; do printf 'received:%s\\n' \"$line\"; done",
            yield_time_ms=0, **interaction,
        )
        process_id = started["process_id"]
        # The old default would kill this session while it waits for user input.
        after_deadline = await tool.kernel.poll(process_id, wait=1.2)
        assert after_deadline["status"] == "running"
        assert after_deadline["timed_out"] is False
        reply = await tool.kernel.write(process_id, "ping\n", wait=0.2)
        assert reply["process_id"] == process_id
        assert reply["status"] == "running"
        assert "received:ping" in reply["output"]
    finally:
        await tool.aclose()


@pytest.mark.parametrize("options, kind", [
    ({}, "wall"),
    ({"stdin_open": True, "timeout": 1}, "wall"),
    ({"tty": True, "timeout": 1}, "wall"),
    ({"stdin_open": True, "idle_timeout": 1}, "idle"),
])
async def test_exec_preserves_noninteractive_default_and_explicit_deadlines(options, kind):
    tool = ExecTool(timeout=1)
    try:
        result = await tool.execute(command="sleep 10", yield_time_ms=0, **options)
        result = await tool.kernel.poll(result["process_id"], wait=2)
        assert result["status"] == "exited"
        assert result["timed_out"] is True
        assert result["timeout_kind"] == kind
    finally:
        await tool.aclose()


def test_compound_read_only_guard_explains_how_to_avoid_false_positive(tmp_path):
    tool = ExecTool(working_dir=str(tmp_path), restrict_to_workspace=True)
    result = tool._guard_command(
        "for f in $(grep -rl needle /Users/other); do echo $f; done",
        str(tmp_path),
    )

    assert result is not None
    assert "prevented read-only classification" in result
    assert "tools.allowedDirs" in result


def test_guard_ignores_paths_inside_heredoc_bodies(tmp_path):
    """真实故障 20260903-170516：22 次误拦，13 次来自 heredoc 体内的 Python 代码。

    ``python3 - <<'EOF' ... EOF`` 的正文是喂给解释器的**程序输入**，不是 shell 的
    路径操作数。护栏在整条命令串上做正则扫描，于是把代码里的字符串字面量
    （``if '/.git' in root``、``'/kungfu/class/gaibang/jian.c'``）当成绝对路径拦下。

    跳过 heredoc 体不削弱对真实操作数的检查：``cd`` 目标、命令行上的文件参数都在
    体外，照常校验。
    """

    tool = ExecTool(
        working_dir=str(tmp_path),
        restrict_to_workspace=True,
        extra_allowed_dirs=["/Users/demo/.sn_agent"],
    )

    allowed = (
        "cd /Users/demo/.sn_agent/workspace/src && python3 - <<'EOF'\n"
        "import os\n"
        "for root, dirs, files in os.walk('.'):\n"
        "    if '/.git' in root:\n"
        "        continue\n"
        "    print('/kungfu/class/gaibang/jian.c')\n"
        "EOF"
    )
    assert tool._guard_command(allowed, str(tmp_path)) is None, (
        "heredoc 体内的字符串字面量不是路径操作数"
    )

    # 体外的真实越界路径必须照常拦截
    blocked = (
        "cat /Users/other/secret.txt && python3 - <<'EOF'\n"
        "print('hi')\n"
        "EOF"
    )
    assert tool._guard_command(blocked, str(tmp_path)) is not None, (
        "heredoc 之外的真实越界路径不得被放过"
    )


def test_parent_relative_paths_resolve_against_the_same_anchors(tmp_path):
    """`../` 按 cwd 解析后走锚点检查，不再按字面量一刀切。

    此前 `if "../" in cmd` 直接拦，完全绕过 tools.allowedDirs：同一个目标写成
    绝对路径就通过、写成 `../` 就被拦，模型只能反复改写命令。
    """
    project = tmp_path / "workspace" / "project"
    sibling = tmp_path / "workspace" / "backup"
    project.mkdir(parents=True)
    sibling.mkdir()
    tool = ExecTool(
        working_dir=str(project),
        restrict_to_workspace=True,
        extra_allowed_dirs=[str(tmp_path / "workspace")],
    )

    for command in (
        "cp build.log ../backup/",
        "mkdir -p ../backup/nested",
        "python3 ../tool.py",
        "make -C ../backup",
        "cp a.txt ./sub/../b.txt",
    ):
        assert tool._guard_command(command, str(project)) is None, command


def test_parent_relative_escape_past_every_anchor_is_still_blocked(tmp_path):
    project = tmp_path / "workspace" / "project"
    project.mkdir(parents=True)
    tool = ExecTool(
        working_dir=str(project),
        restrict_to_workspace=True,
        extra_allowed_dirs=[str(tmp_path / "workspace")],
    )

    # 目标必须逃出**全部**锚点。tmp_path 位于系统临时目录下，而临时目录本身
    # 是锚点之一，所以「只退两级」的路径仍在放行范围内——用绝对逃逸目标断言。
    for command in (
        "cp a.txt ../../../../../../../../etc/passwd",
        "mkdir -p ../../../../../../../../evil",
        "python3 ../../../../../../../../usr/local/share/x.py",
    ):
        error = tool._guard_command(command, str(project))
        assert error is not None and "outside working dir" in error, command


def test_heredoc_body_relative_paths_are_input_not_operands(tmp_path):
    project = tmp_path / "workspace" / "project"
    project.mkdir(parents=True)
    tool = ExecTool(
        working_dir=str(project),
        restrict_to_workspace=True,
        extra_allowed_dirs=[str(tmp_path / "workspace")],
    )

    command = "python3 - <<'EOF'\nif '../../../etc/passwd' in path:\n    pass\nEOF"
    assert tool._guard_command(command, str(project)) is None
