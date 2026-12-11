"""Shell execution tool."""

import asyncio
import os
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from loguru import logger

from sn_agent.config.paths import get_media_dir
from sn_agent.runtime.execution_kernel import ExecutionKernel
from sn_agent.tools.base import Tool, tool_parameters
from sn_agent.tools.implementations.sandbox import wrap_command
from sn_agent.tools.schema import BooleanSchema, IntegerSchema, StringSchema, tool_parameters_schema

_IS_WINDOWS = sys.platform == "win32"

# shell 执行的默认危险命令拦截清单
DEFAULT_DENY_PATTERNS = [
    # 只拦「毁灭级」递归删除：目标为 /、/*、~ 或 $HOME 本身。
    # 普通递归删除（rm -r build、rm -rf /tmp/x）是常规工作流，
    # 越界的绝对路径由 restrict_to_workspace 的锚点检查兜底，不在此一刀切
    # （真实 run 实证：一刀切拦递归删除导致任务中断且模型无法自我纠正）。
    r"\brm\s+[^|;&]*(?:--recursive|-[a-z]*r[a-z]*)\s+(?:[^\s|;&]+\s+)*"
    r"['\"]?(?:/\*|~/|\$\{?home\}?/?|/|~)['\"]?\s*(?:$|[;&|\s])",
    r"\bdel\s+/[fq]\b",              # del /f, del /q
    r"\brmdir\s+/s\b",               # rmdir /s
    r"(?:^|[;&|]\s*)format\b",       # format (as standalone command only)
    r"\b(mkfs|diskpart)\b",          # disk operations
    r"\bdd\s+if=",                   # dd
    r">\s*/dev/sd",                  # write to disk
    r"\b(shutdown|reboot|poweroff)\b",  # system power
    r"(?:^|[;&|]\s*)hostname\s+(?!-)\S+",  # changing the system hostname
    r":\(\)\s*\{.*\};\s*:",          # fork bomb
]

# restrict_to_workspace 下始终放行的安全伪设备（标准 shell 用法，如 2>/dev/null）；
# 磁盘设备写入由 deny 清单的 >/dev/sd 兜底
_SAFE_DEVICE_PATHS = frozenset({
    "/dev/null", "/dev/stdin", "/dev/stdout", "/dev/stderr",
    "/dev/tty", "/dev/zero", "/dev/random", "/dev/urandom",
})

# 标准系统二进制目录：始终允许被**引用**。
# 这些目录里的程序 agent 本来就能按名字直接执行（PATH 查找不经过本护栏），
# 却因为写成绝对路径而被拦——纯粹的摩擦，没有安全收益。真实 run 实证：
# 连 `command -v frotz || ls /opt/homebrew/bin/*frotz` 这种只读探测都被连拦两次，
# agent 白耗步数绕路。目录均为 root 所有，写入需 sudo；毁灭级命令另由 deny 清单兜底。
_SYSTEM_PATH_PREFIXES = (
    "/bin", "/sbin", "/usr/bin", "/usr/sbin", "/usr/local/bin", "/usr/local/sbin",
    "/usr/share", "/usr/lib", "/opt/homebrew/bin", "/opt/homebrew/sbin",
    "/opt/local/bin", "/Library/Frameworks", "/System/Library",
)

_READ_ONLY_COMMANDS = frozenset({
    "awk", "basename", "cat", "cmp", "column", "comm", "cut", "date", "df", "diff",
    "dir", "dirname", "du", "echo", "env", "expand", "file", "find", "fmt", "fold", "git",
    "grep", "groups", "head", "hostname", "id", "jq", "less", "ls", "md5",
    "md5sum", "more", "nl", "od", "paste", "pgrep", "printenv", "ps", "pwd",
    "printf", "readlink", "realpath", "rg", "sed", "shasum", "sha1sum", "sha256sum",
    "sort", "stat", "strings", "tail", "tar", "tr", "type", "uname", "unexpand",
    "uniq", "unzip", "wc", "whereis", "which", "who", "whoami", "zipinfo",
})
_MUTATING_FIND_OPTIONS = frozenset({
    "-delete", "-exec", "-execdir", "-fls", "-fprint", "-fprint0", "-fprintf",
    "-ok", "-okdir",
})
_READ_ONLY_GIT_SUBCOMMANDS = frozenset({
    "blame", "branch", "cat-file", "diff", "diff-tree", "for-each-ref", "grep",
    "log", "ls-files", "ls-tree", "merge-base", "name-rev", "rev-list", "rev-parse",
    "shortlog", "show", "show-ref", "status", "tag", "version", "whatchanged",
})
_SAFE_OUTPUT_TARGETS = frozenset({
    "/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty",
})

# 含 `..` 的相对路径操作数：`../x`、`./a/../b`、`a/..`。命令分隔符与引号作为边界，
# 与 _extract_absolute_paths 的取值口径保持一致。
_PARENT_RELATIVE_RE = re.compile(
    r"""(?:^|[\s|>'"=])((?:\.\.[\\/][^\s"'>;|<]*)|(?:[^\s"'>;|<]*[\\/]\.\.(?:[\\/][^\s"'>;|<]*)?))"""
)


def _is_system_path(path: Path) -> bool:
    """路径是否位于标准系统目录（始终放行引用；避免 /usr/binfoo 这类前缀误配）。"""
    text = str(path)
    return any(
        text == prefix or text.startswith(prefix + "/")
        for prefix in _SYSTEM_PATH_PREFIXES
    )


def _strip_heredoc_bodies(command: str) -> str:
    """去掉 ``<<TAG`` / ``<<'TAG'`` 之后直到定界行的正文。

    保留 heredoc 之前与之后的 shell 文本，因此真实的路径操作数（cd 目标、文件参数、
    重定向目标）仍会被检查；被去掉的只是喂给解释器的程序输入。
    """

    match = re.search(r"<<-?\s*([\"\']?)([A-Za-z_][A-Za-z0-9_]*)\1", command)
    if match is None:
        return command
    tag = match.group(2)
    rest = command[match.end():]
    lines = rest.split("\n")
    for index, line in enumerate(lines):
        if line.strip() == tag:
            # 正文丢弃，定界行之后的内容继续参与扫描（可能还有别的 heredoc）
            return (
                command[:match.start()]
                + " "
                + _strip_heredoc_bodies("\n".join(lines[index + 1:]))
            )
    # 没有闭合定界行：正文一直到命令末尾
    return command[:match.start()]


@tool_parameters(
    tool_parameters_schema(
        command=StringSchema("The shell command to execute"),
        working_dir=StringSchema("Optional working directory for the command"),
        timeout=IntegerSchema(
            description=(
                "Optional total process lifetime in seconds. When omitted, tty=true or "
                "stdin_open=true has no deadline; other commands use the configured default."
            ),
            minimum=1,
            maximum=600,
            nullable=True,
        ),
        idle_timeout=IntegerSchema(
            description="Optional inactivity limit in seconds, renewed by stdin/stdout activity.",
            minimum=1,
            maximum=600,
            nullable=True,
        ),
        yield_time_ms=IntegerSchema(
            10000,
            description=(
                "Initial wait in milliseconds (default 10000). A running command keeps its "
                "process_id; continue or poll it with write_stdin. This is not a timeout. "
                "Values outside 0..30000 are normalized to that safe range."
            ),
            minimum=0,
            maximum=30000,
        ),
        stdin_open=BooleanSchema(
            description="Keep pipe stdin open for later writes. Defaults to tty; otherwise stdin gets EOF.",
            nullable=True,
        ),
        tty=BooleanSchema(
            description="Run the command through a pseudo-terminal when supported.",
            nullable=True,
        ),
        required=["command"],
    )
)
class ExecTool(Tool):
    """Tool to execute shell commands."""

    def __init__(
        self,
        timeout: int | None = None,
        working_dir: str | None = None,
        deny_patterns: list[str] | None = None,
        allow_patterns: list[str] | None = None,
        restrict_to_workspace: bool = False,
        sandbox: str = "",
        path_append: str = "",
        allowed_env_keys: list[str] | None = None,
        extra_allowed_dirs: list[str] | None = None,
        kernel: ExecutionKernel | None = None,
        owns_kernel: bool | None = None,
        watch_dir: str | None = None,
    ):
        self.timeout = timeout
        # learn5 钓鱼：Agent 自写的客户端每次重写全量日志，工作区涨到 4.4 GB 仍无人察觉。
        self.watch_dir = watch_dir
        self._warned_files: set[str] = set()
        self.working_dir = working_dir
        self.sandbox = sandbox
        # restrict_to_workspace 下额外放行的目录锚点（如跨项目 workspace 沉淀家）
        self.extra_allowed_dirs = [
            Path(d).expanduser().resolve() for d in (extra_allowed_dirs or [])
        ]
        # 系统临时目录默认放行：/tmp 重定向、临时克隆等是高频合法用途，
        # 拦截只会催生绕过行为（真实 run 实证 3 连拦且模型无法定位原因）
        self._temp_allowed_dirs = [Path(tempfile.gettempdir()).resolve()]
        if not _IS_WINDOWS:
            self._temp_allowed_dirs.append(Path("/tmp").resolve())
        self.deny_patterns = deny_patterns or DEFAULT_DENY_PATTERNS
        self.allow_patterns = allow_patterns or []
        self.restrict_to_workspace = restrict_to_workspace
        self.path_append = path_append
        self.allowed_env_keys = allowed_env_keys or []
        self.kernel = kernel or ExecutionKernel()
        self._owns_kernel = (kernel is None) if owns_kernel is None else owns_kernel

    @property
    def name(self) -> str:
        return "exec"

    _MAX_TIMEOUT = 600
    _MAX_OUTPUT = 10_000

    @property
    def description(self) -> str:
        deadline = (
            "No default process-lifetime deadline is configured."
            if self.timeout is None
            else (
                "For noninteractive commands, the configured default process-lifetime deadline "
                f"is {min(self.timeout, self._MAX_TIMEOUT)}s; pass timeout to override it."
            )
        )
        return (
            "Execute a shell command and return its output. "
            "Prefer read_file/write_file/edit_file over cat/echo/sed, "
            "and grep/glob over shell find/grep. "
            "Use noninteractive flags only for actions the user has authorized. "
            "All commands use managed processes: wait up to 10s by default, then return "
            "output and a process_id if still running. Continue with write_stdin. "
            "Set tty=true for terminal interaction or stdin_open=true for pipe interaction. "
            "These interactive processes have no total lifetime limit unless you explicitly set timeout. "
            f"{deadline} Output is paged; has_more_output means poll again. "
            # Experiments run side by side on one machine: `pkill -f grind4.py` in one run can hit
            # another run's script of the same name, and /tmp logs collide the same way.
            "Stop a process you started with write_stdin terminate=true on its process_id, not pkill/killall "
            "by name (other runs on this machine may use the same script names); keep logs and scratch "
            "files in your workspace, not /tmp."
        )

    def to_schema(self) -> dict[str, Any]:
        schema = super().to_schema()
        function = schema.get("function", {})
        parameters = function.get("parameters", {})
        timeout_schema = parameters.get("properties", {}).get("timeout")
        if isinstance(timeout_schema, dict):
            timeout_schema["description"] = (
                "Optional total process lifetime in seconds; omitted uses no deadline."
                if self.timeout is None
                else (
                    "Optional total process lifetime in seconds; omitted means no deadline for "
                    "tty=true or stdin_open=true, while other commands use the configured "
                    f"{min(self.timeout, self._MAX_TIMEOUT)}s deadline."
                )
            )
        return schema

    @property
    def exclusive(self) -> bool:
        return True

    @property
    def result_kind(self) -> str:
        return "process"

    def cast_params(self, params: dict[str, Any]) -> dict[str, Any]:
        params = super().cast_params(params)
        wait = params.get("yield_time_ms")
        if wait is None:
            params = {**params, "yield_time_ms": 10000}
        elif isinstance(wait, int) and not isinstance(wait, bool):
            # ``yield_time_ms`` controls only how long this tool call waits
            # before yielding a managed process handle; it does not change
            # process lifetime or command semantics.  Normalizing harmless
            # model overshoots avoids rejecting the whole command before it
            # starts (a repeated 60000-vs-30000 failure in real trajectories).
            params = {**params, "yield_time_ms": min(30000, max(0, wait))}
        return params

    async def execute(
        self, command: str, working_dir: str | None = None,
        timeout: int | None = None, yield_time_ms: int | None = 10000,
        tty: bool | None = None, stdin_open: bool | None = None,
        idle_timeout: int | None = None, **kwargs: Any,
    ) -> Any:
        cwd = working_dir or self.working_dir or os.getcwd()

        read_only_command = self._is_read_only_command(command)

        # Prevent an LLM-supplied working_dir from escaping the configured
        # workspace when restrict_to_workspace is enabled (#2826). Without
        # this, a caller can pass working_dir="/etc" and then all absolute
        # paths under /etc would pass the _guard_command check that anchors
        # on cwd.
        if self.restrict_to_workspace and self.working_dir:
            try:
                requested = Path(cwd).expanduser().resolve()
                workspace_root = Path(self.working_dir).expanduser().resolve()
            except Exception:
                return "Error: working_dir could not be resolved"
            roots = [workspace_root, *self.extra_allowed_dirs, *self._temp_allowed_dirs]
            if (
                not read_only_command
                and not any(requested == r or r in requested.parents for r in roots)
            ):
                return "Error: working_dir is outside the configured workspace"

        guard_error = self._guard_command(command, cwd)
        if guard_error:
            return guard_error

        if self.sandbox:
            if _IS_WINDOWS:
                logger.warning(
                    "Sandbox '{}' is not supported on Windows; running unsandboxed",
                    self.sandbox,
                )
            else:
                workspace = self.working_dir or cwd
                command = wrap_command(self.sandbox, command, workspace, cwd)
                cwd = str(Path(workspace).resolve())

        # Interactive sessions must survive goal reviews and long-running work.
        # Only an explicit per-call timeout gives them a total lifetime limit.
        interactive = bool(tty or stdin_open)
        effective_timeout = timeout if timeout is not None else (None if interactive else self.timeout)
        if effective_timeout is not None:
            effective_timeout = min(effective_timeout, self._MAX_TIMEOUT)
        yield_time_ms = 10000 if yield_time_ms is None else yield_time_ms
        env = self._build_env()
        env["PYTHONUNBUFFERED"] = "1"

        if self.path_append:
            if _IS_WINDOWS:
                env["PATH"] = env.get("PATH", "") + ";" + self.path_append
            else:
                command = f'export PATH="$PATH:{self.path_append}"; {command}'

        try:
            async def spawn() -> asyncio.subprocess.Process:
                if tty:
                    return await self._spawn(command, cwd, env, tty=True)
                return await self._spawn(command, cwd, env)

            result = await self.kernel.start(
                command,
                spawn,
                yield_time=yield_time_ms / 1000,
                timeout=idle_timeout,
                wall_timeout=effective_timeout,
                stdin_open=bool(tty) if stdin_open is None else stdin_open,
                process_group=not _IS_WINDOWS,
                max_output=self._MAX_OUTPUT,
            )
        except Exception as e:
            return f"Error executing command: {str(e)}"
        notice = self._large_file_notice()
        if notice and isinstance(result, dict):
            result["notice"] = notice
        return result

    _LARGE_FILE_BYTES = 200 * 1024 * 1024

    def _large_file_notice(self) -> str | None:
        """Name workspace files that newly grew past 200 MB; each file is reported once."""
        if not self.watch_dir:
            return None
        big = []
        for path in Path(self.watch_dir).rglob("*"):
            try:
                size = path.stat().st_size if path.is_file() else 0
            except OSError:
                continue
            if size > self._LARGE_FILE_BYTES and str(path) not in self._warned_files:
                self._warned_files.add(str(path))
                big.append(f"{path.relative_to(self.watch_dir)}（{size // 2**20} MB）")
        if not big:
            return None
        return ("工作区有文件超过 200 MB：" + "、".join(big)
                + "。通常是脚本反复重写或无限追加日志，读写会越来越慢；请检查写法，并删除或截断不再需要的文件。")

    @staticmethod
    async def _spawn(
        command: str, cwd: str, env: dict[str, str], *, tty: bool = False,
    ) -> asyncio.subprocess.Process:
        """Launch *command* in a platform-appropriate shell."""
        if _IS_WINDOWS:
            comspec = env.get("COMSPEC", os.environ.get("COMSPEC", "cmd.exe"))
            return await asyncio.create_subprocess_exec(
                comspec, "/c", command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=env,
            )
        bash = shutil.which("bash") or "/bin/bash"
        if tty and (script := shutil.which("script")):
            if sys.platform == "darwin":
                argv = (script, "-q", "/dev/null", bash, "-l", "-c", command)
            else:
                shell_command = f"{shlex.quote(bash)} -l -c {shlex.quote(command)}"
                argv = (script, "-q", "-e", "-c", shell_command, "/dev/null")
            return await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=cwd,
                env=env,
                start_new_session=True,
            )
        return await asyncio.create_subprocess_exec(
            bash, "-l", "-c", command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=env,
            start_new_session=True,
        )
    def _build_env(self) -> dict[str, str]:
        """Build a minimal environment for subprocess execution.

        On Unix, only HOME/LANG/TERM are passed; ``bash -l`` sources the
        user's profile which sets PATH and other essentials.

        On Windows, ``cmd.exe`` has no login-profile mechanism, so a curated
        set of system variables (including PATH) is forwarded.  API keys and
        other secrets are still excluded.
        """
        if _IS_WINDOWS:
            sr = os.environ.get("SYSTEMROOT", r"C:\Windows")
            env = {
                "SYSTEMROOT": sr,
                "COMSPEC": os.environ.get("COMSPEC", f"{sr}\\system32\\cmd.exe"),
                "USERPROFILE": os.environ.get("USERPROFILE", ""),
                "HOMEDRIVE": os.environ.get("HOMEDRIVE", "C:"),
                "HOMEPATH": os.environ.get("HOMEPATH", "\\"),
                "TEMP": os.environ.get("TEMP", f"{sr}\\Temp"),
                "TMP": os.environ.get("TMP", f"{sr}\\Temp"),
                "PATHEXT": os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD"),
                "PATH": os.environ.get("PATH", f"{sr}\\system32;{sr}"),
                "APPDATA": os.environ.get("APPDATA", ""),
                "LOCALAPPDATA": os.environ.get("LOCALAPPDATA", ""),
                "ProgramData": os.environ.get("ProgramData", ""),
                "ProgramFiles": os.environ.get("ProgramFiles", ""),
                "ProgramFiles(x86)": os.environ.get("ProgramFiles(x86)", ""),
                "ProgramW6432": os.environ.get("ProgramW6432", ""),
                "PYTHONUTF8": os.environ.get("PYTHONUTF8", "1"),
                "PYTHONIOENCODING": os.environ.get("PYTHONIOENCODING", "utf-8"),
            }
            for key in self.allowed_env_keys:
                val = os.environ.get(key)
                if val is not None:
                    env[key] = val
            if os.environ.get("SN_WIRE_LOG"):
                env.update({key: os.environ[key] for key in ("SN_WIRE_LOG", "SN_WIRE_KEEP") if key in os.environ})
                if os.environ.get("SN_WIRE_PATH"):
                    env["PYTHONPATH"] = os.pathsep.join(
                        p for p in (os.environ["SN_WIRE_PATH"], env.get("PYTHONPATH")) if p
                    )
            return env
        home = os.environ.get("HOME", "/tmp")
        env = {
            "HOME": home,
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "TERM": os.environ.get("TERM", "dumb"),
        }
        for key in self.allowed_env_keys:
            val = os.environ.get(key)
            if val is not None:
                env[key] = val
        if os.environ.get("SN_WIRE_LOG"):
            # World memory N2: python clients started here log their game traffic (wire/sitecustomize.py).
            env.update({key: os.environ[key] for key in ("SN_WIRE_LOG", "SN_WIRE_KEEP")})
            env["PYTHONPATH"] = os.pathsep.join(p for p in (os.environ["SN_WIRE_PATH"], env.get("PYTHONPATH")) if p)
        return env

    def _guard_command(self, command: str, cwd: str) -> str | None:
        """Best-effort safety guard for potentially destructive commands."""
        cmd = command.strip()
        lower = cmd.lower()

        for pattern in self.deny_patterns:
            match = re.search(pattern, lower)
            if match:
                # 标明命中的片段，让模型能定位并修正真正的问题部分
                return (
                    "Error: Command blocked by safety guard "
                    f"(dangerous pattern: {match.group(0).strip()!r})"
                )

        if self.allow_patterns:
            if not any(re.search(p, lower) for p in self.allow_patterns):
                return "Error: Command blocked by safety guard (not in allowlist)"

        from sn_agent.utils.network import contains_internal_url
        if contains_internal_url(cmd):
            return "Error: Command blocked by safety guard (internal/private URL detected)"

        if self.restrict_to_workspace:
            # Explicitly read-only shell programs may inspect any local path.
            # Deny patterns, custom allowlists and internal-network checks have
            # already run above; commands with write effects continue through
            # the path-anchor checks below.
            if self._is_read_only_command(cmd):
                return None

            cwd_path = Path(cwd).resolve()

            # 含 `..` 的相对路径按 cwd 解析后走**同一套锚点检查**，而不是按字面量
            # 一刀切。此前 `if "../" in cmd` 直接拦，完全绕过 tools.allowedDirs：
            # 从 <project> 出发的 `../` 落在已放行的父目录里，同一个目标写成绝对
            # 路径就通过、写成 `../` 就被拦——纯摩擦、零安全收益（真实 run 实证：
            # 模型只能反复改写命令）。解析后越界的仍然拦，边界没有放宽。
            candidates = list(self._extract_absolute_paths(cmd))
            # `cd <dir> && … > ../x.log` writes under <dir>/..; resolving `../` from the exec cwd
            # blocked in-workspace writes (learn4 裁衣 ×4). Only a leading cd is followed.
            lead = re.match(r"\s*cd\s+([^\s;&|]+)\s*&&", cmd)
            base = (cwd_path / os.path.expanduser(lead.group(1).strip("'\""))).resolve() if lead else cwd_path
            candidates += [
                str((base / relative).resolve())
                for relative in self._extract_parent_relative_paths(cmd)
            ]
            for raw in candidates:
                try:
                    expanded = os.path.expandvars(raw.strip())
                    if expanded in _SAFE_DEVICE_PATHS or expanded.startswith("/dev/fd/"):
                        continue
                    literal = Path(expanded).expanduser()
                    p = literal.resolve()
                    # 系统路径按**字面量**也放行：Homebrew 的 /opt/homebrew/bin/frotz
                    # 是符号链接，resolve() 会指到 /opt/homebrew/Cellar/… 而落到白名单外
                    # （实证：`ls -l /opt/homebrew/bin/frotz` 仍被拦）。字面量命中即可，
                    # Cellar 等实际存放目录本身不进白名单，范围更紧。
                    if _is_system_path(literal):
                        continue
                except Exception:
                    continue

                media_path = get_media_dir().resolve()
                anchors = [
                    cwd_path, media_path,
                    *self.extra_allowed_dirs, *self._temp_allowed_dirs,
                ]
                if (
                    p.is_absolute()
                    and not _is_system_path(p)
                    and not any(
                        p == anchor or anchor in p.parents for anchor in anchors
                    )
                ):
                    # 标明越界路径，避免模型反复修改命令的错误部分
                    compound_hint = (
                        " Compound shell syntax prevented read-only classification; use the "
                        "dedicated grep/read tools or add the directory to tools.allowedDirs."
                        if any(marker in cmd for marker in ("$(", "`", "<(")) else ""
                    )
                    return (
                        "Error: Command blocked by safety guard "
                        f"(path outside working dir: {raw.strip()}).{compound_hint}"
                    )

        return None

    @classmethod
    def _is_read_only_command(cls, command: str) -> bool:
        """Conservatively classify shell commands whose effects are output-only."""

        if not command.strip() or any(marker in command for marker in ("$(", "`", "<(", ">(")):
            return False
        try:
            lexer = shlex.shlex(
                command,
                posix=not _IS_WINDOWS,
                punctuation_chars=";&|<>",
            )
            lexer.whitespace_split = True
            tokens = list(lexer)
        except ValueError:
            return False
        if not tokens:
            return False

        segments: list[list[str]] = [[]]
        index = 0
        while index < len(tokens):
            token = tokens[index]
            if token in {"&&", "||", ";", "|", "&"}:
                if segments[-1]:
                    segments.append([])
                index += 1
                continue
            if token in {">", ">>"}:
                target_index = index + 1
                if segments[-1] and segments[-1][-1].isdigit():
                    segments[-1].pop()
                if target_index >= len(tokens) or tokens[target_index] not in _SAFE_OUTPUT_TARGETS:
                    return False
                index += 2
                continue
            if token in {"<", "<<", "<<<"}:
                index += 2
                continue
            segments[-1].append(token)
            index += 1
        return bool(segments) and all(
            segment and cls._is_read_only_segment(segment)
            for segment in segments
        )

    @classmethod
    def _is_read_only_segment(cls, segment: list[str]) -> bool:
        tokens = list(segment)
        while tokens and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]):
            tokens.pop(0)
        if not tokens:
            return False
        command = tokens[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
        args = tokens[1:]

        if command in {"sh", "bash", "zsh"}:
            if "-c" not in args and "-lc" not in args:
                return False
            flag = "-c" if "-c" in args else "-lc"
            position = args.index(flag)
            return position + 1 < len(args) and cls._is_read_only_command(args[position + 1])
        if command == "env":
            nested = [arg for arg in args if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", arg)]
            return bool(nested) and cls._is_read_only_segment(nested)
        if command == "cd":
            return True
        if command == "command":
            return bool(args) and args[0] in {"-v", "-V"}
        if command not in _READ_ONLY_COMMANDS:
            return False
        if command == "find" and any(arg in _MUTATING_FIND_OPTIONS for arg in args):
            return False
        if command == "sed" and any(arg.startswith("-i") for arg in args):
            return False
        if command == "awk":
            return not any("system(" in arg or ">" in arg for arg in args)
        if command == "rg" and any(arg == "--pre" or arg.startswith("--pre=") for arg in args):
            return False
        if command in {"diff", "sort"} and any(
            arg in {"-o", "--output"} or arg.startswith("--output=") for arg in args
        ):
            return False
        if command == "sort" and any(
            arg == "--compress-program" or arg.startswith("--compress-program=")
            for arg in args
        ):
            return False
        if command == "unzip":
            return any(
                arg in {"-l", "-t", "-Z", "--list", "--test"}
                or (arg.startswith("-") and any(flag in arg[1:] for flag in ("l", "t", "Z")))
                for arg in args
            )
        if command == "hostname" and any(not arg.startswith("-") for arg in args):
            return False
        if command == "git":
            subcommand = cls._git_subcommand(args)
            if subcommand not in _READ_ONLY_GIT_SUBCOMMANDS:
                return False
            if any(
                arg in {"--output", "--ext-diff", "--textconv"}
                or arg.startswith("--output=")
                for arg in args
            ):
                return False
            subcommand_index = next(
                (index for index, arg in enumerate(args) if arg.lower() == subcommand),
                len(args),
            )
            subcommand_args = args[subcommand_index + 1:]
            if subcommand == "branch" and any(
                not arg.startswith("-")
                or arg in {"-d", "-D", "-m", "-M", "-c", "-C", "-f", "--force", "--delete", "--move", "--copy", "--edit-description"}
                for arg in subcommand_args
            ):
                return False
            if subcommand == "tag" and any(
                not arg.startswith("-")
                or arg in {"-d", "-f", "-a", "-s", "--delete", "--force", "--annotate", "--sign"}
                for arg in subcommand_args
            ):
                return False
        if command == "tar":
            if any(
                arg == "-I" or arg == "--use-compress-program"
                or arg.startswith("--use-compress-program=")
                for arg in args
            ):
                return False
            if not any("t" in arg.lstrip("-") for arg in args if arg.startswith("-")):
                return False
        return True

    @staticmethod
    def _git_subcommand(args: list[str]) -> str | None:
        index = 0
        options_with_values = {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}
        while index < len(args):
            arg = args[index]
            if arg in options_with_values:
                index += 2
                continue
            if any(arg.startswith(prefix + "=") for prefix in options_with_values if prefix.startswith("--")):
                index += 1
                continue
            if arg.startswith("-"):
                index += 1
                continue
            return arg.lower()
        return None

    @staticmethod
    def _extract_parent_relative_paths(command: str) -> list[str]:
        """取出含 `..` 的相对路径操作数，交由调用方按 cwd 解析后做锚点检查。

        与绝对路径同样先剥掉 heredoc 正文：喂给程序的输入里出现 `../` 是数据，
        不是 shell 的路径操作数。
        """
        scanned = _strip_heredoc_bodies(command)
        return [
            match
            for match in re.findall(_PARENT_RELATIVE_RE, scanned)
            if match
        ]

    @staticmethod
    def _extract_absolute_paths(command: str) -> list[str]:
        # Windows: match drive-root paths like `C:\` as well as `C:\path\to\file`
        # NOTE: `*` is required so `C:\` (nothing after the slash) is still extracted.
        # 仅 Windows 平台启用盘符匹配：POSIX 命令里的 "ERROR:\n" 之类转义文本
        # 会被误识别为 R:\n 路径（真实 run 实证误拦）。
        win_paths = (
            re.findall(r"[A-Za-z]:\\[^\s\"'|><;]*", command) if _IS_WINDOWS else []
        )
        # heredoc 体是喂给程序的**输入**，不是 shell 的路径操作数。整串扫描会把
        # 代码里的字符串字面量当成绝对路径拦下（实测 20260903-170516：22 次误拦里
        # 13 次来自 `python3 - <<'EOF'` 的正文，如 `if '/.git' in root`）。
        # 只剥掉体内内容，cd 目标与命令行上的文件参数都在体外，照常校验。
        scanned = _strip_heredoc_bodies(command)
        posix_paths = re.findall(r"(?:^|[\s|>'\"])(/[^\s\"'>;|<]+)", scanned) # POSIX: /absolute only
        home_paths = re.findall(r"(?:^|[\s|>'\"])(~[^\s\"'>;|<]*)", scanned) # POSIX/Windows home shortcut: ~
        return win_paths + posix_paths + home_paths

    async def aclose(self) -> None:
        if self._owns_kernel:
            await self.kernel.aclose()


@tool_parameters(
    tool_parameters_schema(
        process_id=StringSchema("Stable process id returned by exec."),
        chars=StringSchema(
            "Optional characters to write to stdin. Omit or use an empty string to poll output.",
            nullable=True,
        ),
        wait_ms=IntegerSchema(
            description=(
                "How long to wait for output or process completion "
                "(defaults to 30000 when polling with empty chars, 1000 when writing chars)."
            ),
            minimum=0,
            maximum=300000,
            nullable=True,
        ),
        terminate=BooleanSchema(description="Terminate the process.", nullable=True),
        close_stdin=BooleanSchema(description="Close pipe stdin after writing (send EOF).", nullable=True),
        required=["process_id"],
    )
)
class WriteStdinTool(Tool):
    """Continue, poll, or terminate a process owned by the execution kernel."""

    def __init__(self, kernel: ExecutionKernel, *, max_output: int = 10_000) -> None:
        self.kernel = kernel
        self.max_output = max_output

    @property
    def name(self) -> str:
        return "write_stdin"

    @property
    def description(self) -> str:
        return (
            "Continue a process returned by exec: write exact characters, poll incremental "
            "output, or terminate it. Output cursors advance automatically; include a newline "
            "in chars when the target expects Enter."
        )

    @property
    def exclusive(self) -> bool:
        return True

    @property
    def result_kind(self) -> str:
        return "process"

    @property
    def interactive_session(self) -> bool:
        # Each response is an incremental observation from a live external
        # environment.  The runner may therefore classify semantic rejection,
        # incapacitation, and terminal signals in its output.
        return True

    async def execute(
        self,
        process_id: str,
        chars: str | None = None,
        cursor: int | None = None,
        wait_ms: int | None = None,
        terminate: bool | None = None,
        close_stdin: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if chars is None:
            # Direct-call compatibility for callers predating the Codex-style schema.
            chars = kwargs.get("input")
        if terminate:
            return await self.kernel.terminate(
                process_id, cursor=cursor, max_output=self.max_output
            )
        effective_wait_ms = wait_ms if wait_ms is not None else (1000 if (chars or close_stdin) else 30000)
        if chars or close_stdin:
            return await self.kernel.write(
                process_id,
                chars or "",
                cursor=cursor,
                wait=effective_wait_ms / 1000,
                max_output=self.max_output,
                close_stdin=bool(close_stdin),
            )
        return await self.kernel.poll(
            process_id,
            cursor=cursor,
            wait=effective_wait_ms / 1000,
            max_output=self.max_output,
        )
