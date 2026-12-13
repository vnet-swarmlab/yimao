# Yimao (`sn-agent`) Windows Setup & Run Guide

This guide covers installing, configuring, running, and troubleshooting Yimao (`sn-agent`) on **Windows 10 / 11 (64-bit)**, along with platform differences compared to macOS/Linux.

---

## 1. Prerequisites

| Component | Requirement | Notes |
| --- | --- | --- |
| OS | Windows 10 2004+ / Windows 11 (x64 / ARM64) | **Windows Terminal** + PowerShell 7 (or Windows PowerShell 5.1) recommended |
| Python | **3.11 or 3.12** (`>=3.11`) | Check *Add Python to PATH* and *Disable path length limit* during install |
| Git | Any recent version | Recommended: `git config core.autocrlf input` to preserve LF line endings |
| Rust + MSVC C++ Build Tools | Required when running from source or building wheels | Compiles native supervision host `sn-agent-host.exe` (not needed if installing a prebuilt Windows `.whl`) |

### 1.1 Install Rust & Visual Studio C++ Build Tools (Source Install)

The Goal/Action supervision host is a native Rust binary (`sn-agent-host.exe`) compiled automatically via `cargo build` on first launch when running from source:

1. Install **Visual Studio Build Tools** with the **Desktop development with C++** workload (MSVC compiler + Windows SDK):
   ```powershell
   winget install Microsoft.VisualStudio.2022.BuildTools
   ```
2. Install **Rust (`rustup`)**:
   ```powershell
   winget install Rustlang.Rustup
   ```
3. Reopen your terminal and verify the toolchains:
   ```powershell
   python --version
   cargo --version
   rustc --version
   ```

> **Tip**: To distribute across Windows machines without Rust/MSVC installed, build a wheel once with `pip wheel . --no-deps -w dist` (bundles `sn_agent/_bin/sn-agent-host.exe`) and run `pip install dist\sn_agent-*.whl` on target machines.

---

## 2. Installation

### 2.1 Clone and Create a Virtual Environment

```powershell
git clone <repo-url> yimao
cd yimao

python -m venv .venv
```

Activate in PowerShell:

```powershell
# If script execution is blocked for the current user:
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

.\.venv\Scripts\Activate.ps1
```

Or in CMD:

```bat
.venv\Scripts\activate.bat
```

### 2.2 Install Dependencies & Build Native Host

```powershell
python -m pip install --upgrade pip

# Base editable install
pip install -e .

# Optional extras: Goal dashboard / PDF / dev & testing
pip install -e ".[dashboard,pdf]"
pip install -e ".[dev,dashboard]"
```

Pre-compile the Rust host binary (avoids waiting on first run):

```powershell
cargo build --locked --manifest-path rust\Cargo.toml --bin sn-agent-host
```

To point to a prebuilt `sn-agent-host.exe` explicitly:

```powershell
$env:SN_AGENT_RUST_HOST = "C:\path\to\sn-agent-host.exe"
```

---

## 3. Configuration

On Windows, Yimao loads `config.json` from the **project root** by default (rather than `%USERPROFILE%\.sn_agent\`) to avoid non-ASCII profile paths or OneDrive sync conflicts.

Lookup priority:
1. Explicit path set programmatically via `set_config_path(...)`
2. Environment variable `SN_AGENT_CONFIG` (works on all platforms)
3. `.\config.json` in the current working directory (if present)
4. `<repo>\config.json` in the source checkout root

> Note: `config.json` is listed in `.gitignore` to prevent accidentally committing API keys.

### 3.1 Initialize from the Windows Template

Copy [`config.windows.example.json`](../config.windows.example.json) to `config.json` and fill in your model and API key:

```powershell
Copy-Item .\config.windows.example.json .\config.json
```

The template defaults to `workspace: "./workspace"`, `dataDir: "./data"`, `tools.exec.sandbox: ""`, and disables self-evolution (`evolution.enable: false`, including `sentinel` and `autoCycle`) so all artifacts stay inside the project directory. Save as **UTF-8 (without BOM)**; use forward slashes `/` or escaped backslashes `\\` for absolute paths (e.g., `"C:/work/yimao-workspace"`).

String fields also support `${ENV_VAR}` interpolation:

```json
{
  "providers": {
    "openai": {
      "apiKey": "${OPENAI_API_KEY}",
      "apiBase": "https://api.openai.com/v1"
    }
  }
}
```

Override config location temporarily:

```powershell
$env:SN_AGENT_CONFIG = "D:\my-configs\yimao-config.json"
```

### 3.2 Recommended Environment Variables

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

# Optional proxy for model API access
$env:HTTPS_PROXY = "http://127.0.0.1:7890"
$env:HTTP_PROXY  = "http://127.0.0.1:7890"
```

---

## 4. Common Commands

### 4.1 Interactive Terminal (REPL)

```powershell
sn-agent
sn-agent --model <model-name> --data-dir C:\work\yimao-data
```

### 4.2 Single Task Execution (`run`)

```powershell
sn-agent run "Analyze the current directory structure and write a summary report"

# Single-layer Action-Only mode (disables Goal control plane)
sn-agent run "Inspect config.json" --execution-mode action_only
```

### 4.3 Resume a Session (`--resume`)

```powershell
sn-agent run --resume --session <session-id>
```

### 4.4 Goal & LLM Usage Dashboard

Requires the `dashboard` extra (`pip install -e ".[dashboard]"`):

```powershell
sn-agent goal-dashboard --host 127.0.0.1 --port 8787
```

Open in a browser:
- Goal live dashboard: `http://127.0.0.1:8787/`
- LLM usage monitor: `http://127.0.0.1:8787/usage`

### 4.5 Verification Tests

```powershell
# Windows compatibility tests
pytest tests\runtime\test_windows_compat.py

# Rust host unit tests
cargo test --manifest-path rust\Cargo.toml
```

---

## 5. Platform Differences (Windows vs. macOS / Linux)

| Capability | macOS / Linux | Windows |
| --- | --- | --- |
| File locking | `fcntl.flock` (shared/exclusive) | Win32 `kernel32.LockFileEx` / `UnlockFileEx` (auto-released by kernel on crash) |
| Shell tool (`exec`) | `bash -l -c` (supports `script` PTY) | `cmd.exe /c` (piped I/O, no `script` PTY) |
| Sandbox (`tools.exec.sandbox`) | Supports `bwrap` (Linux) | **Unsupported**; logs a warning and runs unsandboxed (keep `sandbox: ""`) |
| Process tree kill | `os.killpg(..., SIGKILL)` | `taskkill /F /T /PID` with `process.kill()` fallback |
| Persistent `python` interrupt | Rust `python-worker` sends POSIX `SIGINT`, preserving state | Restarts interpreter on `interrupt=true` or timeout (clears in-memory state and notifies model) |
| In-Python MCP bridge | Unix Domain Socket | Loopback TCP (`127.0.0.1:<ephemeral>` + random auth token) |
| Path separators | POSIX `/` | Supports `C:\...` and `C:/...`; prefer `/` or `\\` in `config.json` |

---

## 6. Troubleshooting

### Q1: PowerShell blocks `Activate.ps1` ("running scripts is disabled")
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Q2: Garbled Unicode characters or box-drawing glyphs (`⎿`, `•`, `→`)
1. Use **Windows Terminal** instead of legacy `conhost.exe`.
2. In legacy consoles, run `chcp 65001` and `$env:PYTHONUTF8 = "1"`.
3. Select a Unicode-capable monospace font (e.g., *Cascadia Mono* or *JetBrains Mono*).

### Q3: `cargo build` reports `linker 'link.exe' not found`
Install **Visual Studio 2022 Build Tools** with **Desktop development with C++** (MSVC v143 + Windows 10/11 SDK), then restart your terminal.

### Q4: Windows Defender slows down `data/runs` or causes sporadic `PermissionError`
Yimao retries atomic file replaces briefly; for high-frequency workloads, add the repo directory, `.venv`, and `dataDir` to Windows Security exclusions.

### Q5: Session fails with `is already active in another session`
Another `sn-agent` process holds `data/runs/.locks/<session>.lock`. Wait for or terminate the other process; if it crashed, Windows releases the `LockFileEx` lock automatically without deleting the lock file.

### Q6: `sn-agent` command not found
Ensure `.venv` is activated, or invoke directly:
```powershell
.\.venv\Scripts\python.exe -m sn_agent.cli --help
```

---

## License

This project is licensed under the [MIT License](../LICENSE).

