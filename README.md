# Yimao

**A Goal-Controlled Agent System for Long-Horizon Open-Ended Tasks** (CLI entry point: `sn-agent`)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Rust 1.82+](https://img.shields.io/badge/Rust-1.82%2B-DEA584.svg)](rust/Cargo.toml)

Yimao is an autonomous agent runtime designed for multi-step, prerequisite-heavy, dynamically evolving long-horizon tasks. By decoupling the **goal control plane**, **context ledger**, and **long-term world memory**, Yimao systematically addresses three common failure modes of LLM agents over long horizons:

- **Goal Drift**: forgetting or mutating the user's original objective during lengthy side branches;
- **Detour Loss**: failing to resume the original blocked task after resolving prerequisite obstacles;
- **False Completion**: prematurely declaring success from optimistic local summaries without verifying ground-truth receipts.

---

## Why Goal-Anchored Autonomy?

Traditional context-bound agents keep unfinished goals inside a single growing conversation log. Once a missing prerequisite triggers a 200+ turn side branch (retries, tool noise, intermediate purchases), the root objective $U^*$ is pushed out of attention—leading to goal drift, lost detours, or premature false completion.

Yimao isolates the **Persistent Goal Control Plane** from raw interaction logs and enforces three runtime guarantees (**R1–R3**):

![Context-Bound Agent vs. Yimao Goal-Anchored Autonomy](docs/assets/goal-anchored-comparison.svg)

---

## Architecture: Three-Tier Permission-Governed Control Stack

Yimao enforces strict **permission separation** across three governance tiers—**Write Authority**, **Verified State**, and **Read / Propose**—running on a hybrid **Rust supervision host (`sn-agent-host`) + Python runtime (`sn-agent`)**:

![Yimao Three-Tier Permission-Governed Control Stack](docs/assets/architecture-stack.svg)

### Tier 1 · Persistent Goal Control Plane *(Write Authority)*
Sole owner of goal state mutations—no execution branch or memory entry can write to the goal tree directly.
- **Persistent Goal Tree ($T_t$)**: Maintains the immutable root goal $U^*$, active focus leaf $f_t$, suspended goals $g$ (`blocked`), and prerequisite branches $p$ linked via explicit return pointers (`resume_goal_id`).
- **Runtime Guards (Properties 1–3)**: Enforces (1) **Root Lock** forbidding edits or retirement of $U^*$, (2) **Multi-Prerequisite Gate** guaranteeing acyclic return paths and automatic resume only when all attached prerequisites clear, and (3) **SHA-256 Scope Fingerprints** invalidating stale approvals whenever receipts or tree state change.
- **Layered Independent Verification (R3)**: Concrete leaf verification, independent phase-parent review, and final root-goal closure—combining structural receipt-citation checks ($G_{\text{struct}}$) with an independent semantic verifier ($G_{\text{sem}}$) that reads only $U^*$ and raw receipts.

### Tier 2 · Task Ledger & Deterministic Focus Compiler *(Verified State)*
Bridges the control plane and execution layer with traceable evidence and bounded context compilation.
- **Evidence Archive**: Persists all raw tool receipts and append-only runtime logs on disk for full auditability and replay.
- **Working Task Ledger ($L_t$)**: Append-only structured state with role-gated writes; only facts backed by step-number receipt citations enter as verified (uncited claims downgrade automatically to unverified).
- **Deterministic Focus Compiler ($\text{Compile}_a$)**: Packs `[Root Anchor U* | Ledger Facts | Focus Card]` within each role's token budget in strict 4-tier priority order, preventing long histories from crowding out the active goal.

### Tier 3 · Local Execution & Non-Imperative Memory *(Read / Propose)*
- **Tier 3A · Local Execution Layer (`Action`)**: Interacts with open environments and tools within the dispatched focus leaf and returns evidence-backed handoff reports. Two programmatic fast paths—**Guarded Cross-Goal Direct Advance** and **Bounded In-Goal Batching** (stop-on-error)—amortize control overhead over long runs.
- **Tier 3B · Non-Imperative Memory (`WorldMemory`)**: Scope-isolated SQLite stores and append-only change logs holding **World Facts**, **Atomic Procedures**, and **Failure Counterexamples**. Memory is strictly **read-only reference**: it cannot rewrite $U^*$ or mutate $T_t$, and contradicting receipts automatically narrow preconditions or demote stale priors.
- **Hybrid Runtime**: The Rust host (`sn-agent-host`) supervises child processes, PTY sessions, append-only `events.jsonl`, step/token accounting, and `SIGKILL` crash recovery; Python (`sn-agent`) runs goal scheduling, verification, ledger compilation, memory, and tool/MCP adapters.

For formal invariants, framework comparisons, and all 12 benchmark & ablation studies, see [Technical Architecture & Evaluation Overview](docs/technical-overview.md).

---

## Benchmark Highlights

All comparisons are conducted under identical base models, unified tool interfaces, and official or independent external verifiers:

| Public Benchmark | Scale / Base Model | Yimao Performance | Comparison Summary |
| --- | --- | --- | --- |
| **AppWorld** | `test_challenge` 417 tasks (139 scenarios) / GLM-5.3-Flash | TGC **90.6%** / SGC **85.6%** | Exceeds official leaderboard reference (84.2%); **+10.1 pp** SGC over IBM CUGA and **+18.0 pp** over ReAct |
| **Terminal-Bench 2.0** | Full 89 container tasks / Qwen3.8-Flash | **56.18%** pass rate (50/89), **0** non-PASS timeouts | Outperforms Prime (49.44%) and Terminus 2 (25.84%); cuts median task latency by **53.3%** vs. Terminus 2 |
| **Prosus Vending-Bench** | 30 simulated days × 2 models (12 runs) | **100%** completion across both models (6/6); DeepSeek **€2,462.95** / Qwen **€2,314.76** | **2.48×** Hermes (€994.13) on DeepSeek; **+7.9%** over Hermes on Qwen |
| **BALROG (Zero-Shot)** | 3 environments, 5 tasks, 45 runs / DeepSeek-V4.1-Flash | **40.77%** macro-average progression | **+5.82 pp** over Prime (34.95%); **4 wins, 1 tie, 0 losses** across the 5 subtasks |

- **Zero False Completion & Low Overhead**: **0.0%** false completion rate across 1,800 dynamic-prerequisite workflow runs and 40 biased-report verification cases, saving **21.7%–61.0%** tokens under standard budgets; Goal control plane accounts for only **3.5%** of tokens across a 266.91M-token long-horizon run.
- **Cross-Run Learning & Exploration**: Reusing long-term memory across 5 runs (without weight updates) cuts elapsed time by **77.4%** and tokens by **71.8%**; in a 119.15-hour open-world comparison, Yimao achieves **2.37×** the XP of Prime under matched faction settings.

---

## Quick Start

### Prerequisites

- **Python** `>= 3.11` (3.11 or 3.12 recommended)
- **Rust** `>= 1.82` and `cargo` (required to compile `sn-agent-host` from source; Windows also requires Visual Studio C++ Build Tools)

### Installation

```bash
# macOS / Linux
python -m venv .venv
source .venv/bin/activate
pip install -e .

# Optional extras (monitoring dashboard / PDF / semantic retrieval / dev & tests)
pip install -e ".[dashboard,pdf]"
pip install -e ".[dev,dashboard]"
```

> For Windows 10/11 setup, Rust/MSVC installation, platform differences, and troubleshooting, see [Windows Setup & Run Guide](docs/windows-setup.md).

### Configuration

- **macOS / Linux**: loads `~/.sn_agent/config.json` by default.
- **Windows**: loads `./config.json` from the project root by default (copy from [config.windows.example.json](config.windows.example.json)).
- Override on any platform via `SN_AGENT_CONFIG`, or override individual keys with `SN_AGENT_*` environment variables (double underscore `__` for nesting).

Minimal configuration example (`${ENV_VAR}` interpolation is supported for string values):

```json
{
  "agents": {
    "defaults": {
      "model": "gpt-4o",
      "provider": "openai",
      "workspace": "./workspace",
      "dataDir": "./data"
    },
    "goal": {
      "llm": {
        "model": null,
        "provider": null
      }
    }
  },
  "providers": {
    "openai": {
      "apiKey": "${OPENAI_API_KEY}",
      "apiBase": "https://api.openai.com/v1"
    },
    "custom": {
      "apiKey": "",
      "apiBase": "https://your-openai-compatible-endpoint/v1"
    }
  },
  "worldMemory": {
    "enabled": true,
    "root": ".world-memory"
  }
}
```

> Leaving `agents.goal.llm` unset shares the Action model configuration. Set explicit fields there to route the Goal control plane to a separate model or endpoint.

### Usage

```bash
# Launch interactive terminal (default Goal-Action mode)
sn-agent

# Run a single task
sn-agent run "Analyze the current directory structure and summarize key modules"
sn-agent run "List key modules" --quiet

# Run in single-layer Action-Only mode (disables Goal control plane)
sn-agent run "Inspect configuration file" --execution-mode action_only

# Resume a previous session from checkpoint
sn-agent run --session <session-id> --resume

# Launch Goal dashboard and LLM usage monitor (requires .[dashboard])
sn-agent goal-dashboard --host 127.0.0.1 --port 8787
# Dashboard: http://127.0.0.1:8787/   Usage: http://127.0.0.1:8787/usage

# Run test suites
pytest
cargo test --manifest-path rust/Cargo.toml
```

---

## Repository Structure

```text
.
├── sn_agent/                 # Python core runtime
│   ├── runtime/              # Event kernel, Goal control plane, task ledger & WorldMemory
│   ├── tools/                # Tool registry & built-ins (filesystem/search/shell/python/MCP)
│   ├── skills/               # Progressive-disclosure skills (active / candidates / mature)
│   ├── harnesses/            # Root harness prompts & manifest
│   ├── config/               # Config schema & cross-platform loader
│   ├── eval/ & evolver/      # Offline evaluation, replay & optional self-evolution
│   └── cli.py / repl.py      # CLI & persistent-prompt interactive terminal
├── rust/                     # Native supervision host sn-agent-host (Rust)
├── docs/                     # Technical overview & Windows setup guide
├── tests/                    # Unit and integration tests
├── config.windows.example.json
├── pyproject.toml
└── LICENSE                   # MIT License
```

---

## Documentation

- [Technical Architecture & Evaluation Overview](docs/technical-overview.md) — Three-tier governance mechanisms, framework comparison, and summary of 12 benchmark & ablation experiments
- [Windows Setup & Run Guide](docs/windows-setup.md) — Installation, configuration, OS differences, and troubleshooting on Windows 10/11
- [Built-in Skills Reference](sn_agent/skills/active/README.md) — Skill catalog discovery and progressive-disclosure loading conventions

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for full details.

You are free to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of this software for both academic and commercial purposes, provided that the original copyright notice and license notice are retained in all copies or substantial portions of the software. The software is provided **"as is"**, without warranty of any kind.
