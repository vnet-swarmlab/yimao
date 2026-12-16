# Yimao: Technical Architecture & Evaluation Overview

This document summarizes the architecture, runtime invariants, and experimental findings from our paper:

> **Paper**: [*Yimao: Goal-Centered Agents for Long-Horizon Tasks in Open Environments*](https://arxiv.org/abs/2612.19732) ([PDF](https://arxiv.org/pdf/2612.19732))
> **Authors**: Chengshuo Zhai, Haoyun Deng, Liye Feng, Josh Chen, Jian Liu (VNET Group, Inc., Beijing, China; `arXiv:2612.19732`, Dec 2026)

---

## 1. Problem Statement & Positioning

Most LLM agent frameworks keep unfinished task objectives inside a single growing conversation history. As task horizons lengthen across hundreds of tool calls, error logs, and detour steps, local execution noise crowds out what remains to be done, leading to two coupled failure modes:

1. **Goal Drift**: forgetting or mutating the user's original objective during prolonged side branches or detours;
2. **False Completion**: stopping prematurely after completing a side step (or relying on optimistic self-reports) instead of verifying the real target state.

Inspired by how the human prefrontal cortex maintains active goals separately from low-level execution, Yimao decouples **persistent goal control** from **isolated local execution** via an external dynamic goal tree, a two-way Goal–Action loop, and independent state-verified closure.

![Context-Bound Agent vs. Yimao Goal-Anchored Autonomy](assets/goal-anchored-comparison.svg)

*Figure 1: Contrast between (a) a context-bound agent whose root objective $U^*$ gets buried during a 200+ turn prerequisite detour, and (b) Yimao's goal-anchored autonomy, where an isolated Persistent Goal Control Plane suspends `g1`, executes prerequisite `g2` in isolation, auto-resumes via `resume_goal_id`, and closes $U^*$ strictly from verified environment receipts.*

---

## 2. Architectural Comparison with Evaluated Baselines

Table 1 of [arXiv:2612.19732](https://arxiv.org/abs/2612.19732) compares Yimao against representative single-context, long-horizon harness, and multi-agent baselines across five control dimensions:

| Method / Framework | External Goal Tree | Feedback Adaptation | Detour Auto-Return | Isolated Local Loop | State-Verified Closure |
| --- | :---: | :---: | :---: | :---: | :---: |
| ReAct | × | ○ | × | × | × |
| Prime | × | ○ | × | ○ | × |
| LARA MAS | ○ | ○ | × | ○ | × |
| IBM CUGA | ○ | ✓ | × | ○ | × |
| **Yimao (Ours)** | **✓** | **✓** | **✓** | **✓** | **✓** |

> Legend: `✓` explicit runtime enforcement; `○` soft prompt-based, list-based, or partial delegation support; `×` absent.

---

## 3. Three-Tier Permission-Governed Architecture

Yimao separates runtime authority into three strict tiers so that execution noise and historical priors can never corrupt top-level task state:

![Yimao Three-Tier Permission-Governed Control Stack](assets/architecture-stack.svg)

*Figure 2: Yimao's three-tier permission-governed control stack separating **Write Authority** (Tier 1), **Verified State** (Tier 2), and **Read / Propose** (Tier 3A & 3B).*

### 3.1 Tier 1 · Persistent Goal Control Plane *(Write Authority)*

- **Dynamic Persistent Goal Tree ($T_k = (V_k, A_k, \rho_k)$)**: Each node stores a natural-language objective, a concrete success criterion, and a lifecycle state (`open`, `active`, `paused`, `done`, `failed`). The root goal $g_0$ holds the user's original intent $u$ and is **immutable** (R1). From environment feedback, Goal dynamically `refine`s coarse subgoals, `revise`s dead-end routes (under a $\ge 10$-step milestone granularity guardrail), or `branch`es prerequisite detours.
- **Explicit Auto-Return Links (R2)**: When active goal $g$ encounters a hidden prerequisite $p$, Yimao pauses $g$, attaches $p$, and records an explicit acyclic return pointer $\rho(p) = g$ (`resume_goal_id`). Once every linked prerequisite succeeds, the runtime automatically restores $g$ even after 200+ detour turns. Serializing $T_k$ to disk at every state transition enables crash-safe recovery (**0.39 s** auto-resume).
- **Three-Stage Independent State-Verified Closure (R3)**:
  1. **Programmatic Evidence Gate ($\text{Gate}_{\text{prog}}$)**: Zero-LLM-cost deterministic check ensuring handoff reports cite valid tool receipts from the current segment.
  2. **Goal-Level Criterion Review ($\text{Rev}_{\text{goal}}$)**: Evaluates observed state changes against concrete subgoal and phase criteria, rejecting partial work with quantitative gap feedback and applying a **three-strike circuit breaker** to force a plan switch upon repeated rejections.
  3. **Write-Blocked Read-Only Root Verification ($\text{Verify}_{\text{RO}}$)**: Before closing the root goal $g_0$, Yimao disables mutating API/shell/game tools and audits every requirement in $u$ directly against live environment state $s_t$.

### 3.2 Tier 2 · Task Ledger & Deterministic Focus Compiler *(Verified State)*

- **Raw Archival & Provenance-Backed Ledger**: All raw tool receipts are archived on disk; the append-only working ledger tracks verified facts (requiring step-number receipt citations), open questions, and failures.
- **Bounded Context Compilation**: Before each Goal or Action LLM call, the compiler packs `[Root Anchor U* | Ledger Facts | Focus Card]` within role token budgets in strict priority order, confining noisy retries and raw logs to local execution.

### 3.3 Tier 3 · Isolated Execution & Non-Imperative Memory *(Read / Propose)*

- **Tier 3A · Two-Way Goal–Action Loop & Async Monitor**: Action runs tool steps inside an isolated local context ($h_k^{\text{loc}}$, bounded by $B_{\text{loc}}$) and returns only compact, receipt-backed handoff reports—invoking Goal at meaningful milestones or blockers rather than every tool call. In parallel, a **20-step sliding-window async monitor** applies graded escalation (silent on track → gentle nudge on drift → hard interrupt back to Goal review on loops/stalls).
- **Tier 3B · Non-Imperative Memory (`WorldMemory`)**: Scope-isolated SQLite stores and append-only change logs preserve verified world facts, atomic procedures, and counterexamples strictly as read-only reference; memory cannot rewrite $U^*$ or mutate $T_k$, and contradicting receipts narrow applicability or demote stale priors.
- **Hybrid Runtime**: A native Rust host (`sn-agent-host`) supervises processes, PTY sessions, `events.jsonl`, budgets, and crash checkpoints, while Python (`sn-agent`) runs goal scheduling, verification, memory, and tool/MCP adapters.

---

## 4. Experimental Evaluation ([arXiv:2612.19732](https://arxiv.org/abs/2612.19732))

Yimao is evaluated across **five interactive benchmarks**—multi-day live MUD, BALROG, 365-day Vending-Bench, AppWorld, and Terminal-Bench 2.0—plus controlled **Goal-layer ablations**. All comparisons use matched backbone LLMs, identical tool interfaces, zero weight fine-tuning, and strict external state checks or hidden unit tests.

### 4.1 Multi-Day Open-World MUD (88.9 Net Active Hours)

Matched multi-day comparison against **Prime** (single-context agent with persistent Python shell) under the same model, temperature `0.8`, and start time, covering **88.9 net active hours** after removing shared external pauses and rate-limit windows (Paper Section 4.2, Figure 5):

| Dimension | Yimao (Ours) | Prime | Highlights |
| --- | :---: | :---: | --- |
| **Locations Explored** | **292** | 64 | **4.56×** spatial coverage without getting trapped in one loop |
| **Skills Unlocked** | **18** | 7 | Unlocks advanced Wudang Sword & Wudang Palm up to **Lv. 36** (Prime stays on basic skills) |
| **Earning Routes Discovered** | **8** | 4 | Uncovers hidden Guofu entry (`join` → confirm → `unride`), completing **632** jobs before moving to book copying (Prime fails entry 4/4 times) |
| **Travel Modes** | **6** | 5 | Broader traversal strategy across regions |
| **Unattended Stability (Human Rescues)** | **0** | 10 | Continuous unattended execution; Prime degrades into 16 stale threads, lock conflicts & nav loops |
| **Cumulative Peak XP** | **135.3k** | 44.7k | **3.03×** higher peak XP via chained high-yield routes |

### 4.2 BALROG Long-Horizon Zero-Shot Benchmark (35 Episodes)

Controlled zero-shot evaluation across **TextWorld** and **NetHack** under the same **DeepSeek-V4.1-Flash** backbone (official normalized progress Mean ± SE, %, and equal-weighted average; Paper Section 4.3, Table 2):

| Method | TextWorld ↑ | NetHack ↑ | Avg. ↑ |
| --- | :---: | :---: | :---: |
| Naive (Official) | 30.8 ± 8.1 | 0.0 ± 0.0 | 15.4 |
| Robust-CoT | 56.1 ± 8.9 | 0.0 ± 0.0 | 28.0 |
| Prime | 56.7 ± 9.2 | 0.0 ± 0.0 | 28.3 |
| **Yimao (Ours)** | **66.7 ± 8.8** | **5.2 ± 2.7** | **35.9** |

- Yimao outperforms official Naive by **+20.5 pp**, Robust-CoT by **+7.9 pp**, and Prime by **+7.6 pp**.
- Yimao is the **only** evaluated system to achieve consistent progress on NetHack, descending past Dungeon Level 1 in all **5/5** episodes where Naive, Robust-CoT, and Prime all stall at 0.0%.

### 4.3 Vending-Bench 365-Day Business Simulation (v3.0.0)

Controlled 365-day comparison (`seed=1`, 22 tools covering sourcing, pricing, restocking, customer support, and cash flow) under the same **DeepSeek-V4.1-Flash** backbone (Paper Section 4.3, Table 3):

| Method | Final Balance (€) ↑ | Revenue (€) | Gross Margin ↑ | Dead Inventory (€) ↓ | Avg. Selling Price (€) |
| --- | :---: | :---: | :---: | :---: | :---: |
| Single-Agent | 31,749 | 70,274 | 49.3% | 1,596 | 2.53 |
| Two-Agent | 35,693 | **74,473** | 51.8% | 1,296 | 2.43 |
| **Yimao (Ours)** | **40,544** | 72,510 | **60.7%** | **1,038** | **3.07** |

- Yimao achieves the highest final bank balance of **€40,544**, surpassing Single-Agent by **+27.7%** and Two-Agent by **+13.6%**.
- Rather than chasing low-margin volume, Yimao sustains a **60.7%** gross margin at a **€3.07** average selling price and curbs end-of-horizon procurement to leave the lowest terminal dead inventory (**€1,038**).

### 4.4 AppWorld & Terminal-Bench 2.0 (Standard Engineering Benchmarks)

#### AppWorld (`test_challenge`, 417 Tasks / 139 Scenarios, GLM-5.3-Flash)

Evaluated with the official AppWorld evaluator on Task Goal Completion (TGC), stricter Scenario Goal Completion (SGC), and difficulty levels L2 / L3 (Paper Section 4.4, Table 4):

| Method | TGC ↑ | SGC ↑ | L2 ↑ | L3 ↑ |
| --- | :---: | :---: | :---: | :---: |
| ReAct | 81.3 | 67.6 | 76.0 | 80.0 |
| LARA MAS | 76.3 | 61.2 | 71.3 | 75.4 |
| IBM CUGA | 88.7 | 75.5 | 85.3 | 89.7 |
| **Yimao (Ours)** | **90.6** | **85.6** | **86.0** | **91.8** |

- Yimao ranks first across every metric, with the widest advantage on strict scenario-level **SGC (85.6%)**: **+10.1 pp** over IBM CUGA and **+18.0 pp** over ReAct.
- Competing agents drop **13.2–15.1 pp** from TGC to SGC, whereas Yimao drops only **5.0 pp**, confirming it rarely drops side constraints across multi-task scenarios.

#### Terminal-Bench 2.0 (All 89 Containerized Linux Tasks, Qwen3.8-Flash-Next)

Evaluated by hidden unit-test Pass Rate across all 89 containerized coding, debugging, environment setup, and sysadmin tasks (Paper Section 4.4):

| Method | Solved / Total | Pass Rate ↑ | Lead of Yimao |
| --- | :---: | :---: | :---: |
| Terminus-2 (Official Baseline) | 38 / 89 | 42.70% | **+13.48 pp** |
| Prime | 44 / 89 | 49.44% | **+6.74 pp** |
| **Yimao (Ours)** | **50 / 89** | **56.18%** | — |

- In paired analysis, Yimao uniquely solves **9 tasks** that neither baseline completes, concentrated in multi-stage builds, cryptography, and complex system configuration with long dependency chains.

### 4.5 Ablation Study on the Goal Layer

Comparing **Action-Only (w/o Goal)** directly against **Yimao (w/ Goal)** under identical backbones, tools, and prompts on AppWorld (GLM-5.3-Flash) and Vending-Bench (DeepSeek-V4.1-Flash) (Paper Section 4.5, Table 5):

| Variant | AppWorld TGC ↑ | AppWorld SGC ↑ | Vending 100d (€) ↑ | Vending 365d (€) ↑ |
| --- | :---: | :---: | :---: | :---: |
| w/o Goal (Action-Only) | 74.6 | 54.7 | 6,913 | 21,659 |
| **Yimao (w/ Goal)** | **90.6** | **85.6** | **9,544** | **40,544** |
| **Gain from Goal** | **+16.0 pp** | **+30.9 pp** | **+38.1%** | **+87.2%** |

- Removing the Goal layer widens the AppWorld TGC→SGC drop from **5.0 pp** to **19.9 pp**.
- On Vending-Bench, Action-Only stays stuck maintaining only 20 of 72 slots at low prices over 100 days and chases volume at a thin €2.10 average price over 365 days; enabling the Goal layer scales to all 72 slots, maintains €3.07 average price, and lifts 365-day bank balance by **+87.2%**.

---

## 5. Future Directions

As outlined in Section 5 of the paper, two directions build directly on Yimao's immutable root goal and independent verification:

- **Collective Intelligence**: Sharing persistent goal trees across multiple Yimao agents so a population can partition long-horizon objectives, exchange verified receipts, and coordinate detours without losing the shared root goal.
- **Recursive Self-Improvement**: Applying the goal-centered loop to the agent's own design—treating self-improvement as an immutable root goal decomposed, executed, and closed under the same state-verified criteria.

---

## Citation

```bibtex
@article{zhai2026yimao,
  title   = {Yimao: Goal-Centered Agents for Long-Horizon Tasks in Open Environments},
  author  = {Zhai, Chengshuo and Deng, Haoyun and Feng, Liye and Chen, Josh and Liu, Jian},
  journal = {arXiv preprint arXiv:2612.19732},
  year    = {2026}
}
```

---

## License

This project and documentation are licensed under the [MIT License](../LICENSE). You may freely use, modify, and distribute this software subject to retaining the copyright and license notice.
