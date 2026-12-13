# Yimao: Technical Architecture & Evaluation Overview

This document summarizes the architecture, runtime invariants, and experimental findings from the *Yimao Goal-Controlled Agent System Technical Report*.

---

## 1. Problem Statement & Positioning

Most agent frameworks keep unfinished task objectives inside an ever-growing conversation history. As task horizons lengthen and side branches multiply, early objectives get buried under recent error traces and tool outputs, leading to three systematic failure modes:

1. **Goal Drift**: forgetting or rewriting the original user objective after prolonged trial-and-error in side branches;
2. **Detour Loss**: failing to return to the original blocked task once missing prerequisites are resolved;
3. **False Completion**: reporting task success based on optimistic local summaries rather than verified ground-truth receipts.

Yimao resolves these failures through a three-tier decoupled architecture—**Persistent Goal Control Plane + Provenance-Backed Context Ledger + Non-Imperative Long-Term Memory**—enforced by runtime code rather than prompt conventions alone.

![Context-Bound Agent vs. Yimao Goal-Anchored Autonomy](assets/goal-anchored-comparison.svg)

*Figure 1: Contrast between (a) a context-bound agent whose root objective $U^*$ gets buried during a 200+ turn prerequisite detour, and (b) Yimao's goal-anchored autonomy, where an isolated Persistent Goal Control Plane suspends `g1`, executes prerequisite `g2` in isolation, auto-resumes via `resume_goal_id`, and closes $U^*$ strictly from verified environment receipts.*

---

## 2. Comparison with Existing Long-Horizon Frameworks

| Framework / Method | Standalone Goal State | Acyclic Return Check | State Fingerprint Check | Independent Semantic Verification | Focus-Filtered Context | Falsifiable Memory |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| ReAct | × | × | × | × | × | × |
| Reflexion | × | × | × | × | × | ○ |
| AdaPlanner | ○ | × | × | × | × | × |
| Plan-and-Act | ○ | × | × | × | ○ | × |
| GoalAct | ○ | × | × | × | × | × |
| Voyager / AWM | × | × | × | × | ○ | ○ |
| Hermes 0.9.0 | ○ | × | × | × | ○ | ○ |
| **Yimao** | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** |

> Legend: `✓` enforced by runtime code; `○` prompt convention or free-text approximation only; `×` not present.

---

## 3. Three-Tier Permission-Governed Architecture

Yimao separates runtime authority into three strict tiers so that execution noise and historical priors can never corrupt top-level task state:

![Yimao Three-Tier Permission-Governed Control Stack](assets/architecture-stack.svg)

*Figure 2: Yimao's three-tier permission-governed control stack separating **Write Authority** (Tier 1), **Verified State** (Tier 2), and **Read / Propose** (Tier 3A & 3B).*

### 3.1 Tier 1 · Persistent Goal Control Plane *(Write Authority)*

The control state maintains a persistent goal tree, active focus leaf, dispatch/handoff checkpoints, requirement coverage table, and evidence-backed handoff reports. Every state mutation is gated by runtime legality checks:

- **Root Goal Invariance (R1)**: Only the Goal layer may mutate the goal tree. Unless the user explicitly issues a new directive, runtime guards reject any proposal that edits or retires the root goal $U^*$; obstacles only replace child subgoals or methods.
- **Multi-Prerequisite Suspension & Acyclic Resume (R2)**: When execution exposes missing prerequisites, the active goal $g$ transitions to `blocked`, prerequisite child nodes $p$ are attached with return pointer `resume_goal_id = g`, and strict depth decrease guarantees acyclic return paths. Goal $g$ automatically resumes only after all attached prerequisites are cleared.
- **Layered Independent Acceptance & Dual-Stage Verification (R3)**: Completing all child nodes does not automatically mark a parent goal accepted; parent and root goals undergo independent acceptance. State commits require matching **SHA-256 state fingerprints** (preventing stale approvals from being replayed) and pass both **structural citation verification ($G_{\text{struct}}$)** and **independent semantic verification ($G_{\text{sem}}$)**—where $G_{\text{sem}}$ inspects only the original objective and persisted raw receipts, isolated from conversation history and optimistic summaries.
- **Programmatic Fast Paths**: Adjacent uniquely-ordered leaves advance via **direct cross-goal transition** (skipping redundant Goal calls), while homogeneous repetitive actions run via **bounded in-goal batching** (stopping immediately on error) to amortize control overhead.

### 3.2 Tier 2 · Task Ledger & Deterministic Focus Compiler *(Verified State)*

- **Raw Archival & Provenance-Backed Ledger**: All raw tool outputs are archived on disk. The append-only task ledger separates user requirements, verified facts (requiring step-number receipt citations; uncited entries are downgraded to unverified), open questions, and failures.
- **4-Tier Priority View Compilation**: Before each Goal or Action LLM call, a deterministic compiler packs the prompt within role token budgets in strict priority order:
  $$\Pi_1\text{ (Immutable Root Goal }U^*\text{)} > \Pi_2\text{ (Ancestor Path \& Return Stack)} > \Pi_3\text{ (Active Subgoal Card \& Acceptance Criteria)} > \Pi_4\text{ (Relevant Ledger Facts \& Memory Priors)}$$
  Budget overflows truncate only tail items in $\Pi_4$; older turns degrade into step-indexed archive pointers rather than being discarded silently.

### 3.3 Tier 3 · Action Execution & Non-Imperative Long-Term Memory *(Read / Propose)*

- **Tier 3A · Local Execution Layer (`Action`)**: Executes tools and code strictly within the active focus leaf $f_t$, returning structured handoff reports and environment receipts to Tier 2. Guarded direct cross-goal advance and bounded in-goal batching (stop-on-error) minimize redundant LLM calls.
- **Tier 3B · Non-Imperative Memory (`WorldMemory`)**: Maintains scope-isolated SQLite databases and append-only change logs (`.changes.jsonl`) per environment, storing **World Facts**, **Atomic Procedures**, and **Failure Counterexamples / Bottlenecks** while excluding ephemeral per-run character state.
- Memory is injected strictly as **condition-scoped read-only candidate briefs** and can never rewrite $U^*$ or mutate the goal tree $T_t$. When live receipts contradict a retrieved prior, the runtime automatically **narrows its applicability condition** or **records a counterexample and demotes its rank**, preventing cross-run exploration lock-in.

### 3.4 Hybrid Runtime Architecture

- **Rust Host (`sn-agent-host`)**: Supervises child processes and persistent Python interpreters, maintains PTY sessions, appends `events.jsonl`, tracks step/token budgets, and restores checkpoints after hard kills (`SIGKILL`).
- **Python Runtime (`sn-agent`)**: Runs goal scheduling, dual-stage verification, task-ledger compilation, `WorldMemory` persistence, and tool/skill/MCP integrations.

---

## 4. Evaluation & Ablation Summary

Yimao has been validated across **12 controlled, public-benchmark, open-world, and ablation studies**.

### 4.1 Public Benchmarks

| Benchmark | Scale & Base Model | Yimao Result | Key Comparison |
| --- | --- | --- | --- |
| **AppWorld** | `test_challenge` 417 tasks / 139 scenarios (GLM-5.3-Flash) | TGC **90.6%** / SGC **85.6%** (L3: 91.8% / 87.7%) | **+10.1 pp** SGC vs. IBM CUGA, **+18.0 pp** vs. ReAct, **+24.4 pp** vs. LARA MAS; exceeds leaderboard reference (84.2%) |
| **Terminal-Bench 2.0** | Full 89 container engineering tasks (Qwen3.8-Flash) | **50/89 (56.18%)**, 0 env errors, 0 non-PASS timeouts | +6 tasks over Prime (44/89, 49.44%; paired unique wins 16 vs. 10); **-53.3%** median latency vs. Terminus 2 (23/89) |
| **Prosus Vending-Bench v3.0.0** | 30 simulated days × 2 models (12 runs) | **6/6 (100%)** completion; DeepSeek **€2,462.95** / Qwen **€2,314.76** | Hermes completed 3/6 overall; Yimao scored **2.48×** on DeepSeek and **+7.9%** on Qwen |
| **BALROG (Zero-Shot)** | TextWorld + Crafter + NetHack, 45 runs (DeepSeek-V4.1-Flash) | **40.77%** macro-avg (TextWorld 66.67%, Crafter 50.45%, NetHack 5.19%) | **+5.82 pp** over Prime (34.95%), **4 wins / 1 tie / 0 losses** across 5 subtasks; illegal action rate ≤ 0.68% |

### 4.2 Controlled Baselines, Open-World Long-Horizon & Cost Accounting

| Study | Setup & Scale | Key Findings |
| --- | --- | --- |
| **Multi-Layer Dynamic-Prerequisite Workflows** | 20 workflows × 5 seeds × 6 methods (1,800 runs, 2 models + tight budget) | **0.0% false completion rate** across all 3 blocks; Qwen standard budget achieves 100.0% GRR, 99.4% DRR, 99.0% ESR at 28.3k tokens/run (**49.9%–61.0%** token reduction vs. baselines); DeepSeek saves **21.7%–44.2%** |
| **Open-World MUD (119.15h) & Cold-Start Exploration** | 119.15-hour continuous run + 2,300-step clean-memory isolation | Matched-faction XP reaches **106,214** (peak 135,324), **2.37×** Prime (44,742); cold-start covers **6/6** strategy categories with **54.8%** exploratory nodes (Prime: 2/6, 0%) |
| **Module Cost Breakdown & Cross-Run Memory Reuse** | 25 runs (266.91M tokens) + 5-task closed loop (25 runs) + Z-Machine (250 runs) | Action takes **94.3%**, Goal **3.5%**, Memory **2.2%** of tokens; 5-run memory reuse cuts steps by **67.7%**, tokens by **71.8%**, wall time by **77.4%**; Z-Machine final-5 avg rises **+24.2 pp** (26.0% → 50.3%) |

### 4.3 Key Ablations

| Ablation | Scale | Key Result |
| --- | --- | --- |
| **Goal Tree + Automatic Return Scheduling** | 60 runs (20 perturbed workflows × 3 configs) | Full Yimao achieves **20/20** completion with 0 repeated blocks, reducing LLM requests by **64.9%**, tokens by **68.1%**, and median latency by **76.2%** vs. flat adaptive planning |
| **Structural + Independent Semantic Verification** | 40 mixed receipts (natural vs. biased reports, 2 models) | Under biased reports, structural checks alone suffer **80.0%** false completion; adding $G_{\text{sem}}$ eliminates false completions to **0.0%** with **100.0%** ESR/DRR across all settings |
| **Paired Runtime Mechanism Toggles (E1–E4)** | 20 live runs | E1 prerequisite return cuts requests **-59.0%**; E2 crash checkpoints eliminate duplicate commits (**1 → 0**, recovery 5.51s → **0.39s**); E3 direct advance cuts Goal calls **-36.4%**; E4 bounded batching cuts requests **-72.0%** & tokens **-71.4%** |
| **Goal Control & Falsifiable Memory (6-Arm + Rule Shift)** | Z-Machine 1,500 runs (6 arms × 250) + 24 rule-shift runs | Full Yimao achieves highest final-5 score (6.07%, **+61.9%**), **0.0% lock-in rate** (vs. **80.0%** for unstructured memory concatenation), and **-53.8%** tokens vs. Reflexion; priors cut wasted retries **-85.0%** under rule changes |
| **End-to-End Goal Ablation (Open World)** | Natural-termination pair (`goal_action` vs. `action_only`) | `goal_action` sustains **20.74h / 1,040 steps** (3.68× duration, 1.87× steps) with **9.7×** XP (peak 10.0×), zero premature self-termination, and only **8.3%** Goal token share |

---

## 5. Application Outlook

- **Software Engineering & Operations**: Multi-stage code changes, environment debugging, and multi-system deployments backed by prerequisite suspension and checkpoint resumption.
- **Long-Cycle Business Operations & Multi-App Workflows**: Cross-system procedures, reconciliation, and continuous operational decision-making guarded by root-goal locking and dual-stage verification.
- **Multi-Agent Collaboration**: Scaling Yimao as a reliable autonomous execution node within multi-agent and multimodal workflows.

---

## License

This project and documentation are licensed under the [MIT License](../LICENSE). You may freely use, modify, and distribute this software subject to retaining the copyright and license notice.

