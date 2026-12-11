---
name: execution
description: Build or troubleshoot bounded automation, interactive process workflows, and reusable scripts with independent verification. Not needed for ordinary one-off tool calls.
---

# Execution

Use the smallest reliable mechanism that can produce observable completion evidence.

## Choose The Mechanism

1. Inspect existing files, commands, logs, help, and scripts before creating a new path.
2. Use a direct tool call for one bounded, deterministic action.
3. Do not write a script for exploration, one-off actions, or merely because a workflow has several steps.
4. Write a script only after the action sequence is verified and the current goal genuinely requires bounded repetition, parsing, retries, checkpoints, or repeated state transitions.
5. Use a bundled skill script when one already implements the workflow. Resolve its path from the skill directory and inspect its interface before running it.
6. Use a subagent only for independent context-heavy work; keep shared-state mutation in the main execution thread.

## Reuse And Promotion Loop

Before exploring, inspect the capability asset catalog and list mature skills. If a mature
skill matches the current subgoal, reuse it and verify the current external state; do not
repeat discovery merely because the run was resumed.

Treat loose or version-numbered scripts as experiments, not learned capabilities. After an
experiment succeeds and an independent before/after check proves the requested state change,
promote the parameterized script with the `skill` tool. Record its trigger, preconditions,
invocation template, and objective verification. Never promote a script containing credentials.

On resume, connections and process IDs may be gone. Reconnect with the existing login/session
skill, re-observe mutable state, then continue with mature task skills. Reconnecting is not a
reason to rediscover a known route or rewrite a known workflow.

## Script Contract

- Put temporary cross-project automation in the configured workspace `scripts/` directory. Put product code in the project tree.
- Accept targets, credentials, limits, and thresholds as arguments or environment variables. Do not bury task-specific values in control flow.
- Bound loops with time, attempt, and objective limits.
- Emit concise checkpoints containing the action, observation, current progress, and stop reason.
- Persist enough state to diagnose interruption, but re-observe external state after restart instead of assuming it is unchanged.
- Return a nonzero exit code for transport, parsing, invariant, or verification failure.
- When a registered stateful adapter owns a shared session, use that adapter and do not reconnect, log in, quit, or close its session from an action script. When no such adapter/tool exists, a bounded self-contained client may own its own connection lifecycle; make the ownership explicit and never assume its process or connection survives a restart.

## Process Lifecycle

- Every `exec` uses a managed process, waiting up to 10 seconds by default. `yield_time_ms` changes the response wait only. With `tty=true` or `stdin_open=true`, no total lifetime limit applies unless `timeout` is explicitly set; other commands inherit the configured total timeout, if any. `idle_timeout` applies only when explicitly set.
- Continue or poll with `write_stdin(process_id=...)`; output is incremental by default.
- Send exact `chars`, including `\n` when the target expects Enter.
- Request `tty=true` for REPLs, terminal clients, or programs whose behavior depends on a terminal.
- For pipe interaction set `stdin_open=true`; otherwise non-terminal stdin receives EOF. Use `write_stdin(close_stdin=true)` to close an interactive pipe.
- Poll while `has_more_output` is true, even after exit. The cursor advances only across returned output; buffer overflow is reported explicitly.
- Terminate abandoned processes explicitly. Session shutdown is only the final cleanup boundary.

## Verification

- Distinguish process success from task success. Exit code zero only proves the program returned normally.
- Verify the requested artifact, state transition, metric, or remote observation independently.
- For mutable systems, compare before and after state and record the delta.
- Repeated unchanged results warrant inspection, not an automatic ban. Polling and justified transient retries remain valid; change approach when the evidence indicates the current approach is ineffective.
