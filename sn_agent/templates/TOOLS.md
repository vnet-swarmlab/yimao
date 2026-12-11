# Tool Usage Notes

Tool signatures are provided automatically via function calling.
This file documents non-obvious constraints and usage patterns.

## task_plan — Execution Planning

- Use `task_plan` for non-trivial multi-step tasks, especially code changes, debugging, research, or operations with verification.
- Send the full current plan each time you update it.
- Use statuses: `pending`, `in_progress`, `completed`, `blocked`.
- Keep at most one step `in_progress`.
- `completed` records reported completion. Optional evidence is verified separately; no focus/strategy IDs or verification ceremony are required to update a plan.
- Do not use `task_plan` for very small one-step questions.

## exec — Safety Limits

- All commands use managed processes; the default wait is 10s, then return control without killing the process. `tty=true` or `stdin_open=true` has no total lifetime limit unless `timeout` is explicitly set. Other commands inherit the configured total timeout, if any. `idle_timeout` is an optional inactivity limit and is disabled unless explicitly set.
- Dangerous commands are blocked (rm -rf, format, dd, shutdown, etc.)
- Output is paged (10,000 bytes per exec response, 1 MB retained buffer). Read remaining pages with `write_stdin` while `has_more_output` is true, including after exit. `omitted_bytes` reports buffer overflow.
- `restrictToWorkspace` config can limit file access to the workspace
- Continue long commands via their `process_id`; use `tty=true` for terminal interaction or `stdin_open=true` for a writable pipe. Noninteractive stdin is closed by default; `write_stdin(close_stdin=true)` sends EOF to a pipe. Prefer direct commands or existing clients before creating automation.
- Prefer commands that print concise status and save full transcripts to files you can inspect later.

## python — Persistent Interpreter

- One interpreter per session; variables, functions, threads and open connections persist across calls and goal switches, but not across a program restart or `reset=true`.
- Define a client or helper once, then call it in later calls. A loop that reads each reply, decides, waits for completion and continues belongs inside one call, not in many tool calls.
- A call returns when the code finishes or after `wait_ms` with `status=running`; the code keeps running. `wait_ms` is only the wait for the result, not a delay between operations in the code.
- Poll a running call with empty `code`; stop it with `interrupt=true` (state is kept); a run is interrupted after `timeout` seconds (default 1800). Code that ignores the interrupt forces a restart and loses state.
- stdout/stderr are returned (paged at 10,000 characters; `has_more_output` means poll again) along with the value of a final expression. The working directory is the task workspace; `workspace/scripts` is importable.
- Do not run two loops that write to the same connection at once; check `status` before starting another run.

## glob — File Discovery

- Use `glob` to find files by pattern before falling back to shell commands
- Simple patterns like `*.py` match recursively by filename
- Use `entry_type="dirs"` when you need matching directories instead of files
- Use `head_limit` and `offset` to page through large result sets
- Prefer this over `exec` when you only need file paths

## grep — Content Search

- Use `grep` to search file contents inside the workspace
- Default behavior returns only matching file paths (`output_mode="files_with_matches"`)
- Supports optional `glob` filtering plus `context_before` / `context_after`
- Supports `type="py"`, `type="ts"`, `type="md"` and similar shorthand filters
- Use `fixed_strings=true` for literal keywords containing regex characters
- Use `output_mode="files_with_matches"` to get only matching file paths
- Use `output_mode="count"` to size a search before reading full matches
- Use `head_limit` and `offset` to page across results
- Prefer this over `exec` for code and history searches
- Binary or oversized files may be skipped to keep results readable

## cron — Scheduled Reminders

- Please refer to cron skill for usage.
