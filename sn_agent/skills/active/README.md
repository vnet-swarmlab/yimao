# sn_agent Active Skills

`active/` contains the built-in skills available to every `sn_agent` session.
Each skill is a directory whose required `SKILL.md` contains YAML frontmatter
(`name`, `description`, and optional `metadata`) followed by the procedure the
agent must follow after selecting it.

## Loading model

At the start of each turn, the agent receives a compact `[SKILL CATALOG]` with
the name, description, and absolute path of every available skill. A complete
`SKILL.md` is added to `[TASK SKILLS]` only for that turn when the user writes
`$skill-name`, the runtime explicitly selects it, or it declares an allowed
trigger/`always` policy.

No built-in skill is currently `always: true`. Use an explicit `$name` when one
of their procedures is required. A skill can guide execution, but it never
expands the user's authorization.

Skills may include `scripts/`, `references/`, and `assets/`. Resolve those
paths relative to the selected skill directory. Inspect a bundled script's
interface before running it; use targeted `grep`/`glob` and paginated reads for
large references rather than loading them wholesale.

## Available skills

| Skill | When to select it | Key behavior / requirements |
| --- | --- | --- |
| [`execution`](execution/SKILL.md) | Building or troubleshooting bounded automation, reusable scripts, or interactive process workflows. Not for an ordinary one-off tool call. | Prefer the smallest reliable mechanism; only script verified repetition; bound retries and loops; manage processes through `write_stdin`; independently verify the requested outcome. |
| [`skill-creator`](skill-creator/SKILL.md) | Designing, updating, structuring, validating, or packaging an AgentSkill. | Keep instructions concise; use progressive disclosure; place deterministic helpers in `scripts/` and detailed material in `references/`. Includes `init_skill.py`, `quick_validate.py`, and `package_skill.py`. |
| [`tmux`](tmux/SKILL.md) | Remote-controlling an interactive TTY/CLI whose input and pane output must be managed. | Available only on macOS/Linux with `tmux` on `PATH`. Prefer normal background `exec` for non-interactive work; use an isolated socket and clean up owned sessions. Includes session discovery and wait helpers. |

## Adding or changing a skill

Use `$skill-creator` when creating or changing a reusable skill. Keep the
directory name aligned with the frontmatter `name`, include only resources that
support the procedure, and avoid auxiliary READMEs or changelogs inside the
skill itself. To make a skill eligible for implicit loading, explicitly declare
`metadata.sn_agent.triggers` or `always: true` and ensure its dependencies are
also declared; otherwise it remains explicit-selection only.

## Source and precedence

Built-in skills in this directory are the base layer. Workspace and release
skills can be discovered in addition to them; a disabled skill name in
`agents.defaults.disabledSkills` is omitted from the catalog. When multiple
sources provide the same name, the runtime's skill loader resolves the winning
source before exposing or loading the body.
