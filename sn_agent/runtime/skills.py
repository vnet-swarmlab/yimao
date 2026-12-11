"""Skills loader for agent capabilities."""

import json
import os
import re
import shutil
from html import escape
from pathlib import Path

import yaml

# Default builtin skills directory (relative to this file)
BUILTIN_SKILLS_DIR = Path(__file__).parent.parent / "skills" / "active"

# Opening ---, YAML body (group 1), closing --- on its own line; supports CRLF.
_STRIP_SKILL_FRONTMATTER = re.compile(
    r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?",
    re.DOTALL,
)
SKILL_CATALOG_MAX_CHARS = 6_000
# 单个 skill 正文的上限：超过它的技能改为按目录路径按需读取（渐进披露）。
SKILL_BODY_MAX_CHARS = 8_000
# 本轮全部选中 skill 的正文合计上限。与单个上限分开：两者共用一个数时，
# 第二个技能的正文会被第一个挤掉，而它排在后面的小技能反而能进——同一次
# 显式选择的结果取决于顺序。选中都是用户显式 $name 请求的，不该这样丢。
SKILL_BODY_TOTAL_MAX_CHARS = 24_000
# 合计预算之外，最多逐条列出多少个被延迟的技能（其余归到"见技能目录"一句）。
_DEFERRED_SKILL_LIST_MAX = 20


class SkillsLoader:
    """
    Loader for agent skills.

    Skills are markdown files (SKILL.md) that teach the agent how to use
    specific tools or perform certain tasks.
    """

    def __init__(
        self,
        workspace: Path,
        builtin_skills_dir: Path | None = None,
        disabled_skills: set[str] | None = None,
        additional_skill_roots: list[Path] | None = None,
    ):
        self.workspace = workspace
        self.workspace_skills = workspace / "skills"
        self.builtin_skills = builtin_skills_dir or BUILTIN_SKILLS_DIR
        self.disabled_skills = disabled_skills or set()
        self.additional_skill_roots = additional_skill_roots or []

    def _skill_entries_from_dir(self, base: Path, source: str, *, skip_names: set[str] | None = None) -> list[dict[str, str]]:
        if not base.exists():
            return []
        entries: list[dict[str, str]] = []
        for skill_dir in sorted(base.iterdir()):
            if not skill_dir.is_dir():
                continue
            skill_file = skill_dir / "SKILL.md"
            if not skill_file.exists():
                continue
            name = skill_dir.name
            if skip_names is not None and name in skip_names:
                continue
            entries.append({"name": name, "path": str(skill_file), "source": source})
        return entries

    def list_skills(
        self,
        filter_unavailable: bool = True,
        *,
        available_tools: set[str] | None = None,
    ) -> list[dict[str, str]]:
        """
        List all available skills.

        Args:
            filter_unavailable: If True, filter out skills with unmet requirements.

        Returns:
            List of skill info dicts with 'name', 'path', 'source'.
        """
        skills = self._skill_entries_from_dir(self.workspace_skills, "workspace")
        known_names = {entry["name"] for entry in skills}
        for root in self.additional_skill_roots:
            entries = self._skill_entries_from_dir(root, "release", skip_names=known_names)
            skills.extend(entries)
            known_names.update(entry["name"] for entry in entries)
        if self.builtin_skills and self.builtin_skills.exists():
            skills.extend(
                self._skill_entries_from_dir(self.builtin_skills, "builtin", skip_names=known_names)
            )

        if self.disabled_skills:
            skills = [s for s in skills if s["name"] not in self.disabled_skills]

        if filter_unavailable:
            return [
                skill
                for skill in skills
                if self._check_requirements(
                    self._get_skill_meta(skill["name"]),
                    available_tools=available_tools,
                )
            ]
        return skills

    def find_skill_path(self, name: str) -> Path | None:
        """按加载优先级（workspace → additional roots → builtin）定位 skill 的 SKILL.md。"""
        if not name or name in {".", ".."} or "/" in name or "\\" in name:
            return None
        roots = [self.workspace_skills, *self.additional_skill_roots]
        if self.builtin_skills:
            roots.append(self.builtin_skills)
        for root in roots:
            path = root / name / "SKILL.md"
            if path.exists():
                return path
        return None

    def load_skill(self, name: str) -> str | None:
        """
        Load a skill by name.

        Args:
            name: Skill name (directory name).

        Returns:
            Skill content or None if not found.
        """
        path = self.find_skill_path(name)
        return path.read_text(encoding="utf-8") if path else None

    def load_skills_for_context(self, skill_names: list[str]) -> str:
        """
        Load specific skills for inclusion in agent context.

        Args:
            skill_names: List of skill names to load.

        Returns:
            Formatted skills content.
        """
        # 正文与目录都保留真实路径；预算不足时整段延迟读取，不能把半截规则当作
        # 完整技能。降级永远保留 name + 真实路径，让模型能自己读全文——被延迟的
        # 技能不能从上下文里消失，否则显式请求就等于没请求。
        deferred = (
            "Body not injected: context budget. "
            "Read the ENTIRE SKILL.md at the path above before using this skill."
        )
        parts: list[str] = []
        remaining: list[str] = []
        used = 0
        for name in dict.fromkeys(skill_names):
            path = self.find_skill_path(name)
            if not path:
                continue
            with path.open(encoding="utf-8") as stream:
                markdown = stream.read(SKILL_BODY_MAX_CHARS + 1)
            header = f"<skill>\n<name>{escape(name)}</name>\n<path>{escape(str(path.resolve()))}</path>\n"
            body = self._strip_frontmatter(markdown)
            oversized = len(markdown) > SKILL_BODY_MAX_CHARS
            if oversized or used + len(header) + len(body) > SKILL_BODY_TOTAL_MAX_CHARS - 256:
                body = deferred
            section = header + body + "\n</skill>"
            if used + len(section) > SKILL_BODY_TOTAL_MAX_CHARS - 128:
                remaining.append(f"- {escape(name)}: `{escape(str(path.resolve()))}`")
                continue
            parts.append(section)
            used += len(section) + 7
        if remaining:
            # 放不下的仍按名字 + 真实路径列出，不再退化成一句匿名提示：
            # 显式请求过的技能必须可寻址，否则模型无从知道该读哪一个。
            shown, hidden = remaining[:_DEFERRED_SKILL_LIST_MAX], remaining[_DEFERRED_SKILL_LIST_MAX:]
            if hidden:
                shown.append(f"- 另有 {len(hidden)} 个见技能目录（skill catalog）。")
            parts.append(
                "Deferred by context budget; read these SKILL.md files directly:\n"
                + "\n".join(shown)
            )
        return "\n\n---\n\n".join(parts)

    def build_skills_summary(
        self,
        exclude: set[str] | None = None,
        *,
        available_tools: set[str] | None = None,
    ) -> str:
        """
        Build a summary of all skills (name, description, path, availability).

        This is used for progressive loading - the agent can read the full
        skill content using read_file when needed.

        Args:
            exclude: Set of skill names to omit from the summary.

        Returns:
            Markdown-formatted skills summary.
        """
        all_skills = self.list_skills(filter_unavailable=False)
        if not all_skills:
            return ""

        lines = ["Skill roots (search here for entries omitted by the catalog budget):"]
        used = len(lines[0]) + 1
        roots = [self.workspace_skills, *self.additional_skill_roots, self.builtin_skills]
        for root in dict.fromkeys(root.resolve() for root in roots if root):
            line = f"- `{root}`"
            if used + len(line) > SKILL_CATALOG_MAX_CHARS // 3:
                lines.append("Further roots omitted; consult the configured skill roots.")
                used += len(lines[-1]) + 1
                break
            lines.append(line)
            used += len(line) + 1
        lines.append("")
        used += 1
        for entry in all_skills:
            skill_name = entry["name"]
            if exclude and skill_name in exclude:
                continue
            meta = self._get_skill_meta(skill_name)
            available = self._check_requirements(
                meta, available_tools=available_tools,
            )
            desc = " ".join(str(self._get_skill_description(skill_name)).split())
            if len(desc) > 240:
                desc = desc[:237] + "..."
            if not self.allows_implicit_invocation(skill_name):
                desc = f"{desc} (explicit only: ${skill_name})"
            if available:
                line = f"- **{skill_name}** — {desc}  `{Path(entry['path']).resolve()}`"
            else:
                missing = self._get_missing_requirements(
                    meta, available_tools=available_tools,
                )
                suffix = f" (unavailable: {missing})" if missing else " (unavailable)"
                line = f"- **{skill_name}** — {desc}{suffix}  `{Path(entry['path']).resolve()}`"
            if used + len(line) > SKILL_CATALOG_MAX_CHARS - 200:
                lines.append("Additional skill metadata omitted by context budget. Discover SKILL.md files in the listed skill roots; never guess a script path.")
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)

    def _get_missing_requirements(
        self,
        skill_meta: dict,
        *,
        available_tools: set[str] | None = None,
    ) -> str:
        """Get a description of missing requirements."""
        requires = skill_meta.get("requires", {})
        required_bins = requires.get("bins", [])
        required_env_vars = requires.get("env", [])
        required_tools = requires.get("tools", [])
        return ", ".join(
            [f"CLI: {command_name}" for command_name in required_bins if not shutil.which(command_name)]
            + [f"ENV: {env_name}" for env_name in required_env_vars if not os.environ.get(env_name)]
            + [
                f"tool: {tool_name}"
                for tool_name in required_tools
                if available_tools is None or tool_name not in available_tools
            ]
        )

    def _get_skill_description(self, name: str) -> str:
        """Get the description of a skill from its frontmatter."""
        meta = self.get_skill_metadata(name)
        if meta and meta.get("description"):
            return meta["description"]
        return name  # Fallback to skill name

    def _strip_frontmatter(self, content: str) -> str:
        """Remove YAML frontmatter from markdown content."""
        if not content.startswith("---"):
            return content
        match = _STRIP_SKILL_FRONTMATTER.match(content)
        if match:
            return content[match.end():].strip()
        return content

    def _parse_sn_agent_metadata(self, raw: object) -> dict:
        """Extract sn_agent/openclaw metadata from a frontmatter field.

        ``raw`` may be a dict (already parsed by yaml.safe_load) or a JSON str.
        """
        if isinstance(raw, dict):
            data = raw
        elif isinstance(raw, str):
            try:
                data = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                return {}
        else:
            return {}
        if not isinstance(data, dict):
            return {}
        payload = data.get("sn_agent", data.get("openclaw", {}))
        return payload if isinstance(payload, dict) else {}

    def _check_requirements(
        self,
        skill_meta: dict,
        *,
        available_tools: set[str] | None = None,
    ) -> bool:
        """Check if skill requirements are met (bins, env vars)."""
        requires = skill_meta.get("requires", {})
        required_bins = requires.get("bins", [])
        required_env_vars = requires.get("env", [])
        required_tools = requires.get("tools", [])
        tools_ok = not required_tools or (
            available_tools is not None
            and all(tool in available_tools for tool in required_tools)
        )
        return (
            all(shutil.which(cmd) for cmd in required_bins)
            and all(os.environ.get(var) for var in required_env_vars)
            and tools_ok
        )

    def _get_skill_meta(self, name: str) -> dict:
        """Get sn_agent metadata for a skill (cached in frontmatter)."""
        raw_meta = self.get_skill_metadata(name) or {}
        return self._parse_sn_agent_metadata(raw_meta.get("metadata"))

    def get_always_skills(
        self, *, available_tools: set[str] | None = None,
    ) -> list[str]:
        """Get skills marked as always=true that meet requirements."""
        return [
            entry["name"]
            for entry in self.list_skills(
                filter_unavailable=True,
                available_tools=available_tools,
            )
            if (meta := self.get_skill_metadata(entry["name"]) or {})
            and self.allows_implicit_invocation(entry["name"])
            and (
                self._parse_sn_agent_metadata(meta.get("metadata")).get("always")
                or meta.get("always")
            )
        ]

    def get_skill_source(self, name: str) -> str | None:
        """Return the winning skill source using the same precedence as loading."""
        for entry in self.list_skills(filter_unavailable=False):
            if entry["name"] == name:
                return entry["source"]
        return None

    def allows_implicit_invocation(self, name: str) -> bool:
        """Honor per-skill policy; malformed policy fails closed to implicit use.

        agents/openai.yaml takes precedence over frontmatter. Dependencies remain
        declared in metadata.sn_agent.requires (including registered tool names).
        """
        metadata = self.get_skill_metadata(name) or {}
        policy = metadata.get("policy", {})
        path = self.find_skill_path(name)
        config = path.parent / "agents" / "openai.yaml" if path else None
        if config is not None and config.is_file():
            try:
                extra = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                return False
            if not isinstance(extra, dict):
                return False
            policy = extra.get("policy", policy)
        return isinstance(policy, dict) and policy.get("allow_implicit_invocation", True) is True

    def explicit_skills(self, query: str, *, available_tools: set[str] | None = None) -> list[str]:
        """Resolve $skill-name mentions only against enabled, available skills."""
        available = {
            entry["name"] for entry in self.list_skills(available_tools=available_tools)
        }
        mentions = re.findall(r"(?<![\w$])\$([\w][\w.-]*)", query)
        return list(dict.fromkeys(name for name in mentions if name in available))

    def triggered_skills(
        self, query: str, *, available_tools: set[str] | None = None,
    ) -> list[str]:
        """按技能**自声明**的触发词解析，与 ``$name`` 同属显式选择。

        触发词写在 ``metadata.sn_agent.triggers``（字符串数组），由懂该领域的
        作者维护，命中即注入正文：

            metadata: {"sn_agent":{"triggers":["YHMUD","炎黄群侠传","打铁"]}}

        刻意**不**从描述做词法猜测。实测中英混排的技能库上，词袋 + CJK bigram
        的误命中代价很高——"帮我写个脚本批量重命名文件"会拉进两个 MUD 领域技能
        的完整机制正文。自声明的触发词精确、可控，且不会随描述改写而漂移。

        大小写不敏感；空白或非字符串项忽略。技能仍需可用且允许隐式调用。
        """
        available = {
            entry["name"]
            for entry in self.list_skills(
                filter_unavailable=True, available_tools=available_tools,
            )
        }
        lowered = query.lower()
        matched: list[str] = []
        for name in sorted(available):
            if not self.allows_implicit_invocation(name):
                continue
            metadata = self._parse_sn_agent_metadata(
                (self.get_skill_metadata(name) or {}).get("metadata")
            )
            triggers = metadata.get("triggers")
            if not isinstance(triggers, list):
                continue
            if any(
                isinstance(trigger, str) and trigger.strip()
                and trigger.strip().lower() in lowered
                for trigger in triggers
            ):
                matched.append(name)
        return matched

    def get_skill_metadata(self, name: str) -> dict | None:
        """
        Get metadata from a skill's frontmatter.

        Args:
            name: Skill name.

        Returns:
            Metadata dict or None.
        """
        content = self.load_skill(name)
        if not content or not content.startswith("---"):
            return None
        match = _STRIP_SKILL_FRONTMATTER.match(content)
        if not match:
            return None
        try:
            parsed = yaml.safe_load(match.group(1))
        except yaml.YAMLError:
            return None
        if not isinstance(parsed, dict):
            return None
        # yaml.safe_load returns native types (int, bool, list, etc.);
        # keep values as-is so downstream consumers get correct types.
        metadata: dict[str, object] = {}
        for key, value in parsed.items():
            metadata[str(key)] = value
        return metadata
