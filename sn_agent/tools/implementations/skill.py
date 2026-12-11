"""自建 skill 工具：让 agent 运行时把悟到的流程沉淀成可复用 skill 并即时加载。

内核自扩展（用户需求）：agent 中途总结出一套可复用做法 → `skill(action="create", …)`
落一份 SKILL.md 到 ``<data>/skills/``（已挂进 ContextBuilder 的 additional_skill_roots）。
- **本轮即用**：create 的结果直接回显 skill 正文，当场进入对话上下文。
- **下次按需选择**：文件持久化，下个 run 默认只进入技能目录，不自动加载正文。
与离线进化沉淀的 evolved-skill 互补——这条是 agent **运行时自发**的。
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from sn_agent.tools.base import Tool, tool_parameters
from sn_agent.tools.schema import BooleanSchema, StringSchema, tool_parameters_schema

_MAX_BODY = 4000
_SLUG_RE = re.compile(r"[^0-9A-Za-z一-鿿]+")
_SECRET_RE = re.compile(
    r"(?im)(?:password|passwd|pwd|api[_-]?key|token)\s*[=:]\s*['\"]?[^\s'\"]+"
)
_CONNECTION_LIFECYCLE_RE = re.compile(
    r"(?i)(?:socket\.create_connection|asyncio\.open_connection|telnetlib\.|"
    r"\bnc\s+[^\n]+|send_line\([^\n]*(?:quit|logout)|\.close\(\))"
)


def _slug(name: str) -> str:
    """skill 目录名：保留中英文数字，其余压成 '-'；空则回退 'skill'。"""
    s = _SLUG_RE.sub("-", (name or "").strip()).strip("-")
    return s[:60] or "skill"


@tool_parameters(
    tool_parameters_schema(
        action=StringSchema(
            "create=把一套可复用做法沉淀成 skill 并即时加载（同名即覆盖更新）；"
            "promote=把已经独立验证成功的脚本晋级为带执行与验收契约的 skill；"
            "list=列出已自建的 skill。",
            enum=["create", "promote", "list"],
        ),
        name=StringSchema("skill 名（简短、可辨识；作标识与目录名）。",
                          nullable=True, max_length=60),
        desc=StringSchema(
            "一句话说明【何时该用】这个 skill——触发判据，写清楚才会被正确复用。",
            nullable=True, max_length=200),
        body=StringSchema(
            "skill 正文（markdown）：可复用的流程/规则/注意事项，越具体越好。",
            nullable=True, max_length=_MAX_BODY),
        always=BooleanSchema(
            description="兼容旧 always 元数据，默认 false；非内置技能仍按需选择，不常驻正文。", nullable=True),
        script=StringSchema(
            "promote时必填：已经验证成功的脚本路径；相对路径以当前项目为基准，"
            "workspace脚本使用资产清单中的绝对路径。", nullable=True, max_length=500),
        command=StringSchema(
            "promote时必填：参数化调用模板。", nullable=True, max_length=500),
        preconditions=StringSchema(
            "promote时必填：执行前必须满足或重新观察的条件。", nullable=True, max_length=1000),
        verification=StringSchema(
            "promote时必填：成功证据，以及以后每次执行的验收方法。",
            nullable=True, max_length=1500),
        required=["action"],
    )
)
class SkillTool(Tool):
    """运行时自建 + 即时加载可复用 skill（内核自扩展）。"""

    def __init__(
        self, skills_dir: str | Path, workspace: str | Path | None = None,
        project_dir: str | Path | None = None,
    ) -> None:
        self.skills_dir = Path(skills_dir).expanduser().resolve()
        self.workspace = Path(workspace).expanduser().resolve() if workspace else None
        self.project_dir = Path(project_dir).expanduser().resolve() if project_dir else None

    @property
    def name(self) -> str:
        return "skill"

    @property
    def description(self) -> str:
        return (
            "沉淀可复用 skill 并即时加载：当你悟出一套值得复用的流程/规则时，用 "
            "action='create' 把它存成 skill——本轮立即可用，之后按任务需要选择。"
            "当实验脚本已经得到客观成功证据时，用 action='promote' 晋级；"
            "同类目标优先复用成熟 skill，不要重新探索或复制版本脚本。"
            "更新已有 skill 也用 create（同名即覆盖，正文写完整新版），"
            "不要用 edit_file 直接改 skill 文件。"
            "action='list' 查看已自建的 skill。"
        )

    async def execute(
        self,
        action: str,
        name: str | None = None,
        desc: str | None = None,
        body: str | None = None,
        always: bool | None = None,
        script: str | None = None,
        command: str | None = None,
        preconditions: str | None = None,
        verification: str | None = None,
    ) -> str:
        if action == "list":
            return self._list()
        if action == "create":
            return self._create(name, desc, body, always)
        if action == "promote":
            return self._promote(
                name, desc, script, command, preconditions, verification, always,
            )
        return f"Error: 未知 action {action!r}；用 create 或 list。"

    def _list(self) -> str:
        if not self.skills_dir.exists():
            return "还没有自建 skill。"
        rows = []
        for d in sorted(self.skills_dir.iterdir()):
            md = d / "SKILL.md"
            if md.exists():
                rows.append(f"- {d.name}：{self._desc_of(md)}")
        return "已自建 skill：\n" + "\n".join(rows) if rows else "还没有自建 skill。"

    @staticmethod
    def _desc_of(md: Path) -> str:
        for line in md.read_text(encoding="utf-8").splitlines():
            if line.startswith("description:"):
                return line.split(":", 1)[1].strip().strip('"')
        return ""

    def _create(
        self, name: str | None, description: str | None,
        body: str | None, always: bool | None,
    ) -> str:
        name = (name or "").strip()
        description = (description or "").strip()
        body = (body or "").strip()
        if not name or not description or not body:
            return "Error: create 需要 name、description、body 三者都非空。"
        if body.startswith("---"):
            return "Error: skill 正文不能以 '---' 开头（会破坏 frontmatter）。"
        always = False if always is None else bool(always)

        slug = _slug(name)
        skill_dir = self.skills_dir / slug
        skill_dir.mkdir(parents=True, exist_ok=True)
        front = [
            "---",
            f"name: {name}",
            f'description: "{description}"',
        ]
        if always:
            front.append("always: true")
        front.append("---")
        (skill_dir / "SKILL.md").write_text(
            "\n".join(front) + "\n\n" + body + "\n", encoding="utf-8",
        )
        # 回显正文供本轮参考；之后仅进入技能目录，按需选择。
        scope = "按需，之后可加载"
        return (
            f"已沉淀 skill「{name}」（{scope}，文件：{skill_dir / 'SKILL.md'}），"
            f"下次 run 按需选择。更新时同名 create 即覆盖。本轮即刻可用：\n\n"
            f"### Skill: {name}\n{body}"
        )

    def _resolve_script(self, value: str) -> Path | None:
        raw = Path(value).expanduser()
        # Runtime instances use the same project base as filesystem/exec tools.
        # Standalone callers without a project retain their configured workspace.
        base = self.project_dir or self.workspace or Path.cwd()
        path = (raw if raw.is_absolute() else base / raw).resolve()
        roots = [root for root in (self.workspace, self.project_dir) if root is not None]
        if roots and not any(path == root or root in path.parents for root in roots):
            return None
        return path if path.is_file() else None

    def _promote(
        self, name: str | None, description: str | None, script: str | None,
        command: str | None, preconditions: str | None, verification: str | None,
        always: bool | None,
    ) -> str:
        fields = [name, description, script, command, preconditions, verification]
        if any(not str(item or "").strip() for item in fields):
            return (
                "Error: promote需要name、desc、script、command、preconditions和verification；"
                "没有客观成功证据的实验脚本不能晋级。"
            )
        source = self._resolve_script(str(script))
        if source is None:
            return "Error: script必须是workspace或当前项目内已存在的文件。"
        source_text = source.read_text(encoding="utf-8", errors="replace")
        if _SECRET_RE.search(source_text):
            return "Error: 脚本疑似包含硬编码凭据；请改为参数或环境变量后再晋级。"
        if _CONNECTION_LIFECYCLE_RE.search(source_text):
            return (
                "Error: 动作脚本包含连接/登录/退出生命周期；请改为调用持续会话适配器，"
                "脚本只保留已经验证且确需重复的动作编排。"
            )

        slug = _slug(str(name))
        skill_dir = self.skills_dir / slug
        scripts_dir = skill_dir / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        target = scripts_dir / source.name
        shutil.copy2(source, target)
        always_value = False if always is None else bool(always)
        front = [
            "---", f"name: {str(name).strip()}",
            f'description: "{str(description).strip()}"',
        ]
        if always_value:
            front.append("always: true")
        front.extend(["---", ""])
        body_text = "\n".join([
            "# 成熟可复用技能", "",
            "此技能来自已经成功执行并独立验证的脚本。遇到匹配目标时优先复用，",
            "不要重新探索同一流程。外部状态可能变化，执行前必须重新观察前置条件。", "",
            "## 前置条件", "", str(preconditions).strip(), "",
            "## 执行", "", f"脚本：`{target}`", "", f"调用模板：`{str(command).strip()}`", "",
            "## 验收与证据", "", str(verification).strip(), "",
            "退出码为0只表示程序结束；每次仍须按上述标准验证真实目标状态。", "",
            "## 来源", "", f"由 `{source}` 晋级。",
        ])
        (skill_dir / "SKILL.md").write_text(
            "\n".join(front) + body_text + "\n", encoding="utf-8",
        )
        return (
            f"已将验证成功的脚本晋级为成熟skill「{str(name).strip()}」：{skill_dir}。"
            "本轮即可复用，下次run/resume按需选择；执行前仍需检查前置条件。"
        )
