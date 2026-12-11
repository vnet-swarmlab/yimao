"""Direct Action control surface; the execution runner is shared with Goal mode."""

from __future__ import annotations

from typing import Any

from sn_agent.evolver.deployer import deployed_rules_path, recipes_store_path
from sn_agent.runtime.fragment_store import Chunk, FragmentStore
from sn_agent.runtime.hook import AgentHook, AgentHookContext

# Direct Action applies the same gameplay source boundary without Goal coordination.
GAMEPLAY_SOURCE_POLICY_COMMON = (
    "\n游戏任务信息来源规则：执行游戏任务时，只能通过实际游戏交互、"
    "游戏内帮助及真实回执了解机制与路线。不得下载、读取、搜索或分析游戏服务端源码，"
    "包括本地副本、远程仓库、镜像、缓存和历史轨迹中的源码片段；不得通过其他代理代查。"
    "不得从源码生成地图、攻略或任务解法，也不得将此前从源码推导的结论作为游戏证据；"
    "必须回到游戏内独立验证。"
    "允许编写、检查和调试自己用于连接游戏、处理回执或执行操作的客户端脚本。"
    "本规则针对执行游戏任务，不限制用户明确要求的本项目开发和代码排查。\n"
)

ACTION_ONLY_RULES = (
    "You are the Action Agent. The user's current task is your task. Work through it "
    "autonomously with the available tools, inspect actual results, and decide when to "
    "answer the user. Distinguish observed success from assumptions; explain unfinished "
    "work accurately. Preserve a live environment process across turns when interaction "
    "continues. Keep temporary scripts in the absolute script directory shown in the "
    "system context, validate Python scripts with script_validate, and run them through "
    "exec. Put requested project outputs in the user's specified location. Reuse suitable "
    "existing scripts. "
    "Follow the current user's instructions and verified environment evidence."
    + GAMEPLAY_SOURCE_POLICY_COMMON
)


class DirectActionHook(AgentHook):
    """Inject current-task rules and memory without Goal state or control tools."""

    def __init__(self, session: Any) -> None:
        super().__init__(reraise=True)
        self.session = session
        if not getattr(getattr(session.config, "evolution", None), "enable", False):
            self.rules = FragmentStore()
            return
        self.rules = FragmentStore.load(
            recipes_store_path(session._assets_data_root, session._release_stage)
        )
        if not self.rules.all_recipes():
            legacy = deployed_rules_path(session._assets_data_root, session._release_stage)
            if legacy.exists():
                text = legacy.read_text(encoding="utf-8").strip()
                if text:
                    recipe = self.rules.add_chunk(
                        ("*", "default"), Chunk(
                            chunk_id="legacy-deployed-rules",
                            text="Legacy deployed rules",
                            fix_text=text,
                        ),
                    )
                    recipe.state = "validated"

    async def before_iteration(self, context: AgentHookContext) -> None:
        session = self.session
        messages: list[dict[str, str]] = []  # memory policy lives in the S1 session context
        task = str(session._session_meta.get("task") or "")
        deployed = self.rules.build_system_section((task, "default")) if task else ""
        rules = ACTION_ONLY_RULES + ("\n\n" + deployed if deployed else "")
        messages.insert(0, {"role": "system", "content": (
            "[ACTION RULES — CURRENT TASK]\n" + rules + "\n[/ACTION RULES]"
        )})
        context.set_fixed_context_messages(messages)
