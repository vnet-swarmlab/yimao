"""Task taxonomy v0（Phase 0 产物：设计文档 §11 / §12）。

定义**通用 agent** 的任务类型（``task_type``）词表——judge 按 task_type 分层
度量一致率（§12 要求核心 task_type 一致率 ≥ 0.85）。

v0 纪律（简洁优先）：
- 词表 + 别名归一化 + **轻量关键词分类**（规则，非模型）；判不出时归入 ``general``。
- task_type 主要供离线评测/打标使用；任务创建方可显式指定，分类器只是缺省兜底。
"""

from __future__ import annotations

from dataclasses import dataclass

GENERAL = "general"  # 兜底类型：不属于任何已知类别


@dataclass(frozen=True)
class TaskType:
    """一个任务类型的定义：规范名 + 说明 + 别名 + 分类关键词。"""

    name: str
    description: str
    aliases: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()


# 通用 agent 的 v0 类型集合（按声明顺序作为分类平票时的优先级）。
TASK_TYPES: tuple[TaskType, ...] = (
    TaskType(
        "coding",
        "编写/修改/调试软件、实现功能、修复缺陷。",
        aliases=("code", "programming", "development", "swe"),
        keywords=(
            "代码", "实现", "函数", "重构", "调试", "编译", "编程", "脚本",
            "报错", "bug", "test", "import", "class ", "def ",
        ),
    ),
    TaskType(
        "research",
        "检索与汇集信息：搜索、浏览网页、查阅资料。",
        aliases=("information_retrieval", "search", "browse", "lookup"),
        keywords=(
            "搜索", "查一下", "查找", "检索", "资料", "来源", "最新", "调研",
            "网上", "浏览", "search", "google",
        ),
    ),
    TaskType(
        "qa",
        "基于已有知识或推理直接回答问题，无需外部动作。",
        aliases=("question_answering", "answer", "explain"),
        keywords=(
            "为什么", "是什么", "什么是", "解释", "含义", "区别", "如何理解", "?", "？",
        ),
    ),
    TaskType(
        "data_analysis",
        "处理/分析/转换结构化数据、计算、制表。",
        aliases=("analysis", "analytics", "spreadsheet"),
        keywords=(
            "分析", "统计", "数据", "表格", "计算", "求和", "平均", "汇总",
            "图表", "excel", "csv",
        ),
    ),
    TaskType(
        "content_creation",
        "产出文本/文档类交付物：写作、摘要、起草、翻译。",
        aliases=("writing", "authoring", "summarization"),
        keywords=(
            "写一篇", "撰写", "起草", "总结", "摘要", "润色", "翻译", "文案",
            "邮件", "报告", "大纲",
        ),
    ),
    TaskType(
        "automation",
        "通过工具/命令执行动作以改变状态：文件、shell、API、表单。",
        aliases=("tool_execution", "action", "ops"),
        keywords=(
            "执行", "运行", "部署", "创建文件", "删除", "批量", "自动", "调用",
            "安装", "配置", "提交",
        ),
    ),
    TaskType(
        "interactive_env",
        "在有状态的交互环境中多轮操作达成目标：游戏、浏览器、远程终端任务。",
        aliases=("game_playing", "game", "navigation"),
        keywords=(
            "游戏", "地图", "导航", "前往", "战斗", "攻击", "副本",
            "打怪", "装备", "关卡",
        ),
    ),
)

_BY_NAME: dict[str, TaskType] = {t.name: t for t in TASK_TYPES}
_ALIAS_TO_NAME: dict[str, str] = {
    alias: t.name for t in TASK_TYPES for alias in t.aliases
}


def all_task_types() -> list[str]:
    """返回全部规范类型名（含 ``general`` 兜底）。"""
    return [t.name for t in TASK_TYPES] + [GENERAL]


def is_valid(name: str) -> bool:
    """是否为合法规范类型名（含 ``general``）。"""
    return name == GENERAL or name in _BY_NAME


def normalize(name: str | None) -> str:
    """把类型名/别名归一化为规范名；未知或空归为 ``general``。"""
    if not name:
        return GENERAL
    key = name.strip().lower()
    if key == GENERAL or key in _BY_NAME:
        return key
    return _ALIAS_TO_NAME.get(key, GENERAL)


def classify(text: str | None) -> str:
    """按关键词命中数将自由文本分类到某个 task_type；无命中归 ``general``。

    v0 启发式：统计每类关键词在小写文本中的出现次数，取最高者；平票时按
    ``TASK_TYPES`` 声明顺序取先者。
    """
    if not text or not text.strip():
        return GENERAL
    lowered = text.lower()
    best_name = GENERAL
    best_score = 0
    for t in TASK_TYPES:
        score = sum(lowered.count(kw.lower()) for kw in t.keywords)
        if score > best_score:
            best_score = score
            best_name = t.name
    return best_name
