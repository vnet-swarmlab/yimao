"""S0.2 task taxonomy v0 测试。"""

from sn_agent.eval import taxonomy
from sn_agent.eval.taxonomy import GENERAL, TASK_TYPES


class TestVocabulary:
    def test_all_task_types_includes_general(self):
        names = taxonomy.all_task_types()
        assert GENERAL in names
        assert "coding" in names and "interactive_env" in names
        # 无重复
        assert len(names) == len(set(names))

    def test_names_and_aliases_unique(self):
        names = {t.name for t in TASK_TYPES}
        aliases = [a for t in TASK_TYPES for a in t.aliases]
        assert len(aliases) == len(set(aliases))  # 别名无重复
        assert names.isdisjoint(set(aliases))     # 别名不与规范名冲突


class TestValidateNormalize:
    def test_is_valid(self):
        assert taxonomy.is_valid("coding")
        assert taxonomy.is_valid(GENERAL)
        assert not taxonomy.is_valid("nonsense")

    def test_normalize_canonical_and_alias(self):
        assert taxonomy.normalize("coding") == "coding"
        assert taxonomy.normalize("SWE") == "coding"          # 别名 + 大小写
        assert taxonomy.normalize("game_playing") == "interactive_env"

    def test_normalize_unknown_and_empty(self):
        assert taxonomy.normalize("whatever") == GENERAL
        assert taxonomy.normalize(None) == GENERAL
        assert taxonomy.normalize("  ") == GENERAL


class TestClassify:
    def test_empty_is_general(self):
        assert taxonomy.classify("") == GENERAL
        assert taxonomy.classify(None) == GENERAL

    def test_no_signal_is_general(self):
        assert taxonomy.classify("你好呀") == GENERAL

    def test_classifies_each_category(self):
        assert taxonomy.classify("帮我实现一个函数并修复这个 bug") == "coding"
        assert taxonomy.classify("上网搜索一下最新的资料") == "research"
        assert taxonomy.classify("解释一下这是什么？") == "qa"
        assert taxonomy.classify("统计这份数据并汇总成表格") == "data_analysis"
        assert taxonomy.classify("帮我撰写一篇报告的大纲") == "content_creation"
        assert taxonomy.classify("运行脚本并部署到服务器") == "automation"
        assert taxonomy.classify("在游戏里导航前往下一个副本") == "interactive_env"

    def test_remote_interaction_uses_generic_stateful_type(self):
        assert taxonomy.classify("在游戏里打怪升级换装备") == "interactive_env"
