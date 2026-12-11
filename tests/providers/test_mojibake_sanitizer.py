"""传输层兜底：乱码不得被送到上游（S4 层二）。

源头修复在 web_fetch 的编码判定，但乱码来源不止网页——终端输出、日志、
读文件都可能带进来。任何来源的整段乱码都会让网关拒掉**整个**请求，
而历史只增不减 ⇒ 一次污染，永久失败。
"""

from __future__ import annotations

from sn_agent.runtime.providers.base import LLMProvider


class TestCleanControlText:
    def test_control_bytes_are_still_removed(self):
        assert LLMProvider._clean_control_text("a\x00b\x07c") == "abc"

    def test_tabs_and_newlines_survive(self):
        assert LLMProvider._clean_control_text("a\tb\nc\r") == "a\tb\nc\r"

    def test_heavy_mojibake_is_collapsed(self):
        text = "�" * 50 + "abc"
        cleaned = LLMProvider._clean_control_text(text)
        assert "�" not in cleaned
        assert "undecodable characters removed" in cleaned

    def test_incidental_replacement_char_is_kept(self):
        """正常文本里偶发一个替换字符不该触发整段丢弃。"""
        text = "这是一段完全正常的中文内容，只有一个坏字符 � 混在里面。" * 5
        cleaned = LLMProvider._clean_control_text(text)
        assert "完全正常的中文内容" in cleaned

    def test_empty_text(self):
        assert LLMProvider._clean_control_text("") == ""

    def test_clean_text_is_untouched(self):
        text = "正常内容 with ascii"
        assert LLMProvider._clean_control_text(text) == text


class TestSanitizeMessages:
    def test_mojibake_message_is_replaced_before_sending(self):
        messages = [
            {"role": "user", "content": "正常任务"},
            {"role": "tool", "content": "�" * 200},
        ]
        cleaned = LLMProvider._sanitize_control_chars(messages)
        assert cleaned[0]["content"] == "正常任务"
        assert "�" not in cleaned[1]["content"]

    def test_untouched_messages_are_not_copied(self):
        messages = [{"role": "user", "content": "干净内容"}]
        assert LLMProvider._sanitize_control_chars(messages) is messages
