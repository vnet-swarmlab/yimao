"""Tests for LLMProvider control-character sanitization.

覆盖根因：终端/telnet 日志里的原始 C0 控制字节读入对话后，
会让上游网关以 "messages 参数非法"(error 1214) 拒绝请求。清洗层需在发请求前
剥除这些字节，同时保留 \t\n\r 与正常内容，且未命中时不做无谓拷贝。
"""

from sn_agent.runtime.providers.base import LLMProvider


class TestSanitizeControlChars:
    def test_strips_c0_control_bytes_from_string_content(self):
        # 模拟远程终端日志：含 CAN(0x18)/US(0x1f) 等控制字节
        poisoned = "\x18\x1f远程终端\x0b\x0c正常文本\x7f"
        msgs = [{"role": "tool", "tool_call_id": "t1", "content": poisoned}]
        result = LLMProvider._sanitize_control_chars(msgs)
        assert result[0]["content"] == "远程终端正常文本"

    def test_preserves_tab_newline_cr(self):
        text = "line1\n\tindented\r\nline2"
        msgs = [{"role": "user", "content": text}]
        result = LLMProvider._sanitize_control_chars(msgs)
        assert result[0]["content"] == text

    def test_cleans_text_blocks_in_list_content(self):
        msgs = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "bad\x00byte"},
                {"type": "image_url", "image_url": {"url": "http://x"}},
            ],
        }]
        result = LLMProvider._sanitize_control_chars(msgs)
        assert result[0]["content"][0]["text"] == "badbyte"
        # 非文本块原样保留
        assert result[0]["content"][1]["type"] == "image_url"

    def test_no_control_chars_returns_same_object(self):
        msgs = [{"role": "user", "content": "clean"}]
        result = LLMProvider._sanitize_control_chars(msgs)
        assert result is msgs  # 未命中不复制

    def test_does_not_mutate_input(self):
        original = [{"role": "tool", "content": "x\x18y"}]
        LLMProvider._sanitize_control_chars(original)
        assert original[0]["content"] == "x\x18y"  # 原对象未被改动

    def test_applied_through_sanitize_empty_content(self):
        # _sanitize_empty_content 是各 provider 的公共入口，应顺带清洗控制字节
        msgs = [{"role": "tool", "tool_call_id": "t1", "content": "log\x18data"}]
        result = LLMProvider._sanitize_empty_content(msgs)
        assert result[0]["content"] == "logdata"
