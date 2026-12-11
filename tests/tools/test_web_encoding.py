"""web_fetch 的编码判定与乱码拒收。

实证故障（run 20260819-094329）：抓 mud.gameivy.com（GBK 老论坛，charset 只写在
HTML meta 里）时 httpx 的 ``r.text`` 按 UTF-8 解，得到整页 U+FFFD。乱码进入历史后，
后续每一次模型请求都被网关判 DataInspectionFailed——而历史只增不减，整个 run
再也无法恢复。所以这里宁可报错，也绝不把乱码送进上下文。
"""

from __future__ import annotations

import json
import os
from unittest.mock import patch

import pytest

from sn_agent.tools.implementations.web import (
    _MOJIBAKE_RATIO,
    WebFetchTool,
    _decode_body,
    _replacement_ratio,
)
from tests.tools.test_web_fetch_security import _fake_resolve_public

_GBK_TEXT = "上传总数：31 个\n注册用户：1473 个\n最新公告 2026-06-06"


class TestDecodeBody:
    def test_gbk_without_any_declaration(self):
        """实证故障的形态：HTTP 头无 charset、正文是 GBK。"""
        text, encoding, ratio = _decode_body(_GBK_TEXT.encode("gbk"), None)
        assert ratio == 0.0
        assert encoding == "gb18030"  # GBK/GB2312 的超集
        assert "上传总数" in text

    def test_http_header_declaration_wins(self):
        text, encoding, ratio = _decode_body(_GBK_TEXT.encode("gbk"), "gbk")
        assert encoding == "gbk"
        assert "注册用户" in text

    def test_html_meta_charset_is_honoured(self):
        raw = (
            b'<html><head><meta charset="gb2312"></head><body>'
            + _GBK_TEXT.encode("gbk")
            + b"</body></html>"
        )
        text, encoding, ratio = _decode_body(raw, None)
        assert encoding == "gb2312"
        assert ratio == 0.0
        assert "最新公告" in text

    def test_plain_utf8_is_unaffected(self):
        text, encoding, ratio = _decode_body("正常内容 hello".encode(), None)
        assert (encoding, ratio) == ("utf-8", 0.0)
        assert text == "正常内容 hello"

    def test_empty_body(self):
        assert _decode_body(b"", None) == ("", "utf-8", 0.0)

    def test_binary_garbage_is_reported_as_undecodable(self):
        _, _, ratio = _decode_body(os.urandom(400), None)
        assert ratio > _MOJIBAKE_RATIO

    def test_single_byte_encodings_never_win_by_default(self):
        """latin-1 之流能把任意字节解成「合法」字符，按替换字符打分会无脑胜出。"""
        _, encoding, _ = _decode_body(_GBK_TEXT.encode("gbk"), None)
        assert encoding not in {"latin-1", "iso-8859-1", "cp1252"}


class TestReplacementRatio:
    def test_clean_text_is_zero(self):
        assert _replacement_ratio("正常内容") == 0.0

    def test_empty_is_zero(self):
        assert _replacement_ratio("") == 0.0

    def test_counts_replacement_characters(self):
        assert _replacement_ratio("ab��") == 0.5


# ---------- 端到端：乱码必须被拒收，而不是塞进上下文 ----------


def _fake_response(raw: bytes, charset: str | None = None):
    class FakeResponse:
        status_code = 200
        url = "https://example.com/page"
        content = raw
        text = raw.decode("utf-8", errors="replace")
        charset_encoding = charset
        headers = {"content-type": "text/html"}

        def raise_for_status(self):
            pass

        def json(self):
            return {}

    return FakeResponse()


async def _run(raw: bytes, charset: str | None = None) -> dict:
    tool = WebFetchTool()

    async def _fake_get(self, url, **kwargs):
        return _fake_response(raw, charset)

    with patch("sn_agent.utils.network.socket.getaddrinfo", _fake_resolve_public), \
         patch("httpx.AsyncClient.get", _fake_get):
        return json.loads(await tool.execute(url="https://example.com/page"))


@pytest.mark.asyncio
async def test_gbk_page_is_decoded_not_mangled():
    raw = (
        '<html><head><meta charset="gb2312"><title>论坛</title></head>'
        f"<body><p>{_GBK_TEXT}</p></body></html>"
    ).encode("gbk")

    data = await _run(raw)

    assert "error" not in data
    assert "上传总数" in data["text"]
    assert "�" not in data["text"]


@pytest.mark.asyncio
async def test_undecodable_body_is_refused_instead_of_injected():
    """核心不变量：宁可这一步没用，也不能污染整个 run 的历史。"""
    data = await _run(os.urandom(2000))

    assert "error" in data
    assert "Undecodable" in data["error"]
    assert "text" not in data, "乱码绝不能进入返回给模型的正文"
