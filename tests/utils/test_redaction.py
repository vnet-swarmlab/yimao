"""S0.1 凭据脱敏测试（设计文档 §536）。"""

from sn_agent.utils.redaction import REDACTED, redact_secrets


class TestRedactSecrets:
    def test_none_and_empty_passthrough(self):
        assert redact_secrets(None) is None
        assert redact_secrets("") == ""

    def test_plain_text_unchanged(self):
        # 不做通用 PII：普通业务/游戏文本原样保留
        text = "你走进铁匠铺，铁匠说：先攒够 500 两银子。"
        assert redact_secrets(text) == text

    def test_password_kv_redacted(self):
        assert redact_secrets("password=hunter2") == f"password={REDACTED}"
        assert redact_secrets("pwd: s3cr3t") == f"pwd: {REDACTED}"

    def test_prefixed_secret_key_redacted(self):
        # 允许 db_ / user- 等短前缀
        assert redact_secrets("db_password=abc123") == f"db_password={REDACTED}"
        assert redact_secrets("client_secret = 'xyz'") == f"client_secret = {REDACTED}"

    def test_quoted_value_redacted(self):
        assert redact_secrets('token="a b c"') == f'token={REDACTED}'

    def test_bearer_token_redacted(self):
        assert redact_secrets("Authorization: Bearer abcDEF12345") == \
            f"Authorization: {REDACTED}"

    def test_provider_key_shapes_redacted(self):
        assert redact_secrets("key sk-ant-abcdEFGH1234 end").count(REDACTED) == 1
        assert REDACTED in redact_secrets("use sk-abcdef0123456789XY now")
        assert REDACTED in redact_secrets("aws AKIAIOSFODNN7EXAMPLE tail")

    def test_only_secret_substring_replaced(self):
        # 只替换密钥子串，其余内容保留
        out = redact_secrets("连接游戏 password=abc 然后 look")
        assert out == f"连接游戏 password={REDACTED} 然后 look"

    def test_idempotent(self):
        once = redact_secrets("password=hunter2 and sk-ant-abcdEFGH1234")
        assert redact_secrets(once) == once

    def test_value_stops_at_delimiter(self):
        # URL query 中的 token 只脱敏该值，不吃掉后续参数
        out = redact_secrets("https://x/api?token=abc123&page=2")
        assert out == f"https://x/api?token={REDACTED}&page=2"


class TestChineseCredentialForms:
    """真实事故回归：checkpoint 已接 redact 却漏 1230 处——中文凭据形态未覆盖。"""

    def test_cn_password_label(self):
        assert redact_secrets("输入密码 123456 后登录") == f"输入密码 {REDACTED} 后登录"
        assert redact_secrets("口令：abc123 已保存") == f"口令：{REDACTED} 已保存"

    def test_cn_narrative_not_redacted(self):
        # "密码错误/密码为空" 是叙述不是值，不得误伤
        assert redact_secrets("密码错误，请重试") == "密码错误，请重试"

    def test_slash_pair_with_keyword_context(self):
        out = redact_secrets("账号worker/123456，角色段仑")
        assert out == f"账号worker/{REDACTED}，角色段仑"
        out = redact_secrets("192.0.2.10:8022 用 demo/123456 登录")
        assert out == f"192.0.2.10:8022 用 demo/{REDACTED} 登录"

    def test_slash_pair_with_ip_port_context(self):
        out = redact_secrets("连 192.0.2.10:8022（worker/123456，测试环境）")
        assert REDACTED in out and "123456" not in out

    def test_slash_pair_without_context_untouched(self):
        # 无凭据上下文的路径/版本号不受影响
        for text in ("改动 src/utils2 目录", "版本 v1/2024 发布",
                     "访问 example.com/path123 的登录页"):
            assert redact_secrets(text) == text

    def test_pair_idempotent(self):
        once = redact_secrets("账号worker/123456")
        assert redact_secrets(once) == once


class TestRedactTree:
    def test_recursive_string_redaction(self):
        from sn_agent.utils.redaction import redact_tree
        tree = {"tree": {"desc": "用 demo/123456 登录"}, "n": 1,
                "items": ["密码 123456", 42, None]}
        out = redact_tree(tree)
        assert out["tree"]["desc"] == f"用 demo/{REDACTED} 登录"
        assert out["items"][0] == f"密码 {REDACTED}"
        assert out["n"] == 1 and out["items"][1] == 42 and out["items"][2] is None

    def test_structured_secret_key_is_redacted(self):
        from sn_agent.utils.redaction import redact_tree

        out = redact_tree({"password": "secret123456", "nested": {"api_key": "abc"}})
        assert out == {
            "password": REDACTED,
            "nested": {"api_key": REDACTED},
        }
