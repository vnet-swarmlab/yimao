"""凭据脱敏（Phase 0：设计文档 §536 —— trace 落盘前脱敏与凭据保护）。

在 trace / transcript / memory.md 落盘前，把常见凭据与密钥替换为占位符
``[REDACTED]``，避免 working_memory / transcript / history.jsonl 泄漏
密码、API key、token 等敏感信息。

v0 纪律（简洁优先）：
- 只匹配**高精度**的密钥形态（已知前缀）与凭据键的 ``key=value`` 结构，
  不做通用 PII（姓名/邮箱等）脱敏，以免污染正常业务/游戏文本。
- 只替换密钥**子串**，不整体清空文本——因此 working_memory 落盘后仍可恢复
  非敏感内容，仅敏感处变为占位符。
- 幂等：``redact_secrets(redact_secrets(x)) == redact_secrets(x)``。

后续（超出 v0）：凭据迁移到单独受控存储，实现跨 run 的安全续用（见 §4.2 恢复策略）。
"""

from __future__ import annotations

import re

REDACTED = "[REDACTED]"

# 已知前缀的密钥形态，高精度、几乎不会误伤普通文本。先于 key=value 规则执行，
# 保证 "Authorization: Bearer xxx" 这类先被整段命中。
_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{8,}"),   # HTTP Bearer token
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{8,}"),           # Anthropic API key
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),              # OpenAI 等 sk- 形态
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                  # AWS Access Key ID
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),          # GitHub token
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}"),       # Slack token
)

# 凭据键名（大小写不敏感），允许 ``db_`` / ``user-`` 等短前缀。其后
# ``[:=]`` 分隔的值（含引号内容）会被脱敏。
_SECRET_KEY = (
    r"(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token"
    r"|refresh[_-]?token|token|authorization|auth[_-]?token"
    r"|private[_-]?key|client[_-]?secret)"
)
_KV_PATTERN = re.compile(
    r"(?i)([A-Za-z0-9]{0,20}[_\-]?" + _SECRET_KEY + r")"   # group1: 键（含可选前缀）
    r"(\s*[:=]\s*)"                                          # group2: 分隔符
    r"(\"[^\"]*\"|'[^']*'|`[^`]*`|[^\s,;&]+)"               # group3: 值（引号或非分隔符段）
)
_SECRET_KEY_PATTERN = re.compile(
    r"(?i)^[A-Za-z0-9]{0,20}[_\-]?" + _SECRET_KEY + r"$"
)

# 中文语境密码标签：``密码 123456`` / ``口令：abc123``。值须含字母或数字，
# 避免误伤"密码错误"、"密码为空"这类叙述文本（真实实证：checkpoint 已接
# redact 却漏 1230 处，就是这些中文形态没被旧规则覆盖）。
_CN_SECRET_PATTERN = re.compile(
    r"(密码|口令)(\s*[:：=为是]?\s*)((?=[^\s，。;、]*[0-9A-Za-z])[^\s，。;、\"'）)]{3,32})"
)

# ``账号/密码`` 斜杠对（demo/123456）：右侧须含数字。单独出现误伤太大
# （src/utils2 这类路径），因此仅在**凭据上下文窗口**内脱敏：附近出现
# 账号/密码/登录/user/pwd 等关键词，或 IP:端口（连接凭据的典型伴生形态）。
_PAIR_PATTERN = re.compile(
    # 左边界用负后顾而非 \b：CJK 也是 \w（"账号worker" 的 号→w 无 \b）；排除 "."
    # 让 example.com/path123 这类域名/路径天然不命中。
    r"(?<![A-Za-z0-9_./])([A-Za-z][A-Za-z0-9_]{1,19})/"
    r"((?=[^\s/，。;、]*\d)[^\s/，。;、\"'）（()]{3,24})"
)
_PAIR_CONTEXT_KEYWORDS = (
    "账号", "帐号", "账户", "用户", "密码", "口令", "凭据", "登录", "登陆",
    "user", "pwd", "password", "login", "credential",
)
_IP_PORT_RE = re.compile(r"\d{1,3}(?:\.\d{1,3}){3}\s*[:：]\s*\d{2,5}")


def _redact_credential_pairs(text: str) -> str:
    """带上下文门控的 name/secret 斜杠对脱敏（只替换斜杠右侧的密文部分）。"""
    pieces: list[str] = []
    last = 0
    for match in _PAIR_PATTERN.finditer(text):
        window = text[max(0, match.start() - 24): match.end() + 8].lower()
        in_context = (
            any(k in window for k in _PAIR_CONTEXT_KEYWORDS)
            or _IP_PORT_RE.search(window) is not None
        )
        if not in_context:
            continue
        pieces.append(text[last:match.start(2)])
        pieces.append(REDACTED)
        last = match.end(2)
    pieces.append(text[last:])
    return "".join(pieces)


def redact_secrets(text: str | None) -> str | None:
    """把文本中的凭据/密钥替换为 ``[REDACTED]``。``None`` / 空串原样返回。"""
    if not text:
        return text
    result = text
    for pattern in _TOKEN_PATTERNS:
        result = pattern.sub(REDACTED, result)
    result = _KV_PATTERN.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", result)
    result = _CN_SECRET_PATTERN.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", result)
    return _redact_credential_pairs(result)


def redact_tree(value):
    """递归脱敏任意 JSON 树中的字符串值（dict/list 结构与非字符串标量原样保留）。

    给"整棵结构落盘"的路径用（goal_state / 存量清洗）：逐字符串值处理，
    不在序列化文本上做替换，零 JSON 破坏风险。
    """
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [redact_tree(item) for item in value]
    if isinstance(value, dict):
        return {
            key: REDACTED if _SECRET_KEY_PATTERN.match(str(key)) else redact_tree(item)
            for key, item in value.items()
        }
    return value
