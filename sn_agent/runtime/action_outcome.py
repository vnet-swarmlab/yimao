"""Domain-neutral normalization for tool and environment action results."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from sn_agent.runtime.observation import observation_envelope
from sn_agent.runtime.progress_monitor import structured_reward_signal_extractor

_SEMANTIC_FAILURES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "blocked",
        re.compile(r"(?im)^\s*blocked\s*[:：]"),
    ),
    (
        "timeout",
        re.compile(
            r"(?im)(?:^|\n)\s*(?:error[:：]\s*)?"
            r"(?:timed?\s+out\b|timeout\b(?!\s*=)|超时)"
        ),
    ),
    (
        "authentication",
        re.compile(
            r"(?im)(?:^|\n)\s*(?:error[:：]\s*)?(?:authentication\s+failed|"
            r"login\s+failed|invalid\s+(?:password|credential)|密码错误|认证失败|登录失败)"
        ),
    ),
    (
        "permission",
        re.compile(
            r"(?im)(?:^|\n)\s*(?:error[:：]\s*)?(?:permission\s+denied|"
            r"access\s+denied|没有权限|权限不足)"
        ),
    ),
    (
        "connection",
        re.compile(
            r"(?im)(?:^|\n)\s*(?:error[:：]\s*)?(?:connection\s+"
            r"(?:refused|reset|closed|lost)|broken\s+pipe|连接(?:被拒绝|重置|关闭|断开|失败))"
        ),
    ),
    (
        "invalid_action",
        re.compile(
            r"(?im)(?:^|\n)\s*(?:error[:：]\s*)?(?:command\s+not\s+found|"
            r"unknown\s+command|invalid\s+command|指令错误|未知命令|无效命令|没有这个命令)"
        ),
    ),
    (
        "precondition",
        re.compile(
            r"(?im)(?:^|\n)\s*(?:error[:：]\s*)?(?:precondition\s+failed|"
            r"missing\s+(?:required\s+)?(?:resource|dependency)|"
            r"前置条件(?:不满足|失败)|缺少(?:必要)?(?:资源|依赖))"
        ),
    ),
    # 以下五类针对**有状态环境**：环境明确拒绝了动作，但传输层是成功的。
    #
    # 刻意匹配**拒绝的语法形态**而非领域名词——写「你还没有」而不是「没有坐骑」，
    # 否则通用层会塞满某个环境的词汇，换环境全部失效。
    # 这几类不加行首锚：环境回执常嵌在大段输出中间（「五步蛇咬在你身上，你死了」）。
    (
        "precondition_unmet",
        re.compile(
            r"(?i)(?:你(?:还|尚)?没有|你不(?:能|会)|需要先|尚未拥有|必须先|"
            r"you\s+(?:don't|do\s+not)\s+have|you\s+need\s+(?:to|a)\b|"
            r"requires?\s+\w+\s+first|must\s+first\b)"
        ),
    ),
    (
        # 不含「不在这里」「看不到」这类过宽的串：它们会命中房间/场景的叙述文字
        # （实证：「皇帝不在这里也就息火了」把一次成功的 look 判成失败）。
        "target_absent",
        re.compile(
            r"(?i)(?:这?里?没有这个|没有这[个位样]|找不到|"
            r"向谁|no\s+such\b|not\s+found\b|(?:cannot|could\s+not)\s+find\b)"
        ),
    ),
    (
        "resource_exhausted",
        re.compile(
            r"(?i)(?:太累|累了|不够|耗尽|用完了|没力气|精力不足|气血不足|"
            # A bare ``exhausted`` token is common in source and diagnostic
            # logs. Match it only as a complete environment response line.
            r"(?:^|\n)\s*(?:you(?:'re|\s+are|\s+feel)?\s+)?exhausted[.!]?\s*(?:\n|$)|"
            r"not\s+enough\b|insufficient\b|out\s+of\s+\w+)"
        ),
    ),
    (
        "fatal",
        re.compile(
            r"(?i)(?:你死了|你已经死了|你[^\r\n。！？]{0,80}死了|"
            r"你的眼前一黑[，,]?接[著着]什么也不知道了|死亡了|被杀死|"
            r"you\s+(?:are|have)\s+died\b|you\s+died\b|killed\s+you\b)"
        ),
    ),
    (
        "no_effect",
        re.compile(
            r"(?i)(?:没有出路|这个方向没有|不是你能|无法|没有反应|没有变化|"
            r"nothing\s+happens\b|no\s+effect\b|cannot\s+go\b|can't\s+go\b)"
        ),
    ),
)

_FAILED_STATUSES = frozenset(
    {"error", "failure", "failed", "cancelled", "canceled", "rejected", "blocked"}
)
_RUNNING_STATUSES = frozenset({"running", "pending", "busy", "in_progress"})
_SUCCESS_TERMINALS = frozenset(
    {"success", "succeeded", "completed", "complete", "passed", "achieved", "done", "verified"}
)
_FAILURE_TERMINALS = frozenset(
    {"failure", "failed", "error", "blocked", "cancelled", "canceled", "aborted"}
)
_CONTENT_RESULT_TOOLS = frozenset(
    {"read_file", "list_dir", "grep", "glob", "web_search", "web_fetch", "context_resource_read"}
)


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _fingerprint(value: Any) -> str | None:
    if value is None:
        return None
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()[:20]


_EXTRA_SEMANTIC_FAILURES: list[tuple[str, re.Pattern[str]]] = []


def register_semantic_failure(kind: str, pattern: str | re.Pattern[str]) -> None:
    """注册领域特有的语义失败模式。

    通用层只认拒绝的**语法形态**，覆盖不到的领域词汇由适配器在此登记，
    核心模块不必为某个环境的词表买单。注册的模式在内置模式**之后**匹配，
    不会改变已有分类。
    """
    compiled = re.compile(pattern) if isinstance(pattern, str) else pattern
    _EXTRA_SEMANTIC_FAILURES.append((kind, compiled))


def _semantic_failure(value: Any) -> tuple[str | None, str | None]:
    if isinstance(value, str):
        text = value.strip()
    elif isinstance(value, dict):
        fields = (
            value.get("error"),
            value.get("message"),
            value.get("detail"),
            value.get("summary"),
            value.get("stderr"),
            value.get("output"),
        )
        text = "\n".join(str(item) for item in fields if isinstance(item, str)).strip()
        if not text:
            # An explicit structured success is authoritative.  Scanning the
            # entire payload would interpret nested inputs, source snippets,
            # or candidate claims (for example a command containing “not
            # found”) as the tool's own failure response.
            if str(value.get("status") or "").strip().lower() in {
                "ok", "success", "succeeded", "completed", "complete",
            }:
                return None, None
            text = _canonical_json(value).strip()
    else:
        text = _canonical_json(value).strip()
    if not text:
        return "empty_result", "empty result"
    # Stateful terminal output commonly contains ANSI SGR/cursor sequences
    # between every displayed fragment.  Match the human-visible response,
    # otherwise even an explicit death message can be recorded as ``running``.
    text = re.sub(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))", "", text)
    tail = text[-2000:]
    for kind, pattern in (*_SEMANTIC_FAILURES, *_EXTRA_SEMANTIC_FAILURES):
        match = pattern.search(tail)
        if match:
            return kind, match.group(0)[:160]
    return None, None


@dataclass(frozen=True, slots=True)
class ActionOutcome:
    """Canonical facts derived from one action without changing its raw result."""

    tool_name: str
    status: str
    failure_kind: str | None = None
    state: dict[str, Any] | None = None
    delta: dict[str, Any] | None = None
    progress: float | None = None
    terminal_outcome: str | None = None
    evidence_refs: tuple[str, ...] = ()
    state_fingerprint: str | None = None
    observation_fingerprint: str | None = None
    summary: str = ""

    @property
    def failed(self) -> bool:
        return self.status in {"failed", "blocked"}

    @property
    def explicit_progress(self) -> bool:
        return bool(self.delta) or self.progress is not None or bool(self.evidence_refs)

    def to_event_payload(self) -> dict[str, Any]:
        return asdict(self)


def normalize_action_outcome(
    tool_name: str,
    result: Any,
    event: dict[str, Any] | None = None,
) -> ActionOutcome:
    """Normalize transport, process, structured, and semantic result signals."""

    event = event or {}
    content_result = event.get("result_kind") == "content" or tool_name in _CONTENT_RESULT_TOOLS
    observation = None if content_result else result
    signal = structured_reward_signal_extractor(observation)
    envelope = observation_envelope(observation, transport_status=str(event.get("status") or ""))
    raw_status = str(event.get("status", "")).lower()
    failure_kind: str | None = None
    status = "success"

    if raw_status in {"rejected", "blocked"}:
        status = "blocked"
        failure_kind = "policy_or_strategy"
    elif raw_status == "error":
        status = "failed"
        failure_kind = "tool_error"

    if isinstance(result, dict) and not content_result:
        structured_status = str(result.get("status", "")).lower()
        exit_code = result.get("exit_code")
        if structured_status in _FAILED_STATUSES or result.get("timed_out") is True:
            status = "blocked" if structured_status == "blocked" else "failed"
            failure_kind = str(result.get("failure_category") or failure_kind or "tool_error")
        elif structured_status in _RUNNING_STATUSES and status == "success":
            status = "running"
        elif structured_status == "exited" and isinstance(exit_code, int) and exit_code != 0:
            status = "failed"
            failure_kind = str(result.get("failure_category") or "nonzero_exit")

    # Reader/search tools return content *about* failures. Their transport
    # status is authoritative; treating document text as an environment action
    # result turns logs and source code into false runtime failures.
    semantic_observation = bool(event.get("semantic_observation"))
    if (
        event.get("result_kind") == "content"
        or (event.get("result_kind") == "process" and not semantic_observation)
        or tool_name in _CONTENT_RESULT_TOOLS
    ) and status in {"success", "running"}:
        semantic_kind, semantic_detail = None, None
    else:
        semantic_kind, semantic_detail = _semantic_failure(result)
    if semantic_kind is not None and (
        status in {"success", "running"} or failure_kind == "tool_error"
    ):
        status = "failed"
        failure_kind = semantic_kind

    # ObservationEnvelope also understands explicit protocol JSON transported
    # inside a finished process/RPC result.  Direct dictionaries retain the
    # legacy extractor's metadata behavior.
    state = envelope.state if envelope.state is not None else signal.state
    delta = envelope.delta if envelope.delta is not None else signal.delta
    progress = envelope.progress if envelope.progress is not None else signal.progress
    evidence_refs = envelope.evidence_refs or signal.evidence_refs
    terminal = envelope.terminal_outcome or signal.terminal_outcome
    if terminal is not None:
        terminal_key = terminal.strip().lower()
        if terminal_key in _FAILURE_TERMINALS:
            status = "failed"
            failure_kind = failure_kind or "terminal_failure"
        elif terminal_key in _SUCCESS_TERMINALS and status not in {"failed", "blocked"}:
            status = "success"

    detail = semantic_detail or str(event.get("detail", "")).strip()
    if not detail:
        detail = _canonical_json(result)
    detail = " ".join(detail.split())[:240]
    return ActionOutcome(
        tool_name=tool_name,
        status=status,
        failure_kind=failure_kind,
        state=state,
        delta=delta,
        progress=progress,
        terminal_outcome=terminal,
        evidence_refs=evidence_refs,
        state_fingerprint=_fingerprint(state),
        observation_fingerprint=_fingerprint(result),
        summary=detail,
    )


def task_outcome_from_terminal(
    terminal_outcome: str | None,
    *,
    stop_reason: str,
    error: str | None,
) -> str:
    """Separate execution-loop completion from verified task completion."""

    # Control-plane handoffs and infrastructure pressure end only the current
    # execution lease.  A stale or root-scoped completion contract must not
    # turn those stops into a successful task event.
    if stop_reason in {
        "context_build_blocked",
        "goal_consultation",
        "goal_handoff",
        "provider_quota_exhausted",
        "output_recovery_failed",
    }:
        return "incomplete"
    if error or stop_reason in {"error", "tool_error", "cancelled", "empty_final_response"}:
        return "failed"
    if terminal_outcome:
        value = terminal_outcome.strip().lower()
        if value in _SUCCESS_TERMINALS:
            return "succeeded"
        if value in _FAILURE_TERMINALS:
            return "failed"
    # 预算耗尽（迭代数或 token）语义相同：循环跑完了，任务没验证完成。
    if stop_reason in {"max_iterations", "token_budget_exhausted"}:
        return "incomplete"
    return "unverified"
