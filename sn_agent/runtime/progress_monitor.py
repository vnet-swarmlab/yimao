"""在线进度监测：识别工具成功但任务没有获得新证据的停滞。"""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any

# 进度提取器签名：一条工具结果（结构化 dict 或文本）→ 客观进度标量。
# 无进度信号返回 None。核心只接受显式协议，不猜测任何领域状态字段。
ProgressExtractor = Callable[["Any"], "float | None"]
ProgressSourceFilter = Callable[["Any", "Any"], bool]


@dataclass(frozen=True, slots=True)
class StructuredRewardSignal:
    """Optional domain-neutral fields emitted by an environment adapter."""

    progress: float | None = None
    state: dict[str, Any] | None = None
    delta: dict[str, Any] | None = None
    terminal_outcome: str | None = None
    confidence: float = 0.0
    progress_kind: str | None = None
    progress_unit: str | None = None
    progress_minimum: float | None = None
    progress_maximum: float | None = None
    progress_scale: float | None = None
    action_units: float | None = None
    evidence_refs: tuple[str, ...] = ()


def structured_reward_signal_extractor(result: Any) -> StructuredRewardSignal:
    if not isinstance(result, dict):
        return StructuredRewardSignal()
    progress = result.get("progress")
    confidence = result.get("confidence", 1.0 if progress is not None else 0.0)
    progress_kind = progress_unit = None
    progress_minimum = progress_maximum = progress_scale = None
    if isinstance(progress, dict):
        confidence = progress.get("confidence", confidence)
        progress_kind = str(progress["kind"]) if progress.get("kind") is not None else None
        progress_unit = str(progress["unit"]) if progress.get("unit") is not None else None
        for key, target in (
            ("minimum", "minimum"),
            ("maximum", "maximum"),
            ("scale", "scale"),
        ):
            value = progress.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if target == "minimum":
                    progress_minimum = float(value)
                elif target == "maximum":
                    progress_maximum = float(value)
                else:
                    progress_scale = float(value)
        progress = progress.get("value")
    if isinstance(progress, bool) or not isinstance(progress, (int, float)):
        progress = None
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        confidence = 0.0
    terminal = result.get("terminal_outcome")
    reward_signals = result.get("reward_signals")
    reward_signals = reward_signals if isinstance(reward_signals, dict) else {}
    action_units_value = reward_signals.get("action_units", result.get("action_units"))
    action_units = (
        float(action_units_value)
        if isinstance(action_units_value, (int, float))
        and not isinstance(action_units_value, bool)
        and float(action_units_value) > 0
        else None
    )
    evidence_value = reward_signals.get("evidence_refs", result.get("evidence_refs", []))
    evidence_refs = (
        tuple(str(item) for item in evidence_value if item)
        if isinstance(evidence_value, list)
        else ()
    )
    return StructuredRewardSignal(
        progress=float(progress) if progress is not None else None,
        state=result.get("state") if isinstance(result.get("state"), dict) else None,
        delta=result.get("delta") if isinstance(result.get("delta"), dict) else None,
        terminal_outcome=str(terminal) if terminal is not None else None,
        confidence=min(1.0, max(0.0, float(confidence))),
        progress_kind=progress_kind,
        progress_unit=progress_unit,
        progress_minimum=progress_minimum,
        progress_maximum=progress_maximum,
        progress_scale=progress_scale,
        action_units=action_units,
        evidence_refs=evidence_refs,
    )


def structured_progress_extractor(result: Any) -> float | None:
    """Read the domain-neutral ``progress`` result contract.

    Tools may return ``{"progress": 0.5}`` or
    ``{"progress": {"value": 12, ...}}``. No other state keys are inferred.
    """
    return structured_reward_signal_extractor(result).progress


# 有状态环境的状态面板：``名称: 数值`` / ``name: value`` / ``name=value``，也认
# JSON、Python dict 里的带引号键。只认「分隔符后紧跟数字」这一形态，不认领域词汇
# ——换环境同样有效。取值必须成对独立出现，避免把正文里的数字（时间、坐标、金额
# 描述）当指标。
#
# 键名长度放到 32、边界放开引号与括号、分隔符加 ``=``，都是被实测逼出来的：脚本类
# 环境（ARC/REPL）把状态打成 ``{"levels_completed": 4}`` 或 ``levels_completed=4``，
# 原先 12 字符上限 + 只认裸冒号的写法对这三种形态**全部**返回 None，熔断器照样
# 永不武装。放宽只增加可命中的书写形态，是否算指标仍由调用方给的 ``names`` 决定。
_METRIC_LINE = re.compile(
    r"(?:^|[\n\t\r ，,、\"'{(\[])([A-Za-z一-鿿][A-Za-z0-9一-鿿_]{0,31})"
    r"[\"']?\s*[：:=]\s*[\"']?(\d+(?:\.\d+)?)"
)


def named_metric_extractor(
    names: tuple[str, ...],
) -> "Callable[[Any], float | None]":
    """按名称从**文本**回执里读数值指标，供里程碑停滞熔断使用。

    存在的理由：``structured_progress_extractor`` 只认 ``{"progress": ...}``
    结构化契约，而有状态远程环境或交互式会话的回执可能是纯文本，于是熔断器
    拿不到信号、永不武装。

    ``names`` 由调用方给出（``("经验", "exp")``），核心不预设任何领域词汇。
    按**后缀**匹配：环境常给标签加限定前缀（实证里真实标签是「实战经验」而非
    「经验」），要求全等会静默漏掉绝大多数读数。多个名称命中时取首个，
    保证跨步可比。
    """

    def extract(result: Any) -> float | None:
        text = _text(result)
        if not text:
            return None
        for key, raw in _METRIC_LINE.findall(text):
            stripped = key.strip()
            if any(stripped.endswith(name) for name in names):
                try:
                    return float(raw)
                except ValueError:
                    return None
        return None

    return extract


def scoped_progress_source_filter(
    patterns: tuple[str, ...],
) -> ProgressSourceFilter:
    """Trust text metrics only from explicitly configured tool invocations.

    Structured progress is an adapter-owned contract and remains valid from
    any tool.  Plain text needs a source boundary so numbers in source files,
    logs, help examples or another account cannot mutate objective progress.
    """

    normalized = tuple(pattern.strip() for pattern in patterns if pattern.strip())

    def allowed(call: Any, result: Any) -> bool:
        if structured_progress_extractor(result) is not None:
            return True
        if not normalized or call is None:
            return False
        name = str(getattr(call, "name", ""))
        arguments = _tool_arguments(call)
        if name == "exec":
            detail = str(arguments.get("command", ""))
        else:
            detail = str(
                arguments.get("path")
                or arguments.get("url")
                or arguments.get("query")
                or arguments.get("action")
                or ""
            )
        identity = f"{name}:{detail}" if detail else name
        return any(fnmatchcase(identity, pattern) for pattern in normalized)

    return allowed

_NO_PROGRESS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)(?:^|\n)\s*(?:error|failed|failure|traceback|exception|"
        r"command not found|no such file|not found|unknown command|invalid command|"
        r"permission denied|timed?\s*out)\b"
    ),
    re.compile(
        r"指令错误|未知命令|无效命令|无法执行|执行失败|操作失败|不存在|未找到|"
        r"无可奉告|没听说过|从没听说过|不清楚|没有针对这项主题"
    ),
)


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _tool_arguments(call: Any) -> dict[str, Any]:
    """Return model-supplied tool arguments only when they are an object."""
    value = getattr(call, "arguments", None)
    return value if isinstance(value, dict) else {}


def no_progress_evidence(value: Any) -> str | None:
    """返回强失败/拒绝证据；只看尾部，避免文档正文中的普通否定词误报。"""
    text = _text(value).strip()
    if not text:
        return "empty result"
    tail = text[-1600:]
    for pattern in _NO_PROGRESS_PATTERNS:
        match = pattern.search(tail)
        if match:
            return match.group(0).strip()[:120]
    return None


def _action_signature(tool_calls: list[Any]) -> str:
    calls = []
    for call in tool_calls:
        arguments = dict(_tool_arguments(call))
        for key in ("yield_time_ms", "wait_ms"):
            arguments.pop(key, None)
        if arguments.get("action") in {"send", "read", "poll"}:
            arguments.pop("wait", None)
        calls.append({
            "name": str(getattr(call, "name", "")),
            "arguments": arguments,
        })
    return json.dumps(calls, ensure_ascii=False, sort_keys=True, default=str)


# 易变字段：同一动作重复执行时天然每次不同，不代表任何进展。不过滤的话，
# 一条带时间戳的输出就能让指纹每次都变，"同一动作产生同一观察"永远判不成立，
# 停滞计数被无限重置——原地打转反而绕过了熔断。
#
# 纪律与 _ITER_INDEX_RULES 相同：只归一**明确处于易变上下文**中的数字，
# 绝不动裸整数——等级、数量、分数、字节数都是真实进展信号。
_VOLATILE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # ISO 时间戳（可带毫秒与时区）
    (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"), "<ts>"),
    # 日期与时钟
    (re.compile(r"\d{4}[-/]\d{2}[-/]\d{2}"), "<date>"),
    (re.compile(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b"), "<time>"),
    # UUID
    (re.compile(r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"), "<uuid>"),
    # 十六进制地址与长摘要（对象 repr、哈希、session/进程后缀）
    (re.compile(r"(?i)\b0x[0-9a-f]+\b"), "<addr>"),
    (re.compile(r"(?i)\b[0-9a-f]{16,}\b"), "<hash>"),
    (re.compile(r"(?i)\bproc-[0-9a-z]+\b"), "<proc>"),
    # 进程/线程 id（限定在 pid/ppid/tid 关键字后，不动裸整数）
    (re.compile(r"(?i)\b(p?pid|tid|process[_ ]?id)\s*[=: ]\s*\S+"), r"\1=<id>"),
    # epoch 秒/毫秒：10 或 13 位独立数字，语义上不会是进度指标
    (re.compile(r"(?<!\d)\d{13}(?!\d)"), "<epoch_ms>"),
    (re.compile(r"(?<!\d)1[6-9]\d{8}(?!\d)"), "<epoch_s>"),
    # 耗时：同一动作每次都不同
    (re.compile(r"(?i)(?<![\w.])\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|seconds|毫秒|秒)\b"), "<dur>"),
)


def _strip_volatile(text: str) -> str:
    """抹掉易变字段，让"同一动作产生同一观察"可判定。"""
    for pattern, repl in _VOLATILE_RULES:
        text = pattern.sub(repl, text)
    return text


def _outcome_signature(results: list[Any]) -> str:
    normalized = "\n---\n".join(
        _strip_volatile(" ".join(_text(result).split())) for result in results
    )
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


_SHELL_SEPARATORS = re.compile(r"&&|\|\||;|\|")
# 只修饰执行上下文、本身不构成「机制」的前缀词。
_CONTEXT_PREFIXES = frozenset({
    "cd", "source", ".",                       # 改变位置，真正的命令在下一段
    "env", "nohup", "nice", "exec",            # 改变环境，真正的命令紧随其后
    "time", "timeout", "gtimeout", "command", "builtin",
})
# 刻意不含 ``sudo``：它的 ``-u user`` 取值不是数字也不是选项，穿透会把用户名
# 当成程序名（sudo -u me python3 → exec:me）。为一个本环境里不出现的命令加
# 参数元数据不值得，保持原行为比半吊子穿透诚实。
_SEGMENT_SCOPED = frozenset({"cd", "source", "."})


def _exec_family_head(command: str) -> str:
    """取命令里第一个真正的机制名，跳过只修饰上下文的前缀词。

    族签名此前直接取命令的第一个词，而 ``cd X && ...`` 是最常用的 shell 惯用法，
    于是跑探针、grep、ls、起 python 全部塌成同一个族 ``exec:cd``。策略升级门禁
    据此判定「同一机制反复重试」并拦截——而模型其实每次都在换机制。

    更糟的是它给的出路无法执行：消息说「措辞变更不算换族」，可这里唯一能脱困的
    办法恰恰是把 ``cd X && python3 ...`` 改写成 ``python3 /abs/path``，纯措辞变更。
    实证：模型收到拦截后正是这么绕过去的。
    """
    command = command.strip()
    if not command:
        return ""
    for segment in _SHELL_SEPARATORS.split(command):
        tokens = segment.split()
        index = 0
        while index < len(tokens):
            token = tokens[index]
            base = token.rsplit("/", 1)[-1]
            if base in _CONTEXT_PREFIXES:
                if base in _SEGMENT_SCOPED:
                    break  # 参数属于它自己，真正的命令在下一段
                index += 1
                continue
            if token.startswith("-") or "=" in token or token.isdigit():
                index += 1  # 前缀词自己的选项、赋值或时长
                continue
            return token
    # 整条命令都只是修饰词（例如单独一句 ``cd /tmp``）：保持原行为。
    return command.split(maxsplit=1)[0]


def action_families(tool_calls: list[Any]) -> tuple[str, ...]:
    families: list[str] = []
    for call in tool_calls:
        name = str(getattr(call, "name", "unknown"))
        args = _tool_arguments(call)
        action = str(args.get("action", "")).strip()
        if action:
            family = f"{name}:{action}"
        elif name == "read_file":
            target = str(args.get("path", "")).rsplit("/", 1)[-1]
            offset = args.get("offset")
            limit = args.get("limit")
            page = ""
            if offset is not None or limit is not None:
                page = f"@{offset or 0}+{limit or '*'}"
            family = f"{name}:{target}{page}" if target else name
        elif name in ("write_file", "edit_file"):
            target = str(args.get("path", "")).rsplit("/", 1)[-1]
            family = f"{name}:{target}" if target else name
        elif name == "exec":
            head = _exec_family_head(str(args.get("command", "")))
            family = f"exec:{head}" if head else "exec"
        else:
            family = name
        if family not in families:
            families.append(family)
    return tuple(families)


@dataclass(frozen=True)
class ProgressSignal:
    stagnation_count: int
    escalation: int
    action_families: tuple[str, ...]
    evidence: tuple[str, ...]
    repeated_observation: bool = False
    # 只看**结果**是否重复，不管动作措辞变没变。冻结机制族必须用这个判据：
    # repeated_observation 要求动作也一字不差，于是给命令加个 --retry2 就能绕过，
    # 而那正是门禁自己声明「不算换族」的行为。
    repeated_outcome: bool = False
    # 本轮**缺失**的增益类别（information / state / evidence）。判定逻辑没变，
    # 只是把此前折叠成一个布尔的三类信号记录下来：熔断触发时能看出到底缺哪一类，
    # 否则「无进展」是个不可诊断的结论。四类进展账本的阈值也需要这份数据来定。
    missing_gains: tuple[str, ...] = ()
    # Sliding-window activity mix.  A long objective plateau dominated by
    # read-only calls is a different failure mode from a failing execution:
    # the model is expanding analysis instead of exercising the environment.
    analysis_readonly_calls: int = 0
    analysis_window_calls: int = 0


class ProgressMonitor:
    """跨 iteration 维护轻量进度状态，并按指数退避发出无进展信号。

    ``require_objective_gain`` is enabled for explicit execute-to-completion
    tasks.  In that mode, a different successful observation is useful context
    but is *not* objective progress; only adapter-owned state/delta/progress or
    evidence can reset the counter.  This prevents paging through different
    files or commands from defeating stagnation detection.
    """

    def __init__(
        self,
        thresholds: tuple[int, ...] = (3, 6, 12, 24, 48, 96, 192, 384),
        *,
        require_objective_gain: bool = False,
        readonly_tools: Any | None = None,
        activity_window: int = 24,
    ) -> None:
        self.thresholds = thresholds
        self.require_objective_gain = require_objective_gain
        self.stagnation_count = 0
        self._next_threshold = 0
        self._last_pair: tuple[str, str] | None = None
        self._last_outcome_sig: str | None = None
        self._last_state_signature: tuple[str, ...] | None = None
        self._best_progress: float | None = None
        self._seen_evidence: set[str] = set()
        self.last_progressed = False
        self._readonly_tools = readonly_tools
        self._activity: deque[bool] = deque(maxlen=max(12, int(activity_window)))

    def _declared_readonly_tools(self) -> set[str]:
        if self._readonly_tools is not None:
            try:
                return {str(name) for name in self._readonly_tools()}
            except Exception:  # noqa: BLE001 - advisory telemetry must fail open
                pass
        # Fallback is deliberately limited to universally information-only
        # built-ins. Runtime-defined tools should declare read_only via registry.
        return {
            "read_file", "list_dir", "grep", "glob", "web_search", "web_fetch",
            "context_resource_read",
        }

    def observe(
        self,
        tool_calls: list[Any],
        results: list[Any],
        tool_events: list[dict[str, str]],
        outcomes: list[Any] | None = None,
    ) -> ProgressSignal | None:
        readonly = self._declared_readonly_tools()
        for call in tool_calls:
            self._activity.append(str(getattr(call, "name", "")) in readonly)
        action_sig = _action_signature(tool_calls)
        outcome_sig = _outcome_signature(results)
        pair = (action_sig, outcome_sig)
        repeated = self._last_pair == pair
        repeated_outcome = self._last_outcome_sig == outcome_sig
        self._last_pair = pair
        self._last_outcome_sig = outcome_sig

        evidence = [item for result in results if (item := no_progress_evidence(result))]
        all_errors = bool(tool_events) and all(
            event.get("status") == "error" for event in tool_events
        )
        semantic_stall = bool(results) and len(evidence) == len(results)
        objective_gain = False
        new_state = False
        new_evidence = False
        if outcomes:
            all_errors = all(bool(getattr(outcome, "failed", False)) for outcome in outcomes)
            state_signature = tuple(
                str(fingerprint)
                for outcome in outcomes
                if (fingerprint := getattr(outcome, "state_fingerprint", None))
            )
            if state_signature and state_signature != self._last_state_signature:
                self._last_state_signature = state_signature
                new_state = True
            for outcome in outcomes:
                progress = getattr(outcome, "progress", None)
                if progress is not None and (
                    self._best_progress is None or progress > self._best_progress
                ):
                    self._best_progress = progress
                    objective_gain = True
                refs = set(getattr(outcome, "evidence_refs", ()) or ())
                if refs - self._seen_evidence:
                    self._seen_evidence.update(refs)
                    new_evidence = True
                if bool(getattr(outcome, "delta", None)):
                    objective_gain = True
            semantic_stall = semantic_stall or all_errors
        explicit_gain = objective_gain or new_state or new_evidence
        if self.require_objective_gain:
            no_progress = all_errors or semantic_stall or not explicit_gain
            self.last_progressed = bool(explicit_gain and not all_errors)
        else:
            no_progress = all_errors or semantic_stall or (repeated and not explicit_gain)
            self.last_progressed = bool(not no_progress and (explicit_gain or not repeated))

        if no_progress:
            self.stagnation_count += 1
        else:
            self.stagnation_count = 0
            self._next_threshold = 0
            self._activity.clear()

        if self._next_threshold >= len(self.thresholds):
            return None
        threshold = self.thresholds[self._next_threshold]
        if self.stagnation_count < threshold:
            return None

        self._next_threshold += 1
        if repeated and not evidence:
            evidence.append("same action produced the same observation")
        if all_errors and not evidence:
            evidence.append("all tool calls returned runtime errors")
        missing = tuple(
            label for label, present in (
                ("information", not repeated),
                ("state", objective_gain or new_state),
                ("evidence", new_evidence),
            ) if not present
        )
        return ProgressSignal(
            stagnation_count=self.stagnation_count,
            escalation=self._next_threshold,
            action_families=action_families(tool_calls),
            evidence=tuple(dict.fromkeys(evidence)),
            repeated_observation=repeated,
            repeated_outcome=repeated_outcome,
            missing_gains=missing,
            analysis_readonly_calls=sum(self._activity),
            analysis_window_calls=len(self._activity),
        )


class StrategyEscalationGate:
    """Require a new execution mechanism after deterministic stagnation.

    Prompt reminders are advisory and can be ignored. This gate is deliberately
    domain-neutral: it blocks stalled tool/action families. A different family
    may be attempted, but the gate is released only after objective progress or
    new evidence is observed.
    """

    def __init__(self, max_rejections: int = 6) -> None:
        self._blocked: set[str] = set()
        # 防死锁上限。``_blocked`` 只增不减，而解除条件是「观察到客观进展」——
        # 但进展只能靠执行取得，执行又被本门禁挡着。停滞的族攒够之后，模型可用
        # 的族会被逐一冻结，最终无路可走，且解除条件恰好要求它做被禁止的事。
        # 任何硬门禁的解除计数器都必须**独立于被阻断方是否成功推进**，否则
        # 这个门禁没有超时（对照 runner 的 max_continuation_gates：达到即放行）。
        self._max_rejections = max(1, max_rejections)
        self._rejections = 0

    @property
    def blocked(self) -> tuple[str, ...]:
        return tuple(sorted(self._blocked))

    def arm(self, families: tuple[str, ...] | list[str] | set[str]) -> None:
        self._blocked.update(family for family in families if family)

    def resolve(self, *, progressed: bool) -> None:
        if progressed:
            self._blocked.clear()
            self._rejections = 0

    def reject_reason(self, tool_calls: list[Any]) -> str | None:
        if not self._blocked:
            return None
        current = set(action_families(tool_calls))
        # Verification is the control plane that closes an execution attempt;
        # family-level strategy blocking must never deadlock its resolution.
        blocked_current = {
            family for family in current & self._blocked
            if not family.startswith("verification:")
        }
        if not blocked_current:
            return None
        if self._rejections >= self._max_rejections:
            # 坚持即放行：连续拒绝达上限说明模型找不到别的族，继续挡只是空转。
            self._blocked.clear()
            self._rejections = 0
            return None
        self._rejections += 1
        blocked = ", ".join(sorted(blocked_current or self._blocked))
        return (
            "Strategy escalation required: recent execution families are objectively stalled "
            f"({blocked}). Use a different mechanism or tool/action family before retrying; "
            "parameter or wording changes within the same family do not count. "
            f"(attempt {self._rejections}/{self._max_rejections} before this gate releases)"
        )


@dataclass(frozen=True)
class MilestoneStagnationSignal:
    """里程碑级停滞信号：动作可能一直在变，但客观里程碑长期没涨。"""

    steps_since_gain: int
    best_value: float
    observations: int


class MilestoneStagnationMonitor:
    """全局停滞熔断：ProgressMonitor 抓「同动作同结果」，抓不到「动作在变但
    客观进度不涨」（真实 run 实证：900 步经验 +3，逐步探测全程未触发）。

    通用化：什么算「进度」由注入的 ``extractor`` 决定，监控本身对任务无感知。
    工具未返回显式进度时永不触发。
    触发条件：≥2 次进度观测，且距上次数值增长超过 window 个 iteration。
    触发后重新武装（锚点移到当前步），一个窗口最多报一次，避免刷屏。
    诚实边界：提取的合成值可能有噪声；噪声只会把「涨」误报多（重置计时），
    不会把停滞漏成进展之外的误报警。
    """

    def __init__(
        self,
        window: int = 50,
        extractor: ProgressExtractor | None = None,
        *,
        source_filter: ProgressSourceFilter | None = None,
        backoff: float = 2.0,
        max_window: int = 200,
    ) -> None:
        self.window = window
        self._base_window = window
        self._backoff = backoff
        self._max_window = max_window
        self._extractor = extractor
        self._source_filter = source_filter
        self._step = 0
        self._best: float | None = None
        self._last_gain_step = 0
        self._observations = 0

    def observe(
        self,
        results: list[Any],
        tool_calls: list[Any] | None = None,
    ) -> MilestoneStagnationSignal | None:
        if self._extractor is None:  # 无进度提取器（通用任务）：永不触发，零开销
            return None
        self._step += 1
        calls = list(tool_calls or [])
        for index, result in enumerate(results):
            call = calls[index] if index < len(calls) else None
            if self._source_filter is not None and not self._source_filter(call, result):
                continue
            value = self._extractor(result)  # 传原始结果：结构化 state 优先于文本
            if value is None:
                continue
            self._observations += 1
            if self._best is None or value > self._best:
                self._best = value
                self._last_gain_step = self._step
                self.window = self._base_window  # 真涨了 → 退避重置
        if self._best is None or self._observations < 2:
            return None
        stalled = self._step - self._last_gain_step
        if stalled < self.window:
            return None
        self._last_gain_step = self._step
        # 指数退避：反复发同一条没能改变行为的警告就是噪声。实测接上文本指标提取
        # 后，固定 12 步窗口在一条轨迹上触发 149 次，会把模型淹在恢复消息里。
        # 退避后同一轨迹降到个位数，且每次间隔更长 = 情况更严重。
        self.window = min(int(self.window * self._backoff), self._max_window)
        return MilestoneStagnationSignal(
            steps_since_gain=stalled,
            best_value=self._best,
            observations=self._observations,
        )


# 迭代编号：只归一循环计数，保留等级/数量/页码等目标数字。
# 中文「第N轮/次/…」、中文后置「轮次/批次 N」、英文 round/iteration/batch/attempt N。
# (正则, 替换模板)：量词在数字前/后位置不同，各自给模板，别统一拼接
_ITER_INDEX_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(第\s*)\d+(\s*[轮次遍趟回波批])"), r"\1#\2"),      # 第2轮
    (re.compile(r"([轮批场]次\s*)\d+"), r"\1#"),                     # 轮次2
    (re.compile(                                                    # round 2 / batch #5
        r"(?i)\b(round|iteration|iter|batch|attempt|pass|cycle|trial|episode)"
        r"([\s_-]*#?)\d+"
    ), r"\1\2#"),
)


def _norm_iteration_index(text: str) -> str:
    """把迭代编号里的 N 归一为 #，其它数字原样保留。

    审查修复：早前 re.sub(r'\\d+','#') 全量归一会把「升级到30级」与「升级到50级」
    合并成同一子目标，导致在线误判计划停滞、离线 fitness 少算真实进展。只归一
    迭代编号（挖矿第2轮 / round 2 → 第#轮 / round #），等级/数量/页码等目标数字不动。
    """
    for pattern, repl in _ITER_INDEX_RULES:
        text = pattern.sub(repl, text)
    return text


def _completed_plan_steps(tool_calls: list[Any]) -> set[str] | None:
    """本轮 task_plan 里标记为 completed 的步骤文本集合；本轮无 task_plan 返回 None。

    文本做数字归一（挖矿第1轮/第2轮 → 同一子目标）：防止编号式重复子目标
    刷「不同完成数」——停滞检测与 fitness 判分同用此口径（stall_detector 侧同改）。
    """
    found: set[str] | None = None
    for call in tool_calls:
        if str(getattr(call, "name", "")) != "task_plan":
            continue
        steps = _tool_arguments(call).get("steps")
        # Invalid task_plan calls are already reported by tool validation. They
        # must not be interpreted by telemetry or mark the plan as initialized.
        if not isinstance(steps, list) or not all(isinstance(step, dict) for step in steps):
            continue
        found = found if found is not None else set()
        for step in steps:
            if str(step.get("status", "")) == "completed":
                text = _norm_iteration_index(str(step.get("step", "")).strip())
                if text:
                    found.add(text)
    return found


@dataclass(frozen=True)
class PlanStallSignal:
    """声明子目标停滞信号：agent 自己 task_plan 里完成的不同子目标长期不再新增。"""

    steps_since_gain: int
    completed: int


class PlanProgressMonitor:
    """通用『声明子目标』停滞熔断：agent 在 task_plan 里标记完成的**不同**子目标长期
    不再新增——忙而不达。

    这是里程碑熔断的声明式版本：task_plan 任何任务都能用，零 LLM、零额外提取。
    - 自门控：整段从未用过 task_plan → 永不触发（不强制用计划的任务零影响）。
    - 对计划改写鲁棒：按已完成步骤**文本去重**，改写/重标旧步骤不算新进展。
    - 首次触发后扩大重复窗口；一旦出现新完成项立即恢复初始窗口。
    真实实证：590 步 run 在 step 421 完成第 7 个子目标后，169 步再无新子目标完成。
    """

    def __init__(self, window: int = 50, repeat_window_multiplier: int = 3) -> None:
        self.window = window
        self.repeat_window_multiplier = max(1, repeat_window_multiplier)
        self._step = 0
        self._completed: set[str] = set()
        self._last_gain_step = 0
        self._seen_plan = False
        self._signaled_since_gain = False

    def observe(self, tool_calls: list[Any]) -> PlanStallSignal | None:
        self._step += 1
        newly = _completed_plan_steps(tool_calls)
        if newly is not None:
            if not self._seen_plan:  # 首次出现 plan：把计时锚点移到此刻
                self._seen_plan = True
                self._last_gain_step = self._step
            before = len(self._completed)
            self._completed |= newly
            if len(self._completed) > before:
                self._last_gain_step = self._step
                self._signaled_since_gain = False
        if not self._seen_plan:
            return None
        stalled = self._step - self._last_gain_step
        threshold = (
            self.window * self.repeat_window_multiplier
            if self._signaled_since_gain else self.window
        )
        if stalled < threshold:
            return None
        self._last_gain_step = self._step
        self._signaled_since_gain = True
        return PlanStallSignal(steps_since_gain=stalled, completed=len(self._completed))


@dataclass
class PlanChurnSignal:
    """滑窗内 task_plan 调用占比过高的观察（planning theater）。"""

    ratio: float
    window: int
    plan_calls: int


class PlanChurnMonitor:
    """计划改写占比监测：元活动（改 task_plan）挤占实质活动时提示「少改计划多做事」。

    实证：33 run 的工具调用里 task_plan 2915 次居首，超过 exec(1437) 和任何游戏
    动作——agent 花在改计划上的动作比做任何实事都多。与 PlanProgressMonitor 互补：
    那个抓「完成停滞」（结果侧），这个抓「计划空转」（行为侧）。触发后清窗冷却。
    """

    def __init__(
        self, window: int = 60, threshold: float = 0.3, max_fires: int = 3
    ) -> None:
        self.window = window
        self.threshold = threshold
        # 全程上限：planning theater 是持续状态（真实回放：2275 步 run 按窗口
        # 冷却会报 34 次）。3 次拉不回说明提示无效，继续刷只浪费上下文。
        self.max_fires = max_fires
        self._fires = 0
        self._is_plan: list[bool] = []

    def observe(self, tool_calls: list[Any]) -> PlanChurnSignal | None:
        if self._fires >= self.max_fires:
            return None
        for call in tool_calls:
            self._is_plan.append(str(getattr(call, "name", "") or "") == "task_plan")
        if len(self._is_plan) > self.window:
            self._is_plan = self._is_plan[-self.window:]
        if len(self._is_plan) < self.window:
            return None
        plan_calls = sum(self._is_plan)
        ratio = plan_calls / len(self._is_plan)
        if ratio < self.threshold:
            return None
        self._is_plan.clear()  # 冷却：重攒满一窗才可能再报
        self._fires += 1
        return PlanChurnSignal(ratio=ratio, window=self.window, plan_calls=plan_calls)
