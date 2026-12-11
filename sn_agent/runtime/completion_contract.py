"""Evidence-gated completion contracts for action-oriented tasks."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from sn_agent.runtime.observation import ObservationEnvelope

_STRONG_EXECUTION_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE | re.DOTALL)
    for pattern in (
        r"(?:持续|继续).{0,24}(?:直到|直至).{0,24}(?:完成|成功|终局)",
        r"(?:必须|务必).{0,20}(?:实际|真正).{0,12}(?:执行|运行|操作|完成)",
        # Imperative but softer wording is still an execution request.  Keep
        # the directive prefix so retrospective analysis such as “为什么没有
        # 完成” does not accidentally create a continuation contract.
        r"(?:请|尝试|需要|要求)(?:(?!(?:分析|解释|说明|复盘)).){0,24}"
        r"(?:完成|执行|运行|操作|提交|办理)",
        r"不要只(?:分析|说明|给出思路)",
        r"(?:keep|continue).{0,30}until.{0,20}(?:complete|success|done)",
        r"must.{0,20}(?:actually|really).{0,15}(?:run|execute|perform|complete)",
        r"(?:please|try|need to|required to)"
        r"(?:(?!(?:analy[sz]e|explain|describe|review)).){0,24}"
        r"(?:complete|run|execute|perform|submit)",
        r"do not (?:just|only) (?:analy[sz]e|explain|describe)",
    )
)
_RELEASE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"^\s*(?:停止|停下|不用继续|到此为止|取消任务)\s*[。.!！]?$",
        r"^\s*(?:stop|cancel|do not continue|no need to continue)\s*[.!]?$",
    )
)

_NUMBER_WITH_UNIT = re.compile(
    r"(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>万|千|[kKmM])?"
)
# 结构性模式（「达到 N」这类语法）属于核心；**指标词表**属于领域，
# 因此词表从正则里抽出来，由 register_objective_metrics 注入后按需重建。
_CHINESE_TARGET_TEMPLATE = (
    r"(?P<metric>{metrics})"
    r".{{0,12}}?(?:积累|提升|增加|达到|到达|升到|不少于|至少|>=|≥|到)\s*"
    r"(?P<value>\d+(?:\.\d+)?\s*(?:万|千|[kKmM])?)"
)
_ENGLISH_TARGET_TEMPLATE = (
    r"(?P<metric>{metrics})"
    r".{{0,12}}?(?:to|at\s+least|>=|≥)\s*"
    r"(?P<value>\d+(?:\.\d+)?\s*[kKmM]?)"
)
_ENGLISH_REACH_TEMPLATE = (
    r"(?:reach|get|raise|increase|accumulate)\s+"
    r"(?P<value>\d+(?:\.\d+)?\s*[kKmM]?)\s*"
    r"(?P<metric>{metrics})"
)
_CREATE_ACCOUNT = re.compile(
    r"(?:创建|注册|新建).{0,8}(?:账号|账户|帐号)|"
    r"(?:create|register|sign\s*up).{0,12}(?:account|user)",
    re.IGNORECASE,
)
_RETROSPECTIVE_ANALYSIS = re.compile(
    r"^\s*(?:请|please\s+)?(?:分析|解释|说明|复盘|总结|"
    r"analy[sz]e|explain|review|summari[sz]e)"
    r".{0,48}(?:为什么|为何|原因|失败|未完成|没有完成|"
    r"why|reason|fail|incomplete|did\s+not\s+complete)",
    re.IGNORECASE | re.DOTALL,
)

# 通用指标默认词表：跨领域都常见的计量名词（分数、等级、余额、数量……）。
# 领域**专有**的说法不属于核心——例如某个 MUD 里的「实战经验」——由适配器通过
# ``register_objective_metrics`` 注入。此前整张表（含专有词）硬编码在这里，
# 与运行时自称的 domain-neutral 边界矛盾。
_DEFAULT_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "经验": ("exp", "experience", "经验"),
    "exp": ("exp", "experience", "经验"),
    "experience": ("exp", "experience", "经验"),
    "等级": ("level", "等级", "级别"),
    "级别": ("level", "等级", "级别"),
    "level": ("level", "等级", "级别"),
    "levels": ("level", "等级", "级别"),
    "分数": ("score", "points", "分数", "积分"),
    "积分": ("score", "points", "分数", "积分"),
    "score": ("score", "points", "分数", "积分"),
    "point": ("score", "points", "分数", "积分"),
    "points": ("score", "points", "分数", "积分"),
    "余额": ("balance", "余额"),
    "balance": ("balance", "余额"),
    "数量": ("count", "quantity", "数量"),
}

_metric_aliases: dict[str, tuple[str, ...]] = dict(_DEFAULT_METRIC_ALIASES)
# 词表变更后重建正则；缓存以别名集合的快照为键，避免每次解析都重编译。
_metric_patterns: tuple[tuple[str, ...], tuple[re.Pattern[str], ...]] | None = None


def register_objective_metrics(aliases: dict[str, tuple[str, ...]]) -> None:
    """注册领域指标词表；同名别名以最后一次注册为准。

    适配器用它把自己环境里的说法接进完成契约，而不必改动核心正则。
    每个键是任务文本里可能出现的写法，值是该指标的规范键与全部同义词
    （首项作为 criterion key，其余用于匹配适配器 state 里的字段名）。
    """
    global _metric_patterns
    for alias, names in aliases.items():
        key = str(alias).strip().casefold()
        canonical = tuple(str(item).strip() for item in names if str(item).strip())
        if key and canonical:
            _metric_aliases[key] = canonical
    _metric_patterns = None


def reset_objective_metrics() -> None:
    """恢复到通用默认词表（测试与会话隔离用）。"""
    global _metric_patterns
    _metric_aliases.clear()
    _metric_aliases.update(_DEFAULT_METRIC_ALIASES)
    _metric_patterns = None


def _target_patterns() -> tuple[re.Pattern[str], ...]:
    """按当前词表构建（并缓存）三条目标抽取正则。"""
    global _metric_patterns
    # 长别名排在前面：否则「实战经验」会被「经验」先吃掉一半。
    vocabulary = tuple(sorted(_metric_aliases, key=lambda item: (-len(item), item)))
    if _metric_patterns is not None and _metric_patterns[0] == vocabulary:
        return _metric_patterns[1]
    metrics = "|".join(re.escape(item) for item in vocabulary)
    patterns = tuple(
        re.compile(template.format(metrics=metrics), re.IGNORECASE)
        for template in (
            _CHINESE_TARGET_TEMPLATE,
            _ENGLISH_TARGET_TEMPLATE,
            _ENGLISH_REACH_TEMPLATE,
        )
    ) if metrics else ()
    _metric_patterns = (vocabulary, patterns)
    return patterns


def _scaled_number(text: str) -> float | None:
    match = _NUMBER_WITH_UNIT.fullmatch(str(text or "").strip())
    if match is None:
        return None
    value = float(match.group("number"))
    unit = (match.group("unit") or "").lower()
    return value * {"万": 10_000, "千": 1_000, "k": 1_000, "m": 1_000_000}.get(unit, 1)


def _path_leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten adapter-owned state so criteria can match stable leaf names."""

    if not isinstance(value, dict):
        return {}
    leaves: dict[str, Any] = {}
    for key, child in value.items():
        key_text = str(key or "").strip()
        if not key_text:
            continue
        path = f"{prefix}.{key_text}" if prefix else key_text
        if isinstance(child, dict):
            leaves.update(_path_leaves(child, path))
        elif isinstance(child, (str, int, float, bool)) and child is not None:
            leaves[path] = child
    return leaves


@dataclass(slots=True)
class ObjectiveCriterion:
    """One deterministic, adapter-observable completion condition."""

    key: str
    operator: str
    target: bool | float
    label: str
    aliases: tuple[str, ...] = ()
    observed_value: Any = None
    evidence_refs: set[str] = field(default_factory=set)
    # 测量活性。运行时对整个 state 字典做指纹，于是 {"exp": 0}、{"exp": 0.0}、
    # {"account_created": true, "exp": 0.0} 是三个不同的「新证据」——任何无关键位
    # 的变动都能让一个死掉的测量管道看起来在推进。真正要盯的是任务被度量的那个
    # 指标本身动没动，而这是逐键的。
    #
    # 实证：一次 16 小时、1149 步的 run 里，角色其实卡在 MUD 分页器中、每条指令
    # 都是空操作，但 exp 被如实上报了十几次 0，与「测了，确实还没涨」完全无法区分。
    observation_count: int = 0
    stagnant_observations: int = 0

    @property
    def satisfied(self) -> bool:
        value = self.observed_value
        if self.operator == "==":
            if isinstance(self.target, bool):
                return value is self.target
            return value == self.target
        if self.operator == ">=":
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and float(value) >= float(self.target)
            )
        return False

    def observe(self, state: dict[str, Any] | None) -> None:
        leaves = _path_leaves(state)
        names = {self.key.casefold(), *(alias.casefold() for alias in self.aliases)}
        matches = [
            value for path, value in leaves.items()
            if path.casefold() in names or path.rsplit(".", 1)[-1].casefold() in names
        ]
        if matches:
            value = matches[-1]
            if self.operator == ">=" and isinstance(value, str):
                parsed = _scaled_number(value)
                value = parsed if parsed is not None else value
            # 任何变化都算「管道还活着」，包括倒退——这里检测的是测量是否失效，
            # 不是评判进展好坏。
            unchanged = self.observation_count > 0 and value == self.observed_value
            self.stagnant_observations = (
                self.stagnant_observations + 1 if unchanged else 0
            )
            self.observation_count += 1
            self.observed_value = value

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["aliases"] = list(self.aliases)
        payload["evidence_refs"] = sorted(self.evidence_refs)
        payload["satisfied"] = self.satisfied
        return payload

    @classmethod
    def from_dict(cls, payload: Any) -> "ObjectiveCriterion | None":
        if not isinstance(payload, dict):
            return None
        key = str(payload.get("key") or "").strip()
        operator = str(payload.get("operator") or "").strip()
        if not key or operator not in {"==", ">="}:
            return None
        target = payload.get("target")
        if operator == ">=" and (
            isinstance(target, bool) or not isinstance(target, (int, float))
        ):
            return None
        if operator == "==" and not isinstance(target, (bool, int, float)):
            return None
        return cls(
            key=key,
            operator=operator,
            target=target,
            label=str(payload.get("label") or key),
            aliases=tuple(str(item) for item in payload.get("aliases", []) if str(item)),
            observed_value=payload.get("observed_value"),
            evidence_refs={str(item) for item in payload.get("evidence_refs", [])},
            observation_count=int(payload.get("observation_count") or 0),
            stagnant_observations=int(payload.get("stagnant_observations") or 0),
        )


def _objective_criteria(text: str) -> tuple[ObjectiveCriterion, ...]:
    if _RETROSPECTIVE_ANALYSIS.search(text):
        return ()
    criteria: list[ObjectiveCriterion] = []
    if _CREATE_ACCOUNT.search(text):
        criteria.append(ObjectiveCriterion(
            key="account_created",
            operator="==",
            target=True,
            label="账号已创建",
            aliases=("account.created", "account_exists", "user_created"),
        ))
    for pattern in _target_patterns():
        for match in pattern.finditer(text):
            metric = match.group("metric").strip().casefold()
            target = _scaled_number(match.group("value"))
            if target is None:
                continue
            aliases = _metric_aliases.get(metric, (metric,))
            key = aliases[0]
            if any(item.key == key and item.target == target for item in criteria):
                continue
            criteria.append(ObjectiveCriterion(
                key=key,
                operator=">=",
                target=target,
                label=f"{match.group('metric')}达到{target:g}",
                aliases=aliases,
            ))
    return tuple(criteria)


@dataclass(slots=True)
class CompletionContract:
    """Runtime completion policy independent of any particular environment."""

    requires_terminal_evidence: bool = False
    require_objective_evidence: bool = True
    source: str = "explicit"
    success_criteria: tuple[str, ...] = ()
    terminal_outcome: str | None = None
    evidence_refs: set[str] = field(default_factory=set)
    artifact_refs: set[str] = field(default_factory=set)
    observation_fingerprints: set[str] = field(default_factory=set)
    criteria: tuple[ObjectiveCriterion, ...] = ()

    @classmethod
    def from_task_text(cls, text: str) -> "CompletionContract | None":
        """Create a strict contract only for explicit execution-continuity language.

        Conservative activation preserves ordinary Q&A and analysis tasks.  Domain
        adapters may construct richer contracts directly without changing this
        generic detector.
        """

        criteria = _objective_criteria(text or "")
        if not criteria and (
            not text or not any(pattern.search(text) for pattern in _STRONG_EXECUTION_PATTERNS)
        ):
            return None
        return cls(
            requires_terminal_evidence=True,
            require_objective_evidence=True,
            source=("parsed_objective_criteria" if criteria else "explicit_execution_language"),
            success_criteria=tuple(item.label for item in criteria) or ("verified terminal outcome",),
            criteria=criteria,
        )

    def relaxed(self, reason: str) -> "CompletionContract":
        """降级为软契约：保留「检测到执行语气」的记录，但不再阻断收尾。

        没有可解析验收条件、也没有可信适配器时，终局证据永远产生不了
        （``terminal_outcome`` 的唯一来源是适配器观测），严格契约就等于把
        「请执行现有测试」这类普通任务判成永远不可完成，只能耗尽迭代预算。
        降级而不是直接丢弃契约，是为了留下审计痕迹——否则无法区分
        「没检测到执行语气」和「检测到但不可满足」。
        """
        return replace(
            self,
            requires_terminal_evidence=False,
            source=f"relaxed:{reason}",
        )

    @staticmethod
    def release_requested(text: str) -> bool:
        """Explicit user cancellation always releases the continuation guard."""

        return bool(text and any(pattern.search(text) for pattern in _RELEASE_PATTERNS))

    @classmethod
    def from_dict(cls, payload: Any) -> "CompletionContract | None":
        if not isinstance(payload, dict):
            return None
        return cls(
            requires_terminal_evidence=bool(payload.get("requires_terminal_evidence")),
            require_objective_evidence=bool(payload.get("require_objective_evidence", True)),
            source=str(payload.get("source") or "explicit"),
            success_criteria=tuple(str(item) for item in payload.get("success_criteria", [])),
            terminal_outcome=(
                str(payload["terminal_outcome"])
                if payload.get("terminal_outcome") is not None else None
            ),
            evidence_refs={str(item) for item in payload.get("evidence_refs", [])},
            artifact_refs={str(item) for item in payload.get("artifact_refs", [])},
            observation_fingerprints={
                str(item) for item in payload.get("observation_fingerprints", [])
            },
            criteria=tuple(
                item
                for raw in payload.get("criteria", [])
                if (item := ObjectiveCriterion.from_dict(raw)) is not None
            ),
        )

    def observe(self, envelope: ObservationEnvelope, *, step: int | None = None) -> None:
        """吸收一次观测。

        信任分层：只有可信适配器（``Tool.trusted_observer``）能置终局。此前任何
        进程只要打印 ``{"terminal_outcome": "success"}`` 就能把任务判成完成，
        而真实执行反而因为拿不到终局被卡死——同一个缺陷的两面。
        普通工具与 exec 的观测仍照常推进 criteria、progress 与证据集合。
        """
        # Adapter-provided references are authoritative only when the adapter owns
        # the observation. A generic process can print arbitrary strings here;
        # accepting them lets model-authored stdout manufacture its own evidence.
        if envelope.trusted:
            self.evidence_refs.update(envelope.evidence_refs)
            self.artifact_refs.update(envelope.artifact_refs)
        if envelope.has_objective_evidence and envelope.raw_fingerprint:
            self.observation_fingerprints.add(envelope.raw_fingerprint)
        if envelope.terminal_kind is not None and envelope.trusted:
            self.terminal_outcome = envelope.terminal_kind
        criterion_evidence = (
            set(envelope.evidence_refs) | set(envelope.artifact_refs)
            if envelope.trusted
            else set()
        )
        if not criterion_evidence and step is not None:
            # 退回**可回查**的轨迹引用，而不是自产的观测指纹：指纹只能证明
            # "我见过这段输出"，证明不了它真的发生过，等于让证据检查自我满足。
            criterion_evidence.add(f"step:{step}")
        for criterion in self.criteria:
            before = criterion.satisfied
            criterion.observe(envelope.state)
            if criterion.satisfied and (not before or not criterion.evidence_refs):
                criterion.evidence_refs.update(criterion_evidence)

    @property
    def has_objective_evidence(self) -> bool:
        return bool(self.evidence_refs or self.artifact_refs or self.observation_fingerprints)

    @property
    def succeeded(self) -> bool:
        if self.criteria:
            return all(item.satisfied and item.evidence_refs for item in self.criteria)
        return self.terminal_outcome == "success" and (
            not self.require_objective_evidence or self.has_objective_evidence
        )

    @property
    def terminal_failure(self) -> bool:
        return self.terminal_outcome == "failure"

    def final_guard_message(self, *, observed_only: bool = False) -> str | None:
        if not self.requires_terminal_evidence or self.succeeded or self.terminal_failure:
            return None
        if self.criteria:
            criteria = [item for item in self.criteria if item.observation_count > 0] if observed_only else list(self.criteria)
            if observed_only and not criteria:
                return None
            pending = [
                f"{item.label}（当前：{item.observed_value!r}）"
                for item in criteria if not item.satisfied
            ]
            unverified = [
                item.label for item in criteria
                if item.satisfied and not item.evidence_refs
            ]
            if observed_only and not pending and not unverified:
                return None
            parts = []
            if pending:
                parts.append("未达成：" + "；".join(pending))
            if unverified:
                parts.append("缺少证据：" + "；".join(unverified))
            reason = "。".join(parts) or "结构化目标条件尚未形成可验证终局。"
        elif self.terminal_outcome == "success" and not self.has_objective_evidence:
            reason = "工具报告了成功，但没有附带状态、状态变化、证据引用或产物引用。"
        else:
            reason = "尚未观察到工具或环境适配器报告的可验证终局。"
        return (
            "[Completion contract]\n"
            f"{reason} 当前禁止把分析、计划或候选方案作为最终完成结果。"
            "请继续执行能够改变或验证目标状态的工具；若确实无法继续，应取得明确的"
            "失败/阻塞终局证据，而不是仅用文字宣称完成。没有专用适配器时，可让验证"
            "脚本只输出一个标准 JSON 对象，例如 state 与 progress；运行时会把"
            "该观测绑定到当前轨迹步，脚本不要自行生成 evidence_refs。核心不会从"
            "普通日志中猜测终局。"
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("evidence_refs", "artifact_refs", "observation_fingerprints"):
            payload[key] = sorted(payload[key])
        payload["criteria"] = [item.to_dict() for item in self.criteria]
        return payload

    def execution_guidance(self) -> str | None:
        """Give the model the evidence protocol before it chooses an executor."""

        if not self.criteria:
            return None
        state_example = {item.key: item.target for item in self.criteria}
        conditions = "; ".join(
            f"{item.key} {item.operator} {item.target!r}" for item in self.criteria
        )
        example = json.dumps({"state": state_example}, ensure_ascii=False)
        return (
            "[Objective contract: adapter protocol]\n"
            f"Verified conditions: {conditions}. Completion is recognized only from structured "
            "tool/adapter state anchored to immutable trace evidence; ordinary stdout prose and "
            "process exit code 0 do not satisfy these conditions. Prefer a dedicated adapter "
            "returning a dictionary, or make a short verification process exit after printing "
            f"exactly one JSON object: {example}. Do not print evidence_refs: the runtime assigns "
            "the current step reference after observing the process result."
        )

    def completion_evidence(self) -> list[str]:
        """Human-readable evidence suitable for closing the authoritative root goal."""

        return [
            f"{item.label}：观测值 {item.observed_value!r}；证据 {', '.join(sorted(item.evidence_refs))}"
            for item in self.criteria if item.satisfied and item.evidence_refs
        ]


__all__ = ["CompletionContract", "ObjectiveCriterion"]
