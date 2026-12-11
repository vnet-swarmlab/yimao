"""Domain-neutral observation envelopes emitted by tools and adapters.

The runtime deliberately does not infer domain fields such as game levels,
test counts, browser URLs, or database rows.  Integrations translate those
values into this small protocol; unadapted tools continue to work as opaque
text results.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

_SUCCESS_TERMINALS = frozenset(
    {"success", "succeeded", "completed", "complete", "passed", "achieved", "done", "verified"}
)
_FAILURE_TERMINALS = frozenset(
    {"failure", "failed", "error", "blocked", "cancelled", "canceled", "aborted"}
)
_PROTOCOL_KEYS = frozenset({
    "state", "delta", "progress", "terminal_outcome", "evidence_refs", "artifact_refs",
    "verification_candidate", "verification_candidates", "verification_result",
    "verification_results",
})
_EXIT_SUFFIX = re.compile(r"\n+\s*Exit code:\s*0\s*$", re.IGNORECASE)
# 隐式 state 的体积上限（见 _implicit_state）。
_MAX_IMPLICIT_STATE_CHARS = 4_000

# 观测信任等级。协议 JSON 谁都能打印——任意进程只要输出
# {"terminal_outcome": "success"} 就曾能把任务判成完成。等级把「谁在说」和
# 「说了什么」分开：只有适配器的话能定终局，普通进程只能推进指标。
TRUSTED_ADAPTER = "trusted_adapter"
GENERIC_EXEC = "generic_exec"
MODEL_REPORT = "model_report"
# 广谱执行器：输出完全由被执行的命令决定，可信度等同于「模型让它打印什么」。
_GENERIC_EXECUTION_TOOLS = frozenset({"exec", "write_stdin", "python"})


def observation_source(tool: Any, tool_name: str = "") -> str:
    """判定一次工具结果的信任等级。

    适配器通过 ``Tool.trusted_observer`` 自行声明；运行时不猜领域、也不维护
    工具白名单，因此新接入的适配器无需改动本函数。
    """
    if getattr(tool, "trusted_observer", False):
        return TRUSTED_ADAPTER
    name = str(tool_name or getattr(tool, "name", "") or "")
    if name in _GENERIC_EXECUTION_TOOLS:
        return GENERIC_EXEC
    return MODEL_REPORT


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _fingerprint(value: Any) -> str | None:
    if value is None:
        return None
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()[:20]


def _string_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))


def _summary(result: Any, *, limit: int = 480) -> str:
    if isinstance(result, str):
        return " ".join(result.split())[:limit]
    if isinstance(result, dict):
        for key in ("summary", "message", "detail"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return " ".join(value.split())[:limit]
    return " ".join(_canonical_json(result).split())[:limit]


def _decode_explicit_json_result(value: str) -> dict[str, Any] | None:
    """Accept exact protocol JSON, including successful shell stdout wrappers.

    This is deliberately not a regex search through arbitrary logs. A script can
    participate in the adapter protocol by printing exactly one JSON object;
    ordinary prose containing JSON or domain words remains opaque.
    """

    text = _EXIT_SUFFIX.sub("", value.strip()).strip()
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if _PROTOCOL_KEYS & payload.keys():
        return payload
    return _implicit_state(payload)


def _implicit_state(payload: dict[str, Any]) -> dict[str, Any] | None:
    """把「整份输出就是一个不含协议键的 JSON 对象」按 state 收下。

    opt-in 信号没有变，仍然是「整份输出恰好是一个 JSON 对象」——变的只是不再
    要求把领域键手动套进 ``state``。实证：一次 run 里模型正确地打印了 5 份单一
    JSON（``{"logged_in": true, "exp": 0, ...}``），只因键在顶层而全部被丢弃，
    其中第一份就已经含有目标指标。这是合理的简写，解码器应当接住。

    仍然不猜领域：不解释任何键的含义，也不会凭这条路径产生终局——
    ``terminal_outcome`` 是协议键，走的是上面那条分支且另受信任等级约束。
    """
    if not payload:
        return None
    # 没有任何标量叶子的对象不是测量结果（判据只匹配标量叶子）。
    if not any(isinstance(item, (str, int, float, bool)) for item in payload.values()):
        return None
    # 体积上限挡住「exec 里 cat 一个大 JSON 文件」这类误判：状态上报是小的，
    # 而 state 会被指纹化、存进检查点、还可能成为判据的 observed_value。
    if len(_canonical_json(payload)) > _MAX_IMPLICIT_STATE_CHARS:
        return None
    return {"state": payload}


def _decode_transport_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    """Decode an explicit protocol object carried by a generic transport.

    Process, RPC, and terminal tools commonly return transport metadata around
    an ``output`` string.  Adapters should not have to give up persistent or
    asynchronous execution merely to participate in the observation protocol.
    We therefore unwrap only an *exact* JSON object from a successful, finished
    transport.  Arbitrary logs, partial streams, failed processes, and prose
    containing JSON remain opaque.
    """

    output = result.get("output")
    if not isinstance(output, str):
        return None
    status = str(result.get("status") or "").strip().lower()
    exit_code = result.get("exit_code")
    if result.get("timed_out") is True:
        return None
    if isinstance(exit_code, int) and exit_code != 0:
        return None
    if status in {"running", "pending", "busy", "in_progress"}:
        return None
    return _decode_explicit_json_result(output)


@dataclass(frozen=True, slots=True)
class ObservationEnvelope:
    """Canonical facts extracted from a single tool result.

    ``raw_fingerprint`` gives the evidence ledger a stable identity without
    copying large raw outputs into the model context.  ``state`` and ``delta``
    remain adapter-owned dictionaries: the runtime stores and fingerprints
    them, but never interprets their domain keys.
    """

    status: str = "unknown"
    summary: str = ""
    state: dict[str, Any] | None = None
    delta: dict[str, Any] | None = None
    progress: float | None = None
    terminal_outcome: str | None = None
    confidence: float = 0.0
    evidence_refs: tuple[str, ...] = ()
    artifact_refs: tuple[str, ...] = ()
    action_units: float | None = None
    verification_candidates: tuple[dict[str, Any], ...] = ()
    verification_results: tuple[dict[str, Any], ...] = ()
    raw_fingerprint: str | None = None
    # 谁在说这句话。缺省取最低等级：未标注来源的观测不得改变终局。
    source: str = MODEL_REPORT

    @property
    def trusted(self) -> bool:
        """本观测能否单独判定任务终局。"""
        return self.source == TRUSTED_ADAPTER

    @property
    def terminal_kind(self) -> str | None:
        value = str(self.terminal_outcome or "").strip().lower()
        if value in _SUCCESS_TERMINALS:
            return "success"
        if value in _FAILURE_TERMINALS:
            return "failure"
        return None

    @property
    def has_objective_evidence(self) -> bool:
        return bool(
            self.evidence_refs
            or self.artifact_refs
            or self.state is not None
            or self.delta is not None
            or self.progress is not None
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def observation_envelope(
    result: Any,
    *,
    transport_status: str = "",
    source: str = MODEL_REPORT,
    content_only: bool = False,
) -> ObservationEnvelope:
    """Normalize the explicit observation protocol without guessing domains."""

    if content_only:
        return ObservationEnvelope(
            status=transport_status or "unknown", summary=_summary(result),
            raw_fingerprint=_fingerprint(result), source=source,
        )
    if isinstance(result, str) and (decoded := _decode_explicit_json_result(result)) is not None:
        return observation_envelope(decoded, transport_status=transport_status, source=source)
    if not isinstance(result, dict):
        return ObservationEnvelope(
            status=transport_status or "unknown",
            summary=_summary(result),
            raw_fingerprint=_fingerprint(result),
            source=source,
        )

    # Keep transport handling domain-neutral: an adapter opts in by emitting
    # exactly one protocol JSON object.  The outer process/RPC dictionary is
    # lifecycle metadata, not environment state.
    if decoded := _decode_transport_payload(result):
        return observation_envelope(decoded, transport_status=transport_status, source=source)

    progress = result.get("progress")
    confidence = result.get("confidence", 1.0 if progress is not None else 0.0)
    if isinstance(progress, dict):
        confidence = progress.get("confidence", confidence)
        progress = progress.get("value")
    if isinstance(progress, bool) or not isinstance(progress, (int, float)):
        progress = None
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        confidence = 0.0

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
    artifact_value = result.get("artifact_refs", [])

    candidates_value = result.get("verification_candidates", [])
    if isinstance(result.get("verification_candidate"), dict):
        candidates_value = [*candidates_value, result["verification_candidate"]]
    candidates = tuple(
        dict(item) for item in candidates_value if isinstance(item, dict)
    ) if isinstance(candidates_value, list) else ()

    verification_value = result.get("verification_results", [])
    if isinstance(result.get("verification_result"), dict):
        verification_value = [*verification_value, result["verification_result"]]
    verification_results = tuple(
        dict(item) for item in verification_value if isinstance(item, dict)
    ) if isinstance(verification_value, list) else ()

    state = result.get("state") if isinstance(result.get("state"), dict) else None
    delta = result.get("delta") if isinstance(result.get("delta"), dict) else None
    terminal = result.get("terminal_outcome")
    return ObservationEnvelope(
        status=str(result.get("status") or transport_status or "unknown").lower(),
        summary=_summary(result),
        state=state,
        delta=delta,
        progress=float(progress) if progress is not None else None,
        terminal_outcome=str(terminal) if terminal is not None else None,
        confidence=min(1.0, max(0.0, float(confidence))),
        evidence_refs=_string_tuple(evidence_value),
        artifact_refs=_string_tuple(artifact_value),
        action_units=action_units,
        verification_candidates=candidates,
        verification_results=verification_results,
        raw_fingerprint=_fingerprint(result),
        source=source,
    )


__all__ = ["ObservationEnvelope", "observation_envelope"]
