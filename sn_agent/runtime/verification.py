"""Priority queue for cheap, executable verification candidates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sn_agent.runtime.observation import ObservationEnvelope

_FINAL_STATUSES = frozenset({"verified", "rejected", "invalid", "abandoned"})
# 广谱执行器：一个欠指定的候选放宽后可能授权完全无关的调用，因此保留严格相等。
_STRICT_MATCH_TOOLS = frozenset({"exec"})
# 只影响调用返回时机、不改变被执行动作身份的传输参数。它们不应让一个已经绑定
# 的命令失配；安全相关参数（command/working_dir/timeout/tty）仍参与严格匹配。
_NON_IDENTITY_ARGUMENTS: dict[str, frozenset[str]] = {
    "exec": frozenset({"yield_time_ms"}),
}


def _identity_arguments(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    ignored = _NON_IDENTITY_ARGUMENTS.get(str(tool_name), frozenset())
    return {key: value for key, value in arguments.items() if key not in ignored}


@dataclass(slots=True)
class VerificationCandidate:
    candidate_id: str
    claim: str
    next_action: str
    source_evidence: tuple[str, ...] = ()
    estimated_cost: float = 1.0
    safety: str = "normal"
    tool_name: str = ""
    tool_arguments: dict[str, Any] = field(default_factory=dict)
    attempts: int = 0
    last_execution_ref: str = ""
    launch_execution_ref: str = ""
    active_process_id: str = ""
    last_observation_fingerprint: str = ""
    status: str = "pending"
    resolution: str = ""

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "VerificationCandidate | None":
        claim = str(payload.get("claim") or "").strip()
        next_action = str(payload.get("next_action") or payload.get("action_hint") or "").strip()
        if not claim or not next_action:
            return None
        candidate_id = str(payload.get("id") or payload.get("candidate_id") or "").strip()
        if not candidate_id:
            raw = json.dumps([claim, next_action], ensure_ascii=False, sort_keys=True)
            candidate_id = "verify-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        cost = payload.get("estimated_cost", 1.0)
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or cost <= 0:
            cost = 1.0
        evidence = payload.get("source_evidence", payload.get("evidence_refs", []))
        return cls(
            candidate_id=candidate_id[:80],
            claim=claim[:320],
            next_action=next_action[:600],
            source_evidence=tuple(
                dict.fromkeys(str(item).strip() for item in evidence if str(item).strip())
            ) if isinstance(evidence, (list, tuple)) else (),
            estimated_cost=float(cost),
            safety=str(payload.get("safety") or "normal")[:40],
            tool_name=str(payload.get("tool_name") or "").strip()[:80],
            tool_arguments=(
                dict(payload.get("tool_arguments") or {})
                if isinstance(payload.get("tool_arguments"), dict) else {}
            ),
        )

    def matches(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        """候选是**约束**，不是快照：候选显式给出的键值必须一致，多余键允许。

        改自严格字典相等。相等匹配要求模型两次逐字写出同一个 dict，而工具的可选
        参数默认值来自 ``execute()`` 的 Python 签名、不在注册时出现，于是「注册时
        省略、调用时填上」这种完全正常的写法会失配，弱模型被卡在无法自解的循环里。

        广谱执行器（``_STRICT_MATCH_TOOLS``）保留动作身份严格相等：对 shell 这类
        工具，欠指定的候选一旦被放宽就可能授权无关调用。仅忽略明确不改变动作
        身份的传输参数（例如 exec.yield_time_ms）。
        """

        if not self.tool_name or self.tool_name != str(tool_name):
            return False
        if not isinstance(arguments, dict):
            return False
        if self.tool_name in _STRICT_MATCH_TOOLS:
            return (
                _identity_arguments(self.tool_name, arguments)
                == _identity_arguments(self.tool_name, self.tool_arguments)
            )
        return all(
            key in arguments and arguments[key] == value
            for key, value in self.tool_arguments.items()
        )

    def mismatch_summary(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Return a compact, field-level explanation for a near binding miss."""

        if self.tool_name != str(tool_name):
            return f"tool_name expected {self.tool_name!r}, got {str(tool_name)!r}"
        if not isinstance(arguments, dict):
            return f"arguments expected object, got {type(arguments).__name__}"
        if self.tool_name in _STRICT_MATCH_TOOLS:
            expected = _identity_arguments(self.tool_name, self.tool_arguments)
            actual = _identity_arguments(self.tool_name, arguments)
            keys = sorted(set(expected) | set(actual))
            differences = [
                f"{key}: expected {expected.get(key, '<omitted>')!r}, "
                f"got {actual.get(key, '<omitted>')!r}"
                for key in keys
                if expected.get(key, object()) != actual.get(key, object())
            ]
        else:
            differences = [
                f"{key}: expected {value!r}, got {arguments.get(key, '<omitted>')!r}"
                for key, value in self.tool_arguments.items()
                if key not in arguments or arguments[key] != value
            ]
        return "; ".join(differences) or "no semantic argument mismatch"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VerificationQueue:
    """Store candidates while leaving authorization and execution to normal tools."""

    def __init__(
        self,
        state_path: str | Path | None = None,
        *,
        max_final_deferrals: int = 5,
    ) -> None:
        self._items: dict[str, VerificationCandidate] = {}
        self._last_guided: str | None = None
        self._guidance_tick = 0
        self._last_guidance_tick = -1
        # 收尾拦截上限（防死锁）。不持久化：续跑重新给一次额度，
        # 因为跨进程后旧候选的绑定进程/连接大概率已经不存在了。
        self._max_final_deferrals = max(1, max_final_deferrals)
        self._final_deferrals = 0
        self._state_path = Path(state_path) if state_path is not None else None
        self._load()

    def _load(self) -> None:
        if self._state_path is None or not self._state_path.is_file():
            return
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            return
        for raw in payload.get("candidates", []) if isinstance(payload, dict) else []:
            if not isinstance(raw, dict):
                continue
            candidate = VerificationCandidate.from_payload(raw)
            if candidate is None:
                continue
            candidate.status = str(raw.get("status") or "pending")
            candidate.resolution = str(raw.get("resolution") or "")
            candidate.attempts = max(0, int(raw.get("attempts") or 0))
            candidate.last_execution_ref = str(raw.get("last_execution_ref") or "")
            candidate.launch_execution_ref = str(raw.get("launch_execution_ref") or "")
            # Managed process IDs are kernel-local and never survive a process
            # restart. Keep the launch trace for diagnostics, but require the
            # original bound exec to be rerun after resume.
            candidate.active_process_id = ""
            candidate.last_observation_fingerprint = str(
                raw.get("last_observation_fingerprint") or ""
            )
            self._items[candidate.candidate_id] = candidate

    def _persist(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps({"candidates": self.snapshot()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self._state_path)

    def register(self, payload: dict[str, Any]) -> VerificationCandidate | None:
        candidate = VerificationCandidate.from_payload(payload)
        if candidate is None:
            return None
        previous = self._items.get(candidate.candidate_id)
        if previous is not None and previous.status not in _FINAL_STATUSES:
            # A candidate may first be discovered conceptually and then bound
            # once the concrete tool call is known.  Enriching the pending item
            # avoids requiring a duplicate id solely to make it executable.
            changed = False
            if candidate.tool_name and not previous.tool_name:
                previous.tool_name = candidate.tool_name
                previous.tool_arguments = dict(candidate.tool_arguments)
                changed = True
            merged_evidence = tuple(dict.fromkeys(
                (*previous.source_evidence, *candidate.source_evidence)
            ))
            if merged_evidence != previous.source_evidence:
                previous.source_evidence = merged_evidence
                changed = True
            if changed:
                self._persist()
            return previous
        self._items[candidate.candidate_id] = candidate
        self._persist()
        return candidate

    def resolve(self, candidate_id: str, status: str, *, resolution: str = "") -> bool:
        candidate = self._items.get(str(candidate_id))
        normalized = str(status).strip().lower()
        if candidate is None or normalized not in _FINAL_STATUSES:
            return False
        candidate.status = normalized
        candidate.resolution = str(resolution).strip()[:320]
        self._persist()
        return True

    def get(self, candidate_id: str) -> VerificationCandidate | None:
        return self._items.get(str(candidate_id))

    def observe(self, envelope: ObservationEnvelope) -> None:
        for payload in envelope.verification_candidates:
            self.register(payload)
        for payload in envelope.verification_results:
            self.resolve(
                str(payload.get("id") or payload.get("candidate_id") or ""),
                str(payload.get("status") or ""),
                resolution=str(payload.get("summary") or payload.get("resolution") or ""),
            )
        if envelope.terminal_kind == "success":
            # A verified task terminal supersedes any narrower pending checks.
            for candidate in self.pending():
                candidate.status = "verified"
                candidate.resolution = "superseded by verified terminal outcome"
            self._persist()
        elif envelope.terminal_kind == "failure":
            for candidate in self.pending():
                candidate.status = "abandoned"
                candidate.resolution = "superseded by evidence-backed terminal failure"
            self._persist()

    def record_execution(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        envelope: ObservationEnvelope,
        *,
        step_ref: str,
        failed: bool = False,
        failure_summary: str = "",
        raw_result: Any = None,
    ) -> VerificationCandidate | None:
        """Associate a real tool execution with the cheapest matching candidate."""

        process_id = ""
        process_status = ""
        if isinstance(raw_result, dict):
            process_id = str(raw_result.get("process_id") or "").strip()
            process_status = str(raw_result.get("status") or "").strip().lower()
        continuation = str(tool_name) == "write_stdin"
        candidate = (
            next(
                (
                    item for item in self.pending()
                    if item.active_process_id
                    and item.active_process_id == str(arguments.get("process_id") or "").strip()
                ),
                None,
            )
            if continuation
            else next(
                (item for item in self.pending() if item.matches(tool_name, arguments)),
                None,
            )
        )
        if candidate is None:
            return None
        if not continuation:
            candidate.attempts += 1
        candidate.last_observation_fingerprint = str(envelope.raw_fingerprint or "")
        running = process_status in {"running", "pending", "busy", "in_progress"}
        if not continuation and process_id and running:
            candidate.launch_execution_ref = str(step_ref)
            candidate.active_process_id = process_id
            candidate.last_execution_ref = ""
            self._last_guided = None
            self._persist()
            return candidate

        # Immediate executions and terminal process continuations become the
        # citable execution. A launch that merely returned a process handle is
        # lifecycle state, not proof that the bound action completed.
        candidate.last_execution_ref = str(step_ref)
        if continuation:
            if running:
                self._last_guided = None
                self._persist()
                return candidate
            candidate.active_process_id = ""
        if failed:
            candidate.status = "rejected"
            candidate.resolution = (
                "bound action failed: " + str(failure_summary or envelope.summary or "unknown error")
            )[:320]
        # Force the next guidance to explain that execution happened and needs
        # an explicit evidence-backed resolution.
        self._last_guided = None
        self._persist()
        return candidate

    def pending(self) -> list[VerificationCandidate]:
        return sorted(
            (item for item in self._items.values() if item.status == "pending"),
            key=lambda item: (item.estimated_cost, item.candidate_id),
        )

    def matching_pending(
        self, tool_name: str, arguments: dict[str, Any],
    ) -> VerificationCandidate | None:
        """Return the cheapest pending candidate bound to this exact action."""

        return next(
            (item for item in self.pending() if item.matches(tool_name, arguments)),
            None,
        )

    def snapshot(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self._items.values()]

    def reset(self) -> None:
        """Drop task-local candidates when the authoritative task changes."""

        self._items.clear()
        self._last_guided = None
        self._guidance_tick = 0
        self._last_guidance_tick = -1
        self._persist()

    def revalidate_pending(self, argument_preparer: Any) -> list[dict[str, str]]:
        """Invalidate stale persisted bindings that current tools cannot execute."""

        invalidated: list[dict[str, str]] = []
        changed = False
        for candidate in self.pending():
            if not candidate.tool_name:
                continue
            try:
                _, prepared_arguments, error = argument_preparer(
                    candidate.tool_name, dict(candidate.tool_arguments),
                )
            except Exception as exc:
                prepared_arguments = None
                error = f"target validation raised {type(exc).__name__}: {exc}"
            if error is not None or not isinstance(prepared_arguments, dict):
                reason = str(error or "target arguments are not an object")[:240]
                candidate.status = "invalid"
                candidate.resolution = f"stale unexecutable binding: {reason}"[:320]
                invalidated.append({"candidate_id": candidate.candidate_id, "reason": reason})
                changed = True
                continue
            if prepared_arguments != candidate.tool_arguments:
                candidate.tool_arguments = prepared_arguments
                changed = True
        if changed:
            self._persist()
        return invalidated

    def guidance_message(
        self, *, only_new: bool = True, repeat_every: int = 3,
    ) -> str | None:
        self._guidance_tick += 1
        pending = self.pending()
        if not pending:
            return None
        candidate = pending[0]
        repeated_too_soon = (
            candidate.candidate_id == self._last_guided
            and self._guidance_tick - self._last_guidance_tick < max(1, repeat_every)
        )
        if only_new and repeated_too_soon:
            return None
        self._last_guided = candidate.candidate_id
        self._last_guidance_tick = self._guidance_tick
        evidence = ", ".join(candidate.source_evidence) or "registered observation"
        execution = (
            f"The bound process is still running from {candidate.launch_execution_ref}; "
            f"continue it with write_stdin(process_id={candidate.active_process_id!r}) and "
            "resolve only after a terminal observation.\n"
            if candidate.active_process_id else
            f"The bound action has been executed {candidate.attempts} time(s); latest trace: "
            f"{candidate.last_execution_ref}. Resolve the candidate now using that observation, "
            "or rerun it if the observation was incomplete.\n"
            if candidate.attempts and candidate.last_execution_ref else ""
        )
        binding = (
            f"Bound tool action: {candidate.tool_name} "
            f"{json.dumps(candidate.tool_arguments, ensure_ascii=False, sort_keys=True)}.\n"
            if candidate.tool_name else ""
        )
        return (
            "[Verification priority]\n"
            f"A low-cost executable candidate is pending: {candidate.candidate_id}.\n"
            f"Claim: {candidate.claim}\n"
            f"Next verification action: {candidate.next_action}\n"
            f"{binding}"
            f"{execution}"
            f"Source evidence: {evidence}.\n"
            "Execute this verification before further broad exploration. Use the normal tool and "
            "authorization path. An adapter can resolve it with verification_result; if new evidence "
            "invalidates or supersedes it, call verification(action='abandon', candidate_id=..., "
            "resolution=<concrete reason>). Abandoning the hypothesis does not complete the task."
        )

    def final_guard_message(self) -> str | None:
        """未解决的候选拦截收尾；但拦截次数有上限。

        verified/rejected 需要执行证据，行政性 abandon 可以释放错误候选；但模型
        仍可能完全不调用解除动作。实证中曾连续 9 轮出现 "Pending verification
        deferred final answer"，所以与 runner 的 ``max_continuation_gates`` 一样，
        硬门禁还必须有「坚持即放行」的最终出口。
        """
        pending = self.pending()
        if not pending:
            self._final_deferrals = 0
            return None
        if self._final_deferrals >= self._max_final_deferrals:
            return None
        self._final_deferrals += 1
        candidate = pending[0]
        return (
            "[Verification commitment]\n"
            f"Candidate {candidate.candidate_id} is still pending, so do not finalize yet. "
            f"Execute: {candidate.next_action}. If it is no longer valid, abandon it explicitly: "
            "verification(action='abandon', candidate_id=..., "
            "resolution=<why it is invalid>). Abandoning a hypothesis requires no execution "
            "evidence and does not claim task completion. "
            f"(deferral {self._final_deferrals}/{self._max_final_deferrals} before finalizing "
            "is allowed anyway)"
        )


__all__ = ["VerificationCandidate", "VerificationQueue"]
