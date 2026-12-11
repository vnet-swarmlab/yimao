"""Model-facing registration and resolution of executable verification candidates."""

from __future__ import annotations

import re
from typing import Any

from sn_agent.runtime.verification import VerificationQueue
from sn_agent.tools.base import Tool, tool_parameters
from sn_agent.tools.schema import (
    ArraySchema,
    NumberSchema,
    ObjectSchema,
    StringSchema,
    tool_parameters_schema,
)

_MAX_STATE_KEYS = 12
_MAX_STATE_TEXT = 120
_STEP_ANYWHERE = re.compile(r"step[:\s]*(\d+)", re.IGNORECASE)
# 可绑定的 exec 命令长度上限。超过它、或含换行的内联脚本，模型无法逐字节重现。
_MAX_BOUND_COMMAND = 300
_MAX_REPORTED_PROBLEMS = 4


def _ref_problems(values: Any, horizon: int | None) -> list[str]:
    """逐条说明证据引用为什么不可用。

    此前所有失败都回同一句「do not resolve to prior successful observations」，
    听上去是语义问题（那一步证明不了），而实测 328 条引用里 58% 根本没解析出
    ``step:N``、16% 引用的是当前步——都是语法问题。模型从那句话里学不到正确
    格式，只能继续换措辞重试。
    """
    problems: list[str] = []
    for value in values or []:
        raw = str(value).strip()
        if not raw:
            continue
        match = _STEP_ANYWHERE.search(raw)
        if match is None:
            problems.append(
                f'{raw[:60]!r} is not a step reference — file paths, log lines, '
                "subagent run ids, and quoted text are not accepted"
            )
            continue
        number = int(match.group(1))
        if horizon is not None and number > horizon:
            problems.append(
                f'"step:{number}" is the step you are running right now (or later); '
                f"cite an earlier step whose result you have already seen "
                f"(latest citable is step:{horizon})"
            )
    return problems[:_MAX_REPORTED_PROBLEMS]


def _evidence_guidance(problems: list[str], *, omit_hint: str = "") -> str:
    """把逐条问题拼成一条能照着改的提示。"""
    detail = (" Problems: " + "; ".join(problems) + ".") if problems else ""
    return (
        "Each entry must be a bare step token like \"step:137\" and nothing else — "
        "one step per array element." + detail + omit_hint
    )


def _unbindable_command(tool_name: str, arguments: dict[str, Any]) -> str | None:
    """拒绝把无法逐字节重现的命令绑成候选。

    绑定要求随后的调用与候选**精确相同**。而一段内联脚本里有嵌套引号和多重
    转义（实证：绑定过一条 900 字符的 python3 -c，内含 ``r'\\\\x1b\\\\[[0-9;]*[m'``），
    转义层数取决于模型每次怎么序列化，它想合规也做不到——于是候选既执行不了、
    又因为「已有活动候选」注册不了新的，只能靠 abandon 脱身。

    与本周其他几处「身份比行为更细」的问题不同：那些是模型绕过判定，这里是
    模型无法满足判定。所以修在注册这一刻，别让陷阱被设下。
    """
    if tool_name != "exec":
        return None
    command = str(arguments.get("command") or "")
    if "\n" in command:
        reason = "contains newlines (an inline script)"
    elif len(command) > _MAX_BOUND_COMMAND:
        reason = f"is {len(command)} characters long (limit {_MAX_BOUND_COMMAND})"
    else:
        return None
    return (
        f"Cannot bind this command: it {reason}, and a bound action must be "
        "reproduced byte-for-byte on the next call — nested quotes and escape "
        "sequences will not survive that round trip. Write the script to a file "
        "first, then bind the short invocation instead "
        "(tool_arguments={'command': 'python3 /path/to/script.py'})."
    )


def _flat_state(value: Any) -> dict[str, Any]:
    """把模型回报的观测状态收成一层标量字典。

    只保留标量：criteria 匹配的是叶子名，嵌套结构对判定毫无增益，却能把任意
    体积的内容顺着状态通道灌进上下文与快照。键数与字符串长度同样设上限。
    """
    if not isinstance(value, dict):
        return {}
    flat: dict[str, Any] = {}
    for key, item in value.items():
        key_text = str(key or "").strip()
        if not key_text:
            continue
        if isinstance(item, (bool, int, float)):
            flat[key_text] = item
        elif isinstance(item, str):
            text = item.strip()
            if text:
                flat[key_text] = text[:_MAX_STATE_TEXT]
        if len(flat) >= _MAX_STATE_KEYS:
            break
    return flat


@tool_parameters(
    tool_parameters_schema(
        action=StringSchema(
            "Register/resolve/abandon a concrete verification, observe prior output, list it, or report an evidence-backed negative terminal.",
            enum=["register", "resolve", "abandon", "observe", "list", "report_terminal"],
        ),
        candidate_id=StringSchema("Stable candidate id.", max_length=80, nullable=True),
        claim=StringSchema("The claim that the next action will verify.", max_length=320, nullable=True),
        next_action=StringSchema(
            "Concrete next tool/action to execute; registering does not execute it.",
            max_length=600,
            nullable=True,
        ),
        tool_name=StringSchema(
            "Exact tool name for the bound execution; required when registering after an execution-commitment warning.",
            max_length=80,
            nullable=True,
        ),
        tool_arguments=ObjectSchema(
            description=(
                "Exact JSON object of arguments for the bound tool execution; do not encode "
                "this object as a string. Required with tool_name after an execution-commitment warning."
            ),
            additional_properties=True,
            nullable=True,
        ),
        source_evidence=ArraySchema(
            StringSchema(max_length=160), max_items=8, nullable=True,
        ),
        estimated_cost=NumberSchema(
            description="Relative execution cost; lower-cost candidates are prioritized.",
            minimum=0.01,
            maximum=1000,
            nullable=True,
        ),
        status=StringSchema(
            "Resolution state. It is ignored for register because every new candidate is pending.",
            enum=["pending", "verified", "rejected", "invalid", "abandoned"],
            nullable=True,
        ),
        resolution=StringSchema(
            "Observed result or concrete reason the candidate is no longer valid.",
            max_length=320,
            nullable=True,
        ),
        evidence_refs=ArraySchema(
            StringSchema(
                "Prior immutable step references, each a bare token like step:137. "
                "Every tool result is prefixed with its own [step:N] line — copy that "
                "number, never guess it.",
                max_length=160,
            ),
            max_items=8, nullable=True,
        ),
        observed_state=ObjectSchema(
            description=(
                "Objective values you just observed in the executed action's output, as a flat "
                "JSON object (for example {\"exp\": 1350, \"account_created\": true}). Accepted "
                "when resolving verified/rejected or with action='observe'. In both cases it is "
                "anchored to immutable trace evidence. This is how measured progress reaches "
                "the completion criteria — without it the runtime cannot tell that anything advanced."
            ),
            additional_properties=True,
            nullable=True,
        ),
        terminal_outcome=StringSchema(
            "Only negative task terminals may be model-reported; success must come from an adapter.",
            enum=["failure", "blocked"],
            nullable=True,
        ),
        required=["action"],
    )
)
class VerificationTool(Tool):
    """Maintain a task-independent queue; all real actions still use normal tools."""

    def __init__(
        self,
        queue: VerificationQueue,
        *,
        evidence_verifier: Any | None = None,
        evidence_horizon: Any | None = None,
        argument_normalizer: Any | None = None,
        argument_preparer: Any | None = None,
    ) -> None:
        self.queue = queue
        self.evidence_verifier = evidence_verifier
        # 最新可引用步号（可调用）。只用于把「引用了当前步」这个最常见的错误
        # 说清楚——它结构上永远不成立，而模型看不出来。
        self.evidence_horizon = evidence_horizon
        # 绑定参数按**目标工具的 schema**规范化后再入队，这样候选与后续真实调用
        # 走的是同一套规范化，"3000" 与 3000 不会再被当成两个不同的动作。
        self.argument_normalizer = argument_normalizer
        # 注册时必须验证目标工具本身的 schema。只归一化而不校验会允许注册一个
        # 永远不可能执行的候选（实证：exec.yield_time_ms=45000 超过上限 30000）。
        self.argument_preparer = argument_preparer
        self._observed_frontier: dict[str, bool | int | float | str] = {}
        self._verified_progress = 0.0
        self.startup_invalidations = (
            queue.revalidate_pending(argument_preparer)
            if argument_preparer is not None else []
        )

    def _state_progress(self, state: dict[str, Any]) -> float:
        """Count verified, monotonic state advances without domain knowledge."""

        advanced = False
        for key, value in state.items():
            if isinstance(value, bool):
                previous = self._observed_frontier.get(key)
                advanced = advanced or (previous is False and value is True)
                self._observed_frontier[key] = value
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                previous = self._observed_frontier.get(key)
                if isinstance(previous, (int, float)) and not isinstance(previous, bool):
                    advanced = advanced or value > previous
                    self._observed_frontier[key] = max(float(previous), float(value))
                else:
                    self._observed_frontier[key] = value
            elif isinstance(value, str):
                self._observed_frontier.setdefault(key, value)
        if advanced:
            self._verified_progress += 1.0
        return self._verified_progress

    def _horizon(self) -> int | None:
        if self.evidence_horizon is None:
            return None
        try:
            return int(self.evidence_horizon())
        except Exception:  # noqa: BLE001 - 诊断是旁路，取不到就不诊断
            return None

    @property
    def name(self) -> str:
        return "verification"

    @property
    def description(self) -> str:
        return (
            "Record observed evidence or track a concrete verification candidate; does not execute it. "
            "For existing tool output, use observe with a verbatim resolution excerpt, prior step:N "
            "evidence_refs, and measured observed_state. For a planned test, register tool_name and "
            "tool_arguments, run it, then resolve verified/rejected from the actual result. "
            "Use abandon for obsolete candidates. Report measured shortfalls too; do not invent "
            "references or mark a task complete from process exit alone. Ordinary actions do not "
            "require registration."
        )

    async def execute(
        self,
        action: str,
        candidate_id: str | None = None,
        claim: str | None = None,
        next_action: str | None = None,
        tool_name: str | None = None,
        tool_arguments: dict[str, Any] | None = None,
        source_evidence: list[str] | None = None,
        estimated_cost: float | None = None,
        status: str | None = None,
        resolution: str | None = None,
        evidence_refs: list[str] | None = None,
        observed_state: dict[str, Any] | None = None,
        terminal_outcome: str | None = None,
    ) -> dict[str, Any]:
        if action == "list":
            return {
                "status": "ok",
                "summary": f"{len(self.queue.pending())} verification candidate(s) pending",
                "verification_queue": self.queue.snapshot(),
            }
        if action == "observe":
            quote = str(resolution or "").strip()
            refs = tuple(
                str(item).strip()
                for item in (evidence_refs or [])
                if str(item).strip()
            )
            reported = _flat_state(observed_state)
            if not quote or not refs or not reported:
                # 点名缺的是哪一项。三个条件合成一句时，模型无法从报错里得知自己
                # 漏了什么——实测 20260904-143448 step 25：它填齐了 resolution 与
                # observed_state，只漏 evidence_refs，却被告知三样都要。
                missing = [
                    text for text, present in (
                        ("a verbatim resolution excerpt", quote),
                        ("prior evidence_refs, each a bare step token like step:137 "
                         "copied from the [step:N] prefix of the tool result you quote",
                         refs),
                        ("a non-empty flat observed_state", reported),
                    ) if not present
                ]
                return {
                    "status": "failed",
                    "failure_category": "invalid_observation_report",
                    "summary": "observe is missing " + "; ".join(missing),
                }
            if self.evidence_verifier is None:
                return {
                    "status": "failed",
                    "failure_category": "unverified_observation_evidence",
                    "summary": "observe requires an immutable trace evidence verifier",
                }
            try:
                verified_refs = tuple(self.evidence_verifier(
                    list(refs), allow_failed=False, claim=quote,
                ))
            except TypeError:
                verified_refs = ()
            if len(verified_refs) != len(refs):
                return {
                    "status": "failed",
                    "failure_category": "unverified_observation_evidence",
                    "summary": (
                        "observation resolution must be a verbatim excerpt of every "
                        "referenced prior successful observation. "
                        + _evidence_guidance(_ref_problems(refs, self._horizon()))
                    ),
                }
            return {
                "status": "ok",
                "summary": quote,
                "state": reported,
                "progress": self._state_progress(reported),
                "confidence": 1.0,
                "evidence_refs": list(verified_refs),
            }
        if action == "report_terminal":
            terminal = str(terminal_outcome or "").strip().lower()
            quote = str(resolution or "").strip()
            refs = tuple(str(item).strip() for item in (evidence_refs or []) if str(item).strip())
            if terminal not in {"failure", "blocked"} or not quote or not refs:
                return {
                    "status": "failed",
                    "failure_category": "invalid_terminal_report",
                    "summary": (
                        "report_terminal requires terminal_outcome=failure|blocked, a verbatim "
                        "resolution excerpt, and prior evidence_refs"
                    ),
                }
            if self.evidence_verifier is None:
                return {
                    "status": "failed",
                    "failure_category": "unverified_terminal_evidence",
                    "summary": "report_terminal requires an immutable trace evidence verifier",
                }
            if self.evidence_verifier is not None:
                try:
                    verified_refs = tuple(self.evidence_verifier(
                        list(refs), allow_failed=True, claim=quote,
                    ))
                except TypeError:
                    verified_refs = ()
                if len(verified_refs) != len(refs):
                    return {
                        "status": "failed",
                        "failure_category": "unverified_terminal_evidence",
                        "summary": (
                            "terminal resolution must be a verbatim excerpt of every referenced "
                            "prior observation"
                        ),
                    }
                refs = verified_refs
            return {
                "status": "ok",
                "summary": quote,
                "terminal_outcome": terminal,
                "evidence_refs": list(refs),
            }
        if action == "register":
            if not str(tool_name or "").strip() or not isinstance(tool_arguments, dict):
                return {
                    "status": "failed",
                    "failure_category": "invalid_bound_action",
                    "summary": "register requires tool_name and tool_arguments as an object; no unexecutable candidate was created",
                }
            bound_arguments = dict(tool_arguments or {})
            if tool_name and self.argument_preparer is not None:
                try:
                    _, prepared_arguments, preparation_error = self.argument_preparer(
                        str(tool_name), bound_arguments,
                    )
                except Exception:
                    prepared_arguments, preparation_error = None, (
                        "target tool argument validation failed unexpectedly"
                    )
                if preparation_error is not None or not isinstance(prepared_arguments, dict):
                    return {
                        "status": "failed",
                        "failure_category": "invalid_bound_action",
                        "summary": (
                            "cannot register an unexecutable bound action: "
                            f"{preparation_error or 'target arguments are not an object'}"
                        ),
                    }
                bound_arguments = prepared_arguments
                unbindable = _unbindable_command(str(tool_name), bound_arguments)
                if unbindable is not None:
                    return {
                        "status": "failed",
                        "failure_category": "invalid_bound_action",
                        "summary": unbindable,
                    }
            elif tool_name and bound_arguments and self.argument_normalizer is not None:
                try:
                    normalized_arguments = self.argument_normalizer(
                        str(tool_name), bound_arguments,
                    )
                except Exception:
                    normalized_arguments = None
                if isinstance(normalized_arguments, dict):
                    bound_arguments = normalized_arguments
            payload = {
                "id": candidate_id,
                "claim": claim,
                "next_action": next_action,
                "source_evidence": source_evidence or [],
                "estimated_cost": estimated_cost or 1.0,
                "tool_name": tool_name,
                "tool_arguments": bound_arguments,
            }
            requested_source_refs = tuple(
                str(item).strip() for item in (source_evidence or []) if str(item).strip()
            )
            if requested_source_refs and self.evidence_verifier is not None:
                verified_source_refs = tuple(self.evidence_verifier(list(requested_source_refs)))
                if len(verified_source_refs) != len(requested_source_refs):
                    return {
                        "status": "failed",
                        "failure_category": "unverified_source_evidence",
                        "summary": (
                            "source_evidence must resolve to prior successful observations; "
                            "future or fabricated references cannot register a candidate. "
                            + _evidence_guidance(
                                _ref_problems(requested_source_refs, self._horizon())
                            )
                        ),
                    }
                payload["source_evidence"] = list(verified_source_refs)
            candidate = self.queue.register(payload)
            if candidate is None:
                return {
                    "status": "failed",
                    "failure_category": "invalid_candidate",
                    "summary": "register requires non-empty claim and next_action",
                }
            return {
                "status": "ok",
                "summary": f"registered verification candidate {candidate.candidate_id}",
                "verification_candidate": candidate.to_dict(),
                "required_next_call": {
                    "tool_name": candidate.tool_name,
                    "tool_arguments": dict(candidate.tool_arguments),
                },
                "warnings": (
                    ["status is ignored for register; the candidate is pending until resolved"]
                    if status is not None else []
                ),
            }
        candidate_id = str(candidate_id or "").strip()
        # ``abandon`` is deliberately a first-class control action.  Asking a
        # weaker model to remember that "abandoned" is a *status* under the
        # unrelated action "resolve" created an exclusive-lock loop in real
        # runs.  Keep the old spelling supported for compatibility.
        normalized = (
            "abandoned" if action == "abandon" else str(status or "").strip().lower()
        )
        resolution = str(resolution or "").strip()
        if not candidate_id or not normalized or not resolution:
            return {
                "status": "failed",
                "failure_category": "invalid_resolution",
                "summary": (
                    "abandon requires candidate_id and resolution"
                    if action == "abandon"
                    else "resolve requires candidate_id, status, and an observed resolution"
                ),
            }
        if normalized == "pending":
            return {
                "status": "failed",
                "failure_category": "invalid_resolution",
                "summary": (
                    "resolve status cannot be pending; execute the bound action, then use "
                    "verified/rejected, or abandon the candidate"
                ),
            }
        candidate = self.queue.get(candidate_id)
        if candidate is None:
            return {
                "status": "failed",
                "failure_category": "unknown_candidate",
                "summary": f"cannot resolve candidate {candidate_id}",
            }
        refs = tuple(str(item).strip() for item in (evidence_refs or []) if str(item).strip())
        requires_execution_evidence = normalized in {"verified", "rejected"}
        if requires_execution_evidence and not refs and candidate.last_execution_ref:
            # The runtime owns trace identity.  Once the bound action ran, do
            # not require the model to copy an opaque step:N token correctly.
            refs = (candidate.last_execution_ref,)
        if requires_execution_evidence and not refs:
            return {
                "status": "failed",
                "failure_category": "missing_evidence",
                "summary": (
                    "resolving a candidate requires evidence_refs from the executed action "
                    "or a new observation. " + _evidence_guidance([])
                ),
            }
        if refs and self.evidence_verifier is not None:
            try:
                verified_refs = tuple(self.evidence_verifier(
                    list(refs), allow_failed=normalized != "verified",
                ))
            except TypeError:
                # Backward compatibility for adapters implementing the original
                # one-argument verifier protocol.
                verified_refs = tuple(self.evidence_verifier(list(refs)))
            if not verified_refs:
                return {
                    "status": "failed",
                    "failure_category": "unverified_evidence",
                    "summary": (
                        "evidence_refs do not resolve to prior successful observations. "
                        + _evidence_guidance(
                            _ref_problems(refs, self._horizon()),
                            omit_hint=(
                                " You may also omit evidence_refs entirely: the runtime then "
                                f"cites this candidate's own bound execution "
                                f"({candidate.last_execution_ref})."
                                if candidate.last_execution_ref else ""
                            ),
                        )
                    ),
                }
            refs = verified_refs
        if requires_execution_evidence:
            if not candidate.last_execution_ref:
                return {
                    "status": "failed",
                    "failure_category": "candidate_not_executed",
                    "summary": "verified/rejected resolution requires the bound action to run first",
                }
            if candidate.last_execution_ref not in refs:
                return {
                    "status": "failed",
                    "failure_category": "wrong_execution_evidence",
                    "summary": (
                        "resolution evidence must include the candidate's latest bound execution "
                        f"{candidate.last_execution_ref}"
                    ),
                }
        if not self.queue.resolve(candidate_id, normalized, resolution=resolution):
            return {
                "status": "failed",
                "failure_category": "unknown_candidate",
                "summary": f"cannot resolve candidate {candidate_id}",
            }
        result = {
            "status": "ok",
            "summary": (
                f"abandoned verification candidate {candidate_id}"
                if action == "abandon"
                else f"resolved verification candidate {candidate_id} as {normalized}"
            ),
            "evidence_refs": list(refs),
            "verification_result": {
                "id": candidate_id,
                "status": normalized,
                "summary": resolution,
            },
        }
        # 客观状态回报通道。放在这里是因为此处是全框架校验最严的位置：上面已经
        # 确认候选真的执行过（last_execution_ref 存在）、证据命中那次执行、且
        # evidence_verifier 认可它指向真实的成功观测。脱离这些检查的自报数值
        # 无法锚定，所以 abandon（不要求执行）一律不接受。
        #
        # 信任分层不变：verification 不是 trusted_observer，因此这些值只能推进
        # criteria 与进度，永远不能替环境宣布终局。
        if requires_execution_evidence:
            reported = _flat_state(observed_state)
            if reported:
                result["state"] = reported
                result["progress"] = self._state_progress(reported)
                result["confidence"] = 1.0
        return result


__all__ = ["VerificationTool"]
