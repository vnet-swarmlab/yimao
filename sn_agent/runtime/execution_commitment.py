"""Bound exploration for explicit execute-to-completion tasks.

This module is intentionally domain-neutral.  It never decides which action is
correct and never interprets environment fields.  It only requires the model to
turn exploration into a concrete, tool-bound verification after a finite number
of iterations without adapter-reported objective evidence.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from sn_agent.runtime.observation import ObservationEnvelope
from sn_agent.runtime.verification import VerificationQueue

# 同一判据连续读到相同值多少次后，开始质疑测量本身而不只是进展。
_STAGNANT_MEASUREMENT_THRESHOLD = 3
# 会话工具连续返回相同/空输出多少轮后收回续写豁免——等同于进程已死。
_SESSION_STALE_LIMIT = 3
# 同一次只读探查重复读回同一结果多少次后失去豁免——「读来读去都是同一份」。
_READONLY_STALE_LIMIT = 4
# 无证据轮数达到阈值的多少倍后，判定「本环境当前不产生结构化证据」。
# 用无证据轮数而不是「全程零证据」或累计拒发数，两者都被实证证伪：
#  · 「全程零证据」——第 1 步的 baseline progress=0.0 就永久关死了退化通道；
#  · 「累计拒发数」——豁免吸收了大部分调用，门禁武装 58 轮却只拒发 6 次。
# 无证据轮数直接度量要判断的那件事，且普通编码任务每次成功编辑都会把它清零。
_UNMEASURED_EVIDENCE_FREE_FACTOR = 4
# 无度量模式下，同一动作产出同一结果多少次后拒发。
_REPEAT_LIMIT = 3


def _fingerprint(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _text_of(result: Any) -> str:
    if isinstance(result, str):
        return result.strip()
    return json.dumps(result, ensure_ascii=False, default=str, sort_keys=True)


class ExecutionCommitmentGate:
    """Require a bound verification after a bounded evidence-free search."""

    def __init__(
        self,
        threshold: int = 6,
        failure_budget: int = 6,
        recovery_budget: int = 4,
        max_rejections: int = 8,
        *,
        pending_criteria: Any | None = None,
        session_tools: Any | None = None,
        readonly_tools: Any | None = None,
    ) -> None:
        # 未满足判据的快照来源（可调用，返回 criterion dict 列表）。门禁不解释
        # 这些键的含义，只把它们原样附到拒发消息里：模型卡住时唯一会认真读的
        # 就是这条消息，而「该报哪个键」的信息此前只静静躺在 GOAL CONTEXT 里。
        self._pending_criteria = pending_criteria
        # 自声明为交互会话的工具名（可调用，每次现取：define_tool 可在 run 中途
        # 注册会话工具）。豁免不是免检——见 _session_stall。
        self._session_tools = session_tools
        # 每个会话工具连续返回相同/空输出的轮数。会话不再推进等同于进程死掉，
        # 达到上限即收回豁免，防止「一直调同一个会话工具」洗掉无界探索。
        self._session_stall: dict[str, int] = {}
        # 自声明只读的工具名（可调用）。武装后仍放行只读探查：实证一次 885 步的
        # run 里 242 次拒发有 234 次拦的是 read_file/list_dir/glob——那是模型被
        # 拦住后仅剩的诊断手段，拦掉它并没有改变行为，只是把步数烧光。
        self._readonly_tools = readonly_tools
        # 「同一动作→同一结果」的重复次数：无度量模式下唯一的拒发依据。
        self._action_repeats: dict[str, int] = {}
        self._seen_action_pairs: set[str] = set()
        # 只读探查按目标资源记账（见 _readonly_target）。
        self._readonly_repeats: dict[str, int] = {}
        # 本 run 自己写出来的文件（见 observe_process_results）。
        self._authored_paths: set[str] = set()
        self.threshold = max(1, int(threshold))
        self.failure_budget = max(1, int(failure_budget))
        self.iterations_without_evidence = 0
        self.failed_commitments = 0
        # 防死锁上限。``failed_commitments`` 只在 matched=True 时累加，也就是说
        # 「绑定动作永远匹配不上」这个最严重的失败模式计数为零——失败预算耗不尽，
        # 那条写明脱困指令（report_terminal）的提示永远不出现。实证：一次 run 里
        # 注册后尝试 exec 29 次、0 次匹配、candidate.attempts 始终为 0，五条出路
        # 全部封死。硬门禁的解除计数器必须**独立于被阻断方是否成功推进**。
        self._max_rejections = max(1, int(max_rejections))
        self._rejections = 0
        self._best_progress: float | None = None
        self._seen_states: set[str] = set()
        self._seen_evidence: set[str] = set()
        self._seen_artifacts: set[str] = set()
        self._recovery_budget_size = max(1, int(recovery_budget))
        self._recovery_budget = 0
        self._seen_execution_outputs: set[str] = set()
        # ``exec`` may legitimately yield a live subprocess before it can emit
        # objective evidence.  Polling/writing that exact process is lifecycle
        # continuation, not a fresh exploratory action.
        self._active_process_ids: set[str] = set()

    @property
    def armed(self) -> bool:
        return self.iterations_without_evidence >= self.threshold

    def observe(self, envelopes: list[ObservationEnvelope]) -> bool:
        """Return whether this iteration produced new objective evidence."""

        gained = False
        positive_gain = False
        for envelope in envelopes:
            if envelope.state is not None:
                state_id = _fingerprint(envelope.state)
                if state_id not in self._seen_states:
                    self._seen_states.add(state_id)
                    gained = True
                    positive_gain = True
            if envelope.delta:
                gained = True
                positive_gain = True
            if envelope.progress is not None and (
                self._best_progress is None or envelope.progress > self._best_progress
            ):
                self._best_progress = envelope.progress
                gained = True
                positive_gain = True
            refs = set(envelope.evidence_refs)
            if refs - self._seen_evidence:
                self._seen_evidence.update(refs)
                gained = True
            artifacts = set(envelope.artifact_refs)
            if artifacts - self._seen_artifacts:
                self._seen_artifacts.update(artifacts)
                gained = True
                positive_gain = True
            if envelope.terminal_kind is not None:
                gained = True
                positive_gain = envelope.terminal_kind == "success"

        if gained:
            self.iterations_without_evidence = 0
        if positive_gain:
            self.failed_commitments = 0
            self._recovery_budget = 0
        else:
            self.iterations_without_evidence += 1
        return gained

    @staticmethod
    def _is_verification_control(call: Any) -> bool:
        # Every verification call is control-plane traffic.  The tool schema
        # remains the authority on valid actions.  If the model spells an
        # action incorrectly, letting the call reach validation produces the
        # actionable enum error; treating it as unbound exploration hides the
        # real error behind another commitment warning and can deadlock the
        # pending candidate.
        return str(getattr(call, "name", "")) == "verification"

    def record_commitment_result(self, *, matched: bool, failed: bool) -> None:
        if matched and failed:
            self.failed_commitments += 1
            # A bound action can fail for a recoverable reason (for example,
            # edit_file reports that old_text no longer matches the file).
            # record_execution() rejects that candidate; without a bounded
            # lease the still-armed gate then blocks the read needed to repair
            # the stale edit, creating a closed loop.
            #
            # This does not reset the evidence counter. Repeated failures still
            # consume the commitment failure budget and cannot launder broad
            # exploration indefinitely.
            self._recovery_budget = max(
                self._recovery_budget,
                self._recovery_budget_size,
            )
        if matched:
            # 绑定动作真的跑起来了：拒绝streak 清零，重新给满额度。
            self._rejections = 0

    def observe_process_results(self, tool_calls: list[Any], results: list[Any]) -> None:
        """Track subprocess handles and grant a bounded diagnose/repair lease.

        A finished execution transcript is not objective progress, but it can be
        the first concrete evidence of *why* an attempt failed.  Without a small
        lease, the evidence-free threshold can arm on that exact turn and block
        the read/edit/retry operations needed to recover.
        """

        def grant_recovery(
            name: str, output: str, *, restart_exploration_budget: bool = False,
        ) -> None:
            output = output.strip()
            if not output or output == "(no new output)":
                return
            # Process ids are random per attempt; the semantic output must
            # change before another lease can be minted.
            output_id = _fingerprint({"tool": name, "output": output})
            if output_id in self._seen_execution_outputs:
                return
            self._seen_execution_outputs.add(output_id)
            # A durable edit or *active long-process* transcript is real
            # information gain even when it is not yet objective completion.
            # Arbitrary synchronous commands do not reset the budget: otherwise
            # ``echo probe-N`` can launder exploration forever.
            if restart_exploration_budget:
                self.iterations_without_evidence = 0
            self._recovery_budget = max(
                self._recovery_budget,
                self._recovery_budget_size,
            )

        session_tools = self._declared_session_tools()
        readonly_tools = self._declared_readonly_tools()
        for call, result in zip(tool_calls, results):
            name = str(getattr(call, "name", ""))
            # 「同一动作 → 同一结果」的连续次数。无度量模式下这是唯一的拒发
            # 依据，因此对所有工具都记，不限于只读/会话这两类。
            pair_id = _fingerprint({
                "action": self._action_id(call),
                "result": _text_of(result),
            })
            action_id = self._action_id(call)
            if pair_id in self._seen_action_pairs:
                self._action_repeats[action_id] = (
                    self._action_repeats.get(action_id, 0) + 1
                )
            else:
                self._seen_action_pairs.add(pair_id)
                self._action_repeats[action_id] = 0
            if name in readonly_tools:
                # 只读结果不参与修复租约。按目标资源判新鲜度：读回已经见过的
                # 内容（含「文件未变」桩）就累计，读到新内容才清零。
                target = self._readonly_target(call)
                content_id = _fingerprint({"readonly": _text_of(result)})
                if content_id in self._seen_execution_outputs:
                    self._readonly_repeats[target] = (
                        self._readonly_repeats.get(target, 0) + 1
                    )
                else:
                    self._seen_execution_outputs.add(content_id)
                    self._readonly_repeats[target] = 0
                continue
            if name in session_tools:
                # 自声明的交互会话与活进程同权：新输出算信息增益并重置探索预算，
                # 重复/空输出不算，并累计停滞——连续 _SESSION_STALE_LIMIT 轮不变
                # 就收回续写豁免。反停滞性质因此保留：一条指令反复发、服务器回同
                # 一句，仍会武装门禁。
                output = (
                    result if isinstance(result, str)
                    else json.dumps(result, ensure_ascii=False, default=str)
                ).strip()
                fresh = bool(output) and output != "(no new output)" and _fingerprint(
                    {"tool": name, "output": output}
                ) not in self._seen_execution_outputs
                if fresh:
                    self._session_stall[name] = 0
                    grant_recovery(name, output, restart_exploration_budget=True)
                else:
                    self._session_stall[name] = self._session_stall.get(name, 0) + 1
                continue
            if name in {"edit_file", "write_file", "notebook_edit"}:
                # 记下本 run 自己写出来的文件。反复跑「自己刚写的脚本」和反复跑
                # 「项目既有的测试」是两回事：前者是在用可能有病的仪器做诊断，
                # 后者是在查一个可信判据。只有前者该被提示换观察层。
                authored = str(
                    (getattr(call, "arguments", None) or {}).get("path") or ""
                ).strip()
                if isinstance(result, str) and not result.lower().startswith("error"):
                    if authored:
                        self._authored_paths.add(authored)
                    grant_recovery(name, result, restart_exploration_budget=True)
                elif isinstance(result, dict) and str(result.get("status", "")).lower() not in {
                    "error", "failed", "rejected", "blocked",
                }:
                    grant_recovery(
                        name,
                        json.dumps(result, ensure_ascii=False, default=str),
                        restart_exploration_budget=True,
                    )
                continue
            if name not in {"exec", "write_stdin"}:
                continue
            if isinstance(result, str):
                # Synchronous exec returns its transcript as text rather than
                # a process lifecycle dictionary. It can reveal the same kind
                # of actionable build/runtime failure.
                if name == "exec":
                    grant_recovery(name, result)
                continue
            if not isinstance(result, dict):
                continue
            process_id = str(result.get("process_id") or "").strip()
            if not process_id:
                continue
            status = str(result.get("status") or "").strip().lower()
            if status in {"running", "pending", "active", "in_progress"}:
                self._active_process_ids.add(process_id)
                grant_recovery(
                    name,
                    str(result.get("output") or ""),
                    restart_exploration_budget=True,
                )
            elif status in {"exited", "completed", "failed", "error", "cancelled"}:
                self._active_process_ids.discard(process_id)
                output = str(result.get("output") or "").strip()
                grant_recovery(name, output)

    def _declared_session_tools(self) -> set[str]:
        return self._declared(self._session_tools)

    def _declared_readonly_tools(self) -> set[str]:
        return self._declared(self._readonly_tools)

    @staticmethod
    def _declared(source: Any) -> set[str]:
        if source is None:
            return set()
        try:
            return {str(name) for name in source()}
        except Exception:  # noqa: BLE001 - 声明来源不可用时退回无豁免
            return set()

    @property
    def unmeasured(self) -> bool:
        """本环境当前是否不产生结构化证据。

        承诺纪律（register→绑定→resolve）的前提是「证据可得」——resolve 得有
        东西可挂。环境只回文本时这个前提不成立，门禁于是永久武装：实证一次
        885 步的 run 里拦了 242 次，其中 50%% 的动作在 3 步内被原样重来，
        可归因于拦截的证据产出只有 1 次。纪律退化成了税。

        判据只用门禁自己的状态，不猜环境：无证据轮数已远超阈值。任何一次真实
        增益（结构化观测、成功编辑、活进程新输出）都会把计数清零并立刻退出该模式。
        """
        return self.iterations_without_evidence >= (
            self.threshold * _UNMEASURED_EVIDENCE_FREE_FACTOR
        )

    @staticmethod
    def _readonly_target(call: Any) -> str:
        """只读探查的身份取**目标资源**，而不是完整参数。

        按完整参数记账会被参数微调绕开：实测一次 run 里同一个
        mud_register_probe.py 被读 109 次，拆成 37 种 offset/limit 组合，
        每种都是一个全新计数器，于是谁也到不了上限。这与族签名被 cd 前缀
        塌陷、命令加 --retryN 绕过冻结是同一个病：身份比行为更细就能被绕开。

        翻页读大文件不受影响——那产出的是新内容，由结果指纹负责放行。
        """
        arguments = getattr(call, "arguments", None)
        arguments = arguments if isinstance(arguments, dict) else {}
        target = (
            arguments.get("path") or arguments.get("pattern")
            or arguments.get("resource_id") or arguments.get("url") or ""
        )
        return f"{getattr(call, 'name', '')}:{target}"

    def _authored_target(self, call: Any) -> str | None:
        """这次 exec 是否在运行本 run 自己写出来的文件；是则返回该文件名。"""
        if str(getattr(call, "name", "")) != "exec":
            return None
        arguments = getattr(call, "arguments", None)
        command = str(
            (arguments if isinstance(arguments, dict) else {}).get("command") or ""
        )
        for path in self._authored_paths:
            name = path.rsplit("/", 1)[-1]
            if name and name in command:
                return name
        return None

    def _action_id(self, call: Any) -> str:
        arguments = getattr(call, "arguments", None)
        return _fingerprint({
            "tool": str(getattr(call, "name", "")),
            "arguments": arguments if isinstance(arguments, dict) else {},
        })

    def _is_readonly_probe(self, call: Any) -> bool:
        """只读探查是否仍在产出新内容（产出新内容才豁免）。"""
        if str(getattr(call, "name", "")) not in self._declared_readonly_tools():
            return False
        # 按**具体这次读取**计数，而不是一个全局连续计数器。实测：模型的重读
        # 是交错的（读 A 旧 → 读 B 新 → 读 A 旧），最长连续段只有 1，全局连续
        # 计数被每一次新鲜读取清零，永远到不了上限——同一份文件仍被读了 31 次。
        return self._readonly_repeats.get(
            self._readonly_target(call), 0
        ) < _READONLY_STALE_LIMIT

    def _is_process_continuation(self, call: Any) -> bool:
        name = str(getattr(call, "name", ""))
        if name in self._declared_session_tools():
            # 与活进程同一条边界：会话还在产出新内容才算续写。
            return self._session_stall.get(name, 0) < _SESSION_STALE_LIMIT
        if name != "write_stdin":
            return False
        arguments = getattr(call, "arguments", None)
        if not isinstance(arguments, dict):
            return False
        return str(arguments.get("process_id") or "").strip() in self._active_process_ids

    def rejection_reasons(
        self,
        tool_calls: list[Any],
        queue: VerificationQueue | None,
    ) -> list[str | None]:
        """Return a per-call decision so lifecycle calls can survive mixed batches."""

        if not self.armed or queue is None:
            return [None] * len(tool_calls)
        return [self._reject_call(call, queue) for call in tool_calls]

    def advisory_reasons(
        self,
        tool_calls: list[Any],
        queue: VerificationQueue | None,
    ) -> list[str]:
        """只提醒、不拦截的理由。调用照常执行，消息随后注入。

        「你还没绑定」这类要求以前是硬拦，实测收益接近零（242 次拦截换来 1 次
        可归因的证据），却把模型仅剩的诊断步数烧光。降级成提醒后纪律仍在表达，
        只是不再没收行动能力；真正证明无效的动作（同一动作同一结果 N 次、
        反复跑自己写的脚本）仍然硬拦。
        """
        if not self.armed or queue is None:
            return []
        seen: list[str] = []
        for call in tool_calls:
            reason = self._reject_call(call, queue, advisory=True)
            if reason and reason not in seen:
                seen.append(reason)
        return seen

    def _bounded_rejection(self, message: str) -> str | None:
        """Apply the common liveness budget to every commitment rejection."""

        if self._rejections >= self._max_rejections:
            self._rejections = 0
            self.iterations_without_evidence = 0
            return None
        self._rejections += 1
        return message

    def _reject_call(
        self, call: Any, queue: VerificationQueue, *, advisory: bool = False,
    ) -> str | None:
        """``advisory=False`` 返回必须拦下的理由；``True`` 返回只提醒的理由。

        分界不是「拦还是不拦」，是**这条消息有没有一个当场能做的动作**：
        「你还没绑定」没有——实测 242 次拦截里 50% 的动作在 3 步内被原样重来，
        可归因的证据产出只有 1 次，拦下来只是把步数烧光；
        「这个动作已产出同样结果 N 次」有——它指的是一个可判定的具体事实。
        """
        if self._is_process_continuation(call):
            return None
        if str(getattr(call, "name", "")) == "verification":
            arguments = getattr(call, "arguments", None)
            arguments = arguments if isinstance(arguments, dict) else {}
            action = str(arguments.get("action", ""))
            if action == "register":
                if self.failed_commitments >= self.failure_budget and not advisory:
                    return (
                        "Execution commitment failure budget exhausted after "
                        f"{self.failed_commitments} bound actions failed without objective "
                        "progress. Do not register another hypothesis. If the observations "
                        "prove a prerequisite or target is unavailable, use "
                        "verification(action='report_terminal', terminal_outcome='blocked', "
                        "resolution=<verbatim observation excerpt>, evidence_refs=[...])."
                    )
                candidate_id = str(
                    arguments.get("candidate_id") or arguments.get("id") or ""
                ).strip()
                pending = queue.pending()
                different = [
                    item for item in pending if item.candidate_id != candidate_id
                ]
                if different and advisory:
                    active = different[0]
                    return (
                        "Execution commitment already active: candidate "
                        f"{active.candidate_id} must be executed and resolved (or explicitly "
                        "abandoned with a concrete reason) before registering another candidate. "
                        "Candidate stacking is not progress."
                    )
                existing = queue.get(candidate_id) if candidate_id else None
                requested_tool = str(arguments.get("tool_name") or "").strip()
                requested_args = arguments.get("tool_arguments")
                if (
                    not advisory
                    and (not requested_tool or not isinstance(requested_args, dict))
                ):
                    return (
                        "Execution commitment registration requires tool_name and "
                        "tool_arguments as a JSON object, not prose or a JSON-encoded string. "
                        "Example: verification(action='register', claim='poll the live process', "
                        "next_action='poll once', tool_name='write_stdin', "
                        "tool_arguments={'process_id': 'proc-...', 'wait_ms': 3000})."
                    )
                if (
                    not advisory
                    and existing is not None and existing.tool_name
                    and not existing.matches(requested_tool, requested_args)
                ):
                    return (
                        f"Candidate {existing.candidate_id} is already bound to a different "
                        "exact action. Execute or abandon that binding before changing it."
                    )
            if self._is_verification_control(call):
                return None
        # 唯一始终生效的硬拦：同一动作反复产出同一结果。它判定的是既成事实，
        # 不需要结构化证据、也与任何模式无关，是「读来读去都是同一份」「一条指令
        # 反复发、服务器回同一句」这类空转的唯一防线。其余纪律一律降级为提醒。
        repeat_key = (
            self._readonly_target(call)
            if str(getattr(call, "name", "")) in self._declared_readonly_tools()
            else self._action_id(call)
        )
        repeats = max(
            self._action_repeats.get(repeat_key, 0),
            self._readonly_repeats.get(repeat_key, 0),
        )
        if not advisory and repeats >= _REPEAT_LIMIT:
            # 更具体的诊断优先：重复跑的若是自己刚写的脚本，问题多半不在命令，
            # 而在观察层——它的输出经过自己的代码过滤，而过滤器里的故障看起来
            # 恰好就像「什么都没发生」。
            authored = self._authored_target(call)
            if authored:
                return self._bounded_rejection(
                    f"You have re-run {authored} with byte-identical output "
                    f"{_REPEAT_LIMIT + 1} times. You wrote that file in this run, so "
                    "everything you see about the outside world has already passed "
                    "through your own code — and a fault in that code looks exactly like "
                    "'nothing happened'. Re-reading or re-running it cannot tell the two "
                    "apart. Get a view you did not author: start the process with "
                    "exec(yield_time_ms=...) and drive it turn by turn with write_stdin, "
                    "so the runtime records the raw exchange instead of your script's "
                    "summary of it."
                )
            unmeasured_note = (
                " and nothing in this run has reported objective state yet"
                if self.unmeasured else ""
            )
            return self._bounded_rejection(
                "This exact action has produced the exact same result "
                f"{_REPEAT_LIMIT + 1} times in a row{unmeasured_note}. Repeating it "
                "cannot advance the task. Either make the environment emit something "
                "different, or report what you already measured via "
                "verification(action='resolve', observed_state={...})."
            )
        if self._is_readonly_probe(call):
            # 只读探查不改变世界，也不会重置无证据计数器——门禁保持武装并
            # 继续要求绑定任何执行/写入类动作，只是不再没收诊断能力。
            return None
        if self._recovery_budget > 0:
            return None
        arguments = getattr(call, "arguments", None)
        normalized = arguments if isinstance(arguments, dict) else {}
        if queue.matching_pending(str(getattr(call, "name", "")), normalized) is not None:
            return None
        requested_tool = str(getattr(call, "name", ""))
        near_candidate = next(
            (item for item in queue.pending() if item.tool_name == requested_tool),
            None,
        )
        if near_candidate is not None:
            if not advisory:
                return None
            mismatch = near_candidate.mismatch_summary(requested_tool, normalized)
            return self._bounded_rejection(
                "Bound action mismatch for candidate "
                f"{near_candidate.candidate_id}: {mismatch}. Execute required_next_call "
                "exactly, or abandon and register a corrected candidate."
            )
        continuation_hint = ""
        if self._active_process_ids:
            process_ids = ", ".join(sorted(self._active_process_ids))
            continuation_hint = (
                " A live process may be continued without registration by issuing only "
                f"write_stdin for its exact process_id ({process_ids}); unrelated calls in the "
                "same batch remain blocked."
            )
        if not advisory:
            return None
        return self._bounded_rejection(
            "Execution commitment required: the task has used "
            f"{self.iterations_without_evidence} consecutive tool iterations without "
            "new objective state, delta, progress, evidence, artifact, or terminal outcome. "
            "Further unbound exploration is blocked. Use verification(action='register') "
            "to bind one concrete next tool call (tool_name + tool_arguments JSON object) to a "
            "testable claim, then execute that exact action and resolve it from the resulting "
            "step. When you resolve it, pass observed_state={...} with the values you actually "
            "read — that is what clears this gate and fills the completion criteria; resolving "
            "without it leaves the run exactly as evidence-free as before."
            f"{self._pending_criteria_hint()} This is an execution discipline, not a claim that "
            f"any domain-specific action is correct.{continuation_hint}"
        )

    def _pending_criteria_hint(self) -> str:
        """把还没满足的判据键附在拒发消息里，省掉「该报什么」这一步猜测。"""
        if self._pending_criteria is None:
            return ""
        try:
            criteria = self._pending_criteria() or []
        except Exception:  # noqa: BLE001 - 提示是旁路，取不到就不提示
            return ""
        parts: list[str] = []
        stale: list[str] = []
        for item in criteria:
            if not isinstance(item, dict) or item.get("satisfied"):
                continue
            key = str(item.get("key") or "").strip()
            if not key:
                continue
            parts.append(
                f"{key} (needs {item.get('operator', '==')} {item.get('target')!r}, "
                f"last observed {item.get('observed_value')!r})"
            )
            repeats = int(item.get("stagnant_observations") or 0)
            if repeats >= _STAGNANT_MEASUREMENT_THRESHOLD:
                stale.append(
                    f"{key} has read {item.get('observed_value')!r} on "
                    f"{repeats + 1} consecutive measurements"
                )
            if len(parts) >= 6:
                break
        if not parts:
            return ""
        hint = (
            " Still unmeasured or unmet — report these exact keys in observed_state: "
            + "; ".join(parts)
            + "."
        )
        if stale:
            # 一个死掉的测量管道和一个「确实还没涨」的指标，上报出来一模一样。
            # 运行时无法替模型分辨，但可以逼它先去证伪前者——实证：一次 16 小时的
            # run 里角色卡在分页器中、每条指令都是空操作，而指标被如实上报了十几次
            # 同一个值，全程无人察觉。
            hint += (
                " Measurement liveness check — " + "; ".join(stale) + ". "
                "An unchanged reading and a dead measurement path look identical from here. "
                "Before reporting this key again, prove your actions actually take effect: "
                "issue one command whose response must differ if it ran, and inspect the raw "
                "response rather than your parsed value."
            )
        return hint

    def record_recovery_actions(
        self,
        tool_calls: list[Any],
        rejection_reasons: list[str | None],
        queue: VerificationQueue | None,
    ) -> None:
        """Consume the bounded repair lease only for unbound calls that ran."""

        if not self.armed or self._recovery_budget <= 0 or queue is None:
            return
        for call, rejection in zip(tool_calls, rejection_reasons):
            if rejection is not None or self._is_process_continuation(call):
                continue
            if self._is_verification_control(call):
                continue
            arguments = getattr(call, "arguments", None)
            normalized = arguments if isinstance(arguments, dict) else {}
            if queue.matching_pending(str(getattr(call, "name", "")), normalized):
                continue
            self._recovery_budget = max(0, self._recovery_budget - 1)

    def reject_reason(
        self,
        tool_calls: list[Any],
        queue: VerificationQueue | None,
        *,
        advisory: bool = False,
    ) -> str | None:
        """Reject uncommitted exploration once the evidence budget is spent.

        Registration/resolution calls remain available.  A real action is
        allowed only when it matches a pending candidate's adapter-neutral tool
        binding.  This prevents changing filenames, command text, or tool
        categories from laundering investigation as progress.
        """

        if advisory:
            return next(iter(self.advisory_reasons(tool_calls, queue)), None)
        return next(
            (reason for reason in self.rejection_reasons(tool_calls, queue) if reason),
            None,
        )

    def is_bound_execution(
        self,
        tool_calls: list[Any],
        queue: VerificationQueue | None,
    ) -> bool:
        """Whether every non-control call is an armed, exact commitment.

        A bound execution may legitimately use the same coarse tool family as
        an earlier failed probe.  Its exact candidate binding is a stronger
        constraint than the strategy gate's family-level classification.
        """

        if not self.armed or queue is None:
            return False
        real_calls = [call for call in tool_calls if not self._is_verification_control(call)]
        if not real_calls:
            return False
        if self._recovery_budget > 0:
            return True
        return all(
            self._is_process_continuation(call)
            or queue.matching_pending(
                str(getattr(call, "name", "")),
                getattr(call, "arguments", None)
                if isinstance(getattr(call, "arguments", None), dict) else {},
            ) is not None
            for call in real_calls
        )


__all__ = ["ExecutionCommitmentGate"]
