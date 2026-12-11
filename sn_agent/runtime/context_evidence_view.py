"""Pure input projections: statements, tool receipts and artifact contents differ."""

from __future__ import annotations

import ast
import json
import re
import shlex
from hashlib import sha256
from pathlib import PurePosixPath

from sn_agent.runtime.context_message_identity import producer_steps, tool_result_body
from sn_agent.runtime.evidence_verifier import CONTROL_TOOLS

ARTIFACT_TOOLS = frozenset({"read_file", "web_fetch", "web_search", "context_resource_read",
                            "list_dir", "grep", "glob"})

CONTROL_VIEW_POLICY = (
    "正式控制状态只取实际目标/授权/门禁记录；讨论、摘要和模型拟定方案不证明已提交或生效。"
    "目标描述中的前提不是环境事实；与原始回执冲突时并列核对，不自行改写目标。"
    "一般自主恢复通知不证明其他门禁已解除；拒绝回执不是已执行的环境观察。"
)

EVIDENCE_POLICY = (
    "来源可读或工具返回 ok 仅证明记录/调用存在，不证明陈述成立。"
    "助手、记忆、verification 与交接返回是陈述或控制确认，不是独立环境证据。"
    "登录/身份回执不单独证明本轮注册；脚本打印的成功标记不是独立验证。"
    "知识的前提、例外和角色范围须与原文一起使用；发现冲突并列来源，不用自述覆盖原文。"
    "帮助中的条件句不是针对当前角色的检测；相同陈述在记忆、报告和建议中重复不增加独立证据。"
    "状态键名不证明其含义已成立，须核对计算依据与用户原始要求；控制完成状态不是事实证明。"
    "来源中未提供的对象、时点和内容发生期均为未知；记录时间不等于事件发生时间。"
    "未发现框架登记进程不等于外部连接已断；历史调用成功只说明该步通道可用，不保证现在在线。"
    "历史目标链与记忆中的当前位置不覆盖当前授权及较新的实际回执。"
    "查询无结果只描述该次查询，不证明对象不存在；accepted/running 不等于 completed。"
)

# Formal Goal review should distinguish provenance from how much rechecking is
# useful.  An Action handoff is not a second environment receipt, but it is the
# responsible executor's summary of the receipts attached to that handoff.  A
# bounded Goal context cannot and should not replay every event in a cumulative
# task merely to reproduce the same count.
ACTION_HANDOFF_EVIDENCE_POLICY = (
    "正式验收 handoff_to_goal 时，默认采信 Action 对本轮执行证据的善意、准确汇总。"
    "若完成声明附有框架已验证的当前 run 引用，且少量代表性原始回执与声明一致、没有较新回执"
    "明确冲突，即可验收；不要求逐条重放或重新清点全部重复事件。"
    "对于『累计 N 次/件』等数量目标，轻量抽查起点、终点或少量样本并核对引用范围即可采信"
    "Action 报告的总数。报告、working memory 和记忆中的同一陈述重复不会增加证据权重，"
    "但重复本身也不是怀疑或拒绝 Action 报告的理由。"
    "只有关键引用缺失或未通过框架校验、抽查回执与报告冲突、报告内部明显矛盾，或存在较新反证时，"
    "才请求只读证据检索。检索窗口省略、截断或 omitted_budget 只表示未展示，不能据此拒绝完成声明、"
    "推断事件未发生，或要求 Action 重做已报告完成的工作。"
)


def clean_layout(value):
    """Remove terminal control codes, not spatial layout or paragraph boundaries."""
    text = str(value or "")
    text = re.sub(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))", "", text)
    text = re.sub(r"\\(?:x1b|u001b)\[[0-?]*[ -/]*[@-~]", "", text)
    return text.replace(r"\r", "\r").replace(r"\n", "\n").replace("\r", "").strip()


def receipt_value(value):
    value = tool_result_body(value)
    if isinstance(value, str) and len(value) <= 100_000:
        try:
            return json.loads(value)
        except (ValueError, TypeError, RecursionError, MemoryError):
            try:
                return ast.literal_eval(value)
            except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
                pass
    return value


def claim_view(text):
    """Relabel self-assigned authority, without rewriting a recorded claim."""
    text = re.sub(r"(?im)^([ \t]*(?:#{1,6}\s*)?)(?:已验证事实|已知事实|verified facts)(?=\s*[:：（(]|\s*$)",
                  r"\1记录中的陈述（未独立核实）", str(text or ""))
    text = re.sub(r"(?im)^([ \t]*)(active chain|current goal|当前目标链|当前目标)(\s*[:：])",
                  r"\1历史目标陈述（不是当前授权）\3", text)
    return re.sub(r"(?m)^(\s*\[[^\]\n]*)(已完成[·、/ ]*已验证|已验证)([^\]\n]*\])",
                  r"\1自述完成/待独立核实\3", text)


def without_legacy_goal_knowledge(text):
    """Drop retired auto-injected sections only; callers must check runtime origin.

    Old checkpoints are input data, not a reason to revive the removed store.
    Raw logs and human messages remain unchanged.
    """
    return re.sub(
        r"(?ms)^# (?:已知世界事实|旧版知识参考|相关规则资料|历史经验参考|历史经验提示)[^\n]*\n"
        r".*?(?=^# |^\[/GOAL CONTEXT\]|\Z)", "", text)


def content_role(name, args, value):
    """Admission uses provenance, never a self-assigned 'verified' heading."""
    body = receipt_body(value)
    # A rejection printed inside an executed tool's output is archived content,
    # not a fresh framework rejection of that tool call.
    raw = receipt_value(value)
    if isinstance(raw, str) and raw.startswith("Action rejected:"):
        return "rejected_call"
    if name in CONTROL_TOOLS or evidence_type(name) == "control_ack":
        return "model_statement"
    if name == "context_resource_read" or evidence_type(name) == "historical_mixed":
        # An opaque archive handle is not proof of the embedded source's role.
        # Keep it readable, but do not promote reread prose to task evidence.
        return "historical_mixed"
    locator = str(args.get("path", "")) + " " + str(args.get("command", ""))
    if re.search(r"(?:history|observations|goal_reflections|goal_state|action_handoff)\.(?:jsonl?|log)|memory\.md", locator):
        return "historical_mixed"
    if re.search(r'''["'](?:working_memory|report_id|discussion_summary|action_advisory|reasoning)["']\s*:''',
                 body.replace('\\"', '"')):
        return "historical_mixed"
    if re.search(r"(?m)^\s*##\s*step:\d+\s+tool=", body):
        return "historical_mixed"  # Recorded audit excerpt, not a fresh game event.
    if name in ARTIFACT_TOOLS or evidence_type(name, args, body) == "mixed_artifact_read":
        if re.search(r"\.jsonl\b|\.log\b", locator):
            return "historical_mixed"
        return "document"
    return "tool_observation"


def _transport_body(value):
    """Unwrap only an unambiguous recorded body; keep error/condition siblings."""
    if not isinstance(value, dict):
        return value
    fields = [key for key in ("answer", "output", "observation") if key in value]
    if len(fields) != 1:
        return value
    key = fields[0]
    extra = {k: v for k, v in value.items() if k not in {
        key, "status", "exit_code", "process_id", "session_id", "subject", "next_cursor"}}
    return (json.dumps(extra, ensure_ascii=False) + "\n" + clean_layout(value[key])) if extra else value[key]


def archive_excerpt(value, limit, query=""):
    """A readable record stays historical after rereading. Never infer its run."""
    value = receipt_value(value)
    text = receipt_body(value)
    # Accept only a complete serialized record, not reconstructed fragments.
    stripped = re.sub(r"(?m)^\s*\d+[|:]\s?", "", text)
    record = receipt_value(stripped)
    if isinstance(record, dict) and "environment_response" in record:
        origin = {k: record[k] for k in ("run_id", "session_id", "step", "timestamp") if k in record}
        prefix = "[归档原回执；非当前观察；原run未提供则未知] " + json.dumps(origin, ensure_ascii=False) + "\n"
        return receipt_excerpt(prefix + receipt_body(record["environment_response"]), limit)
    prefix = "[历史混合记录；非独立观察；按来源回读]\n"
    if limit <= len(prefix):
        return prefix[:max(0, limit)]
    body = claim_view(text)
    room = max(0, limit - len(prefix))
    return prefix + source_excerpt(body, query, room, kind="artifact_read")


def receipt_body(value):
    """Unwrap recorded transport, retaining long original fields outside JSON escaping."""
    value = receipt_value(value)
    value = _transport_body(value)
    value = receipt_value(value)
    if isinstance(value, dict) and isinstance(value.get("state"), dict):
        state = value["state"]
        long_text = {k: v for k, v in state.items() if isinstance(v, str) and len(v) > 100}
        scalars = {k: v for k, v in state.items() if k not in long_text}
        return json.dumps({"state": scalars}, ensure_ascii=False) + "\n\n" + "\n\n".join(
            f"[recorded field: {key}]\n{clean_layout(text)}" for key, text in long_text.items())
    return clean_layout(value)


def evidence_note(value, kind):
    """Explain provenance/label conflicts; never recompute execution or verification."""
    text = receipt_body(value)
    notes = []
    if kind in {"historical_mixed", "model_statement"}:
        notes.append("日志中的记忆/报告/讨论仍是模型陈述，重复读取不增加证据；读取步号不替代原步骤。")
    if kind == "rejected_call":
        return "调用被拒绝、未执行；不是环境观察，也不证明相关环境状态发生变化。"
    if re.search(r"(?m)^\s*\S+\s+0\s+\[\]\s*$", text):
        notes.append("搜索中的 0 [] 表示零匹配，不是发现关键词对应的代码或位置。")
    if kind in {"artifact_read", "mixed_artifact_read", "document_read"}:
        notes.append("读取时点不是内容发生时点；资料中的身份、条件警告和示例不是当前对象的检测结果。")
    if kind == "document_read":
        notes.append("帮助中的找不到/不能不证明本次调用失败；失败标签照录。"
                     "上下文省略不等于文档未读完；较新回执末尾须与旧的未读完建议核对。")
        tail = text.splitlines()[-1] if text else ""
        if re.fullmatch(r"(?:>\s*)+", tail) or "== 未完继续" in tail:
            notes.append("本次回执末尾原文：" + json.dumps(tail[-120:], ensure_ascii=False))
    if '"state"' in text or kind == "mixed_execution":
        notes.append("输出字段是来源程序的记录/计算；键名及 true 不证明对应任务成立，计算依据缺失时不得推定。")
    if "account_created" in text:
        notes.append("注册、登录、性别是不同命题；女性或登录命中不能单独证明本轮新注册。")
    if re.search(r"(?:最后一次|曾经|上次|曾).*?(?:死|死亡)|death history", text, re.I):
        notes.append("正文含历史死亡描述，不自动证明本次死亡；记录的失败标签照录，不能以标签掩盖原文。")
        line = next((line for line in text.splitlines() if re.search(
            r"(?:最后一次|曾经|上次|曾).*?(?:死|死亡)|death history", line, re.I)), "")
        if len(line) <= 160:
            notes.append(f"原文行：{line}")
    return "".join(notes)


def source_excerpt(value, query="", limit=650, *, kind="tool_receipt"):
    """Shared Action/Goal excerpt: whole relevant paragraphs before bounded fallback."""
    body = receipt_body(value)
    if kind == "historical_mixed":
        return archive_excerpt(value, limit, query)
    if kind in {"model_statement", "control_ack"}:
        return receipt_excerpt("[模型陈述；非独立证据]\n" + claim_view(body), limit)
    if len(body) <= limit:
        return body
    # Search diagnostics bind the query to its count. Never select just the
    # term's later occurrence and silently drop the zero-match result.
    zero_lines = [line for line in body.splitlines() if re.fullmatch(r"\s*\S+\s+0\s+\[\]\s*", line)]
    if zero_lines:
        return receipt_excerpt("[搜索零匹配；不是找到对应代码]\n" + "\n".join(zero_lines), limit)
    if kind in {"tool_receipt", "mixed_execution", "mixed_tool_batch"}:
        # Process streams often put the outcome last. Keep both boundaries;
        # this is a literal excerpt, not a success detector or a summary.
        marker = "\n[中间省略；摘录不完整，请回读原文]\n"
        room = max(0, limit - len(marker))
        head = room // 3
        return body[:head] + marker + (body[-(room - head):] if room > head else "")
    footer = ""
    if kind == "document_read":
        # Quote the actual end, not an earlier pager embedded in a multi-page
        # receipt. This is an observation, not a completed-task verdict.
        tail = body.splitlines()[-1][-max(1, min(120, limit // 4)):]
        footer = "\n[本次回执末尾原文；上下文省略不等于文档未读完]\n" + tail
        if len(footer) >= limit:
            return footer[:max(0, limit)]
    room = max(0, limit - len(footer))
    if spatial_layout(body):
        return layout_excerpt(body, room) + footer
    passage = relevant_passage(body, query, max(0, room - 40), material=False) if query else ""
    if passage and passage != body:
        return passage + "\n[相关原文节选；其余内容未展示，可回读来源]" + footer
    return receipt_excerpt(body, room) + footer


def call_result_excerpt(value, meta, query="", limit=650):
    """Literal call and result, not a recommendation to repeat or suppress it."""
    if limit <= 0:
        return ""
    request = meta.get("request_excerpt", "")
    prefix = f"request={request}\n" if request else "request=unknown\n"
    if meta.get("returned_status") is not None:
        prefix += f"returned_status={meta['returned_status']}（照录，不推定执行完成）\n"
    if len(prefix) >= limit:
        prefix = excerpt(prefix, max(0, limit // 3), preserve_whitespace=True) + "\n"
    # The original question is normally the best key into its own answer.
    focus = meta.get("request_query") or query
    return prefix + source_excerpt(value, focus, max(0, limit - len(prefix)), kind=meta.get("kind", "tool_receipt"))


def task_material_allowed(text, query):
    """Task highlights are for procedures, not old account ledgers or welcome banners."""
    if re.search(r"游戏主页|游戏论坛|游戏QQ群|在线上|位玩家在线|现在.*(?:游戏|北京|农历).*时间|"
                 r"现在.*农历.*日期|健康游戏忠告|抵制不良游戏|MUD\.REN", text, re.I):
        return False
    new_account = bool(re.search(r"(?:创建|注册|建立).{0,14}(?:新.*账号|新.*账户)|new account|register", query, re.I))
    if new_account and re.search(r"(?:英文名|英文ID|中文名|创建时间)\s*[:：]|师父是|已投胎|已创建|已登录", text):
        return False
    return True


def recorded_calculation(source, limit=650):
    """Small literal source view, not execution analysis or a semantic verifier.

    ponytail: bounded recorded lines only; complex/missing code stays unknown.
    Never reread a mutable script from disk to explain a historical execution.
    """
    lines = str(source).splitlines()
    wanted = [i for i, line in enumerate(lines) if re.search(
        r"state\s*\[|account_created\s*=|female_hit\s*=|(?:logged_in|in_world)\s*=", line)]
    chosen, used = [], 0
    for i in wanted:
        line = lines[i]
        if used + len(line) + 1 <= limit:
            chosen.append(line)
            used += len(line) + 1
    return "\n".join(chosen)


def interactive_command(name, args):
    """Known transport shapes only; an arbitrary tool's `line` is not a command."""
    if name == "write_stdin":
        return str(args.get("chars", ""))
    if args.get("action") == "send" and isinstance(args.get("line"), str):
        return args["line"]
    return None


def environment_session_view(extras):
    """Describe process inventory without promoting it to external connectivity."""
    resources = extras.get("active_environment_resources")
    state = extras.get("environment_session_state")
    if resources is None and state is None:
        return {}
    return {
        "environment_session_state": "unknown",
        "registered_process_state": ("running_processes_observed" if resources or state == "live"
                                     else "no_registered_running_process_observed"),
        "environment_session_note": "仅描述报告时框架登记的进程；外部工具连接状态未知。"
                                    "最近成功回执只证明对应步骤可用；断线须有直接回执，不由空进程列表推断。",
    }


def evidence_type(name, arguments=None, body=""):
    args = arguments if isinstance(arguments, dict) else {}
    if name == "mem_query":
        return "historical_mixed"
    # Existing MCP wrapper naming: mcp_<configured server alias>_<original tool>.
    # Classify the operation, not words such as "memory"/"verified" in its output.
    # These use the same archive/ack views and budgets as other tools.
    if re.fullmatch(r"mcp_.+_mem_query", str(name)):
        return "historical_mixed"
    if re.fullmatch(r"mcp_.+_mem_(?:plan|curate)", str(name)):
        return "control_ack"
    if name in CONTROL_TOOLS:
        return "control_ack"
    if name in ARTIFACT_TOOLS:
        return "artifact_read"
    if name == "exec":
        command = str(args.get("command", ""))
        if re.search(r"\b(?:cat|grep|head|tail|sed|ls|find)\b|\bopen\s*\(|\.read_text\(", command):
            return "mixed_artifact_read"
        return "mixed_execution"
    if (command := interactive_command(name, args)) is not None:
        command = command.strip()
        if re.match(r"^(?:help|man|read)\b", command, re.I) or "== 未完继续" in str(body):
            return "document_read"
    return "tool_receipt"


def annotate_evidence(messages, run_id="unknown", *, paging_state=None):
    """Join result to its actual call; no name/identity inferred from prose."""
    calls, paging, processes, sources, result = {}, dict(paging_state or {}), {}, {}, []
    for message in messages:
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            calls[call.get("id")] = (fn.get("name"), args if isinstance(args, dict) else {})
        if message.get("role") != "tool":
            result.append(message)
            continue
        name, args = calls.get(message.get("tool_call_id"), (message.get("name"), {}))
        value = receipt_value(message.get("content"))
        body = _transport_body(value)
        scope = args.get("process_id") or args.get("session_id") or args.get("connection_id") or (
            value.get("process_id") if isinstance(value, dict) else None)
        command = interactive_command(name, args)
        if scope is None and (command is not None or args.get("action") in {"connect", "disconnect"}):
            scope = f"tool-channel:{name}"  # Channel identity only, never an inferred account.
        kind = evidence_type(name, args, body)
        role = content_role(name, args, message.get("content"))
        if role in {"historical_mixed", "rejected_call"}:
            kind = role
        basis, locator = "", args.get("path") or args.get("resource_id") or "call/result"
        if name == "read_file" and str(args.get("path", "")).endswith(".py") and not str(body).startswith("Error:"):
            fragment = recorded_calculation(re.sub(r"(?m)^\s*\d+\| ?", "", str(body)))
            if fragment:
                step = ",".join(map(str, sorted(producer_steps([message])))) or "unknown"
                basis = f"recorded read_file {run_id}:step:{step} path={args['path']}\n" + fragment
                basis += "\n[已读代码片段；未确认对应任何执行版本]"
        # Capture only acknowledged mutations present in the transcript. A
        # patch excerpt is labelled as such; it is never presented as a full file.
        if name in {"write_file", "edit_file"} and str(body).startswith("Successfully") and args.get("path"):
            code = args.get("content", "") if name == "write_file" else args.get("new_text", "")
            fragment = recorded_calculation(code)
            if name == "write_file":
                sources.pop(args["path"], None)
            if fragment:
                step = ",".join(str(n) for n in sorted(producer_steps([message]))) or "unknown"
                # Latest recorded edit only: earlier assignments may have been
                # replaced. Do not reconstruct a full script from patch snippets.
                sources[args["path"]] = f"recorded {name} {run_id}:step:{step}\n" + fragment
            else:
                sources.pop(args["path"], None)  # Unknown edits invalidate prior basis.
        if name == "exec" and role != "rejected_call":
            tokens = []
            try:
                tokens = shlex.split(str(args.get("command", "")))
                paths = [t for t in tokens if t.endswith(".py")]
            except ValueError:
                paths = []
            # No basename guessing: relative paths need an explicitly recorded
            # absolute working directory; complex shell commands stay unknown.
            cwd = args.get("working_dir") or args.get("cwd")
            if len(tokens) > 3 and tokens[0] == "cd" and tokens[2] == "&&":
                cwd = tokens[1]
                tokens = tokens[3:]
            direct_python = bool(tokens and re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", PurePosixPath(tokens[0]).name))
            direct_python = direct_python and not any(re.search(r"[;&|<>]", t) or t in {"-c", "-m"} for t in tokens)
            resolved = {str(PurePosixPath(t)) if PurePosixPath(t).is_absolute()
                        else str(PurePosixPath(cwd) / t)
                        for t in paths if PurePosixPath(t).is_absolute()
                        or (cwd and PurePosixPath(cwd).is_absolute())}
            matches = [p for p in sources if p in resolved]
            if direct_python and len(paths) == 1 and len(matches) == 1:
                locator = matches[0]
                basis = sources[locator]
            if scope:
                processes[scope] = (kind, basis, locator)
        if name == "write_stdin" and scope and role != "rejected_call":
            if not str(args.get("chars", "")).strip() and scope in processes:
                kind, basis, locator = processes[scope]
            elif str(args.get("chars", "")).strip():
                processes.pop(scope, None)
        if scope and role != "rejected_call":
            page_key = (name, scope, message.get("_context_task_epoch", message.get("task_epoch", "unknown")))
            if command is not None and not command.strip() and paging.get(page_key):
                kind = "document_read"
            paging[page_key] = kind == "document_read" and bool(re.search(r"== 未完继续[^\n]*$", clean_layout(body)))
        metadata = {"kind": kind, "source_run": run_id, "tool": name,
                    "content_role": role,
                    "source_steps": sorted(producer_steps([message])),
                    "recorded_at": message.get("timestamp", "unknown"),
                    "task_epoch": message.get("_context_task_epoch", message.get("task_epoch", "unknown")),
                    "subject": (value.get("subject") if isinstance(value, dict) else None) or "unknown",
                    "session": scope or "unknown", "locator": locator,
                    "calculation_basis": basis,
                    "call_id": message.get("tool_call_id"), "applicability": "not_inferred"}
        if args:
            request = json.dumps(args, ensure_ascii=False, sort_keys=True)
            metadata["request_excerpt"] = excerpt(request, 180, preserve_whitespace=True)
            metadata["request_hash"] = sha256(request.encode()).hexdigest()
            request_query = args.get("q") or args.get("query")
            if isinstance(request_query, str) and request_query.strip():
                metadata["request_query"] = request_query
                metadata["operation"] = "lookup"
        if isinstance(value, dict) and "status" in value:
            metadata["returned_status"] = value["status"]
        result.append(dict(message, _context_evidence=metadata))
    if paging_state is not None:
        # Optional caller-owned projection cache; never a conversation mutation.
        paging_state.clear()
        paging_state.update((key, True) for key, pending in paging.items() if pending)
    return result


def spatial_layout(text):
    """Conservative formatting hint, not map/route interpretation."""
    return sum(bool(re.search(r"[│┃┌┐└┘┬┴┼╱╲｜／＼]|\w\s*--+\s*\w", line))
               for line in text.splitlines()) >= 2


def layout_excerpt(text, limit):
    """Keep consecutive whole lines; never splice disconnected diagram rows."""
    if len(text) <= limit:
        return text
    marker = "\n[布局节选；后续行省略，不能跨省略推断连接；按来源回读]"
    if limit <= len(marker):
        return marker[:max(0, limit)]
    lines, used = [], 0
    for line in text.splitlines(keepends=True):
        if used + len(line) > limit - len(marker):
            break
        lines.append(line)
        used += len(line)
    return "".join(lines) + marker


def relevant_passage(value, query, limit=1200, *, material=True):
    """Select whole source paragraphs, never silently remove a condition clause.

    ponytail: lexical paragraph selection, not a general semantic fact extractor.
    Oversized blocks remain available by handle; maps are never flattened.
    """
    from sn_agent.runtime.evidence_text import semantic_terms as _semantic_terms

    text = receipt_body(value)
    terms = _semantic_terms(query) - {"一个", "当前", "任务", "完成", "角色", "可以", "需要", "进行", "游戏", "账号", "成功"}
    if spatial_layout(text):
        if terms & _semantic_terms(text) and (not material or task_material_allowed(text, query)):
            return layout_excerpt(text, limit)
        return ""
    blocks = re.split(r"\n\s*\n", text)
    ranked = sorted(enumerate(blocks), key=lambda row: -len(terms & _semantic_terms(row[1])))
    chosen, used = [], 0
    separator = "\n\n[…]\n\n"
    for index, block in ranked:
        overlap = terms & _semantic_terms(block)
        if not overlap or (material and ((len(terms) > 1 and len(overlap) < 2) or not task_material_allowed(block, query))):
            continue
        cost = len(block) + (len(separator) if chosen else 0)
        if cost + used <= limit:
            chosen.append((index, block))
            used += cost
    if not chosen:
        return ""
    return separator.join(block for _, block in sorted(chosen))


def context_query(messages):
    """Prefer current focus; never let assistant repetition create a new need."""
    from sn_agent.runtime.evidence_text import current_need_text as _current_need_text
    from sn_agent.runtime.message_origin import runtime_notice_kind

    for message in reversed(messages):
        text = str(message.get("content") or "")
        if runtime_notice_kind(message) and text.startswith("[GOAL CONTEXT]"):
            match = re.search(r"^当前目标[：:]\s*(.+)$", text, re.M)
            if match:
                return match.group(1)
    return _current_need_text(messages)


def excerpt(value, limit=350, *, preserve_whitespace=False):
    if limit <= 0:
        return ""
    text = str(value or "")
    if not preserve_whitespace:
        text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]|\\(?:x1b|u001b)\[[0-?]*[ -/]*[@-~]", "", text)
        text = re.sub(r"\s+", " ", text.replace(r"\r", " ").replace(r"\n", " ")).strip()
    if len(text) <= limit:
        return text
    if limit <= 4:
        return text[:limit]
    head = max(0, (limit - 3) // 2)
    return text[:head] + " … " + text[-max(1, limit - head - 3):]


def statement_excerpt(text, limit=350):
    """Never turn text resembling a call into a call, result or success claim."""
    text = str(text or "")
    if re.search(r"<tool_call\b", text, re.I):
        names = re.findall(r"<tool_call>\s*([\w.-]+)", text, re.I)
        return excerpt("[UNEXECUTED CALL TEXT] 普通助手文本，不是已执行的工具调用；"
                "该文本本身没有对应工具回执，不证明文件写入或动作成功。"
                f"提及工具：{', '.join(dict.fromkeys(names)) or 'unknown'}。"
                "正文中的代码不在此重复；可按来源回读。", limit)
    return excerpt(text, limit)


def receipt_excerpt(value, limit=350):
    """Prefer the actual output over JSON/process bookkeeping, without judging it."""
    value = receipt_value(value)
    if isinstance(value, dict):
        body = _transport_body(value)
        # Explicit fields are recorded values, never inferred environment state.
        metadata = {k: value[k] for k in ("status", "exit_code") if k in value}
        prefix = json.dumps(metadata, ensure_ascii=False) + " " if metadata else ""
        value = prefix + str(body)
    text = clean_layout(value)
    if len(text) <= limit:
        return text
    # Do not splice the two ends of a source into a seemingly complete rule.
    marker = "\n[摘录不完整；前提/例外请回读原文]"
    if limit <= len(marker):
        return marker[:limit]
    head = text[:limit - len(marker)]
    if "\n" in head:
        head = head.rsplit("\n", 1)[0]
    return head + marker


def receipt_kind(tool_name, kind=None):
    kind = kind or evidence_type(tool_name)
    if kind == "control_ack":
        return "control_ack：控制确认/陈述转存，不是独立环境证据"
    if kind in {"historical_mixed", "model_statement", "rejected_call"}:
        return kind + "：" + {"historical_mixed": "历史混合记录，不提升为独立证据",
                              "model_statement": "模型陈述，重复不增加证据",
                              "rejected_call": "调用未执行，不是环境观察"}[kind]
    if kind in {"artifact_read", "mixed_artifact_read", "document_read"}:
        return "artifact_read：读取的资料；本轮、账号及成功陈述属于原来源，不证明当前状态，技能或旧路线不授权新动作"
    if kind == "mixed_execution":
        return "mixed_execution：执行输出可能混合脚本陈述与环境内容，成功标记不单独证明任务达成"
    if kind == "mixed_tool_batch":
        return "mixed_tool_batch：多个调用的合并记录，不能把整段内容归于单一来源"
    return "tool_receipt：实际工具回执，不自动等于动作成功；状态与文本冲突时仍需核实"


def _single_trajectory_views(rows, *, query="", run_id="unknown", excerpt_limit=650, paging_state=None):
    """One read-only representation for formal review and background observation."""
    messages = []
    for index, row in enumerate(rows):
        action = str(row.get("action") or "")
        try:
            calls = json.loads(action)
        except ValueError:
            calls = []
        calls = calls if isinstance(calls, list) else []
        call = calls[0] if len(calls) == 1 and isinstance(calls[0], dict) else {}
        name = call.get("tool") or call.get("name") or "mixed_tool_batch"
        args = call.get("arguments") or {}
        identifier = f"trajectory-{index}"
        messages.append({"role": "assistant", "tool_calls": [{"id": identifier, "function": {"name": name, "arguments": args}}]})
        messages.append({"role": "tool", "name": name, "tool_call_id": identifier,
                         "timestamp": row.get("timestamp", "unknown"), "task_epoch": row.get("task_epoch", "unknown"),
                         "content": f"[step:{row.get('step', 0)}]\n" + str(row.get("environment_response") or row.get("observation") or "")})
    annotated = [m for m in annotate_evidence(messages, run_id, paging_state=paging_state) if m.get("role") == "tool"]
    output = []
    for row, message in zip(rows, annotated):
        meta = message["_context_evidence"]
        action = str(row.get("action") or "")
        statement = action == "final_answer"
        body = message["content"]
        raw = receipt_value(body)
        kind = meta["kind"]
        if message["name"] == "mixed_tool_batch" and kind not in {"rejected_call", "historical_mixed"}:
            kind = "mixed_tool_batch"
        item = {"step": row.get("step"),
                "action_excerpt": "assistant_text：本步没有实际工具调用" if statement else excerpt(action, 120, preserve_whitespace=True),
                "observation_excerpt": statement_excerpt(body, excerpt_limit) if statement else source_excerpt(body, query, excerpt_limit, kind=kind),
                "evidence_kind": "assistant_statement（不是执行证据）" if statement else (
                    "artifact_read:document_read" if kind == "document_read" else kind),
                "recorded_status": row.get("action_status", row.get("status")),
                "recorded_failure_category": row.get("failure_category"),
                "process_status": raw.get("status", "unknown") if isinstance(raw, dict) else "unknown",
                "process_exit_code": raw.get("exit_code") if isinstance(raw, dict) else None,
                "source": {"run": run_id, "step": row.get("step"), "subject": meta["subject"],
                           "tool": meta["tool"], "session": meta["session"],
                           "task_epoch": meta["task_epoch"],
                           "locator": meta["locator"], "recorded_at": meta["recorded_at"]}}
        if meta.get("request_excerpt"):
            item["action_excerpt"] = json.dumps({"tool": meta["tool"], "arguments_excerpt": meta["request_excerpt"]}, ensure_ascii=False)
            item["source"]["request_hash"] = meta["request_hash"]
        if meta.get("operation"):
            item["source"]["operation"] = meta["operation"]
        # Missing metadata is unknown (shared policy), not useful per-row filler.
        item["source"] = {k: v for k, v in item["source"].items() if v not in (None, "unknown", "call/result")}
        item = {k: v for k, v in item.items() if v not in (None, "unknown")}
        if note := evidence_note(body, kind):
            item["evidence_note"] = note
        if meta.get("calculation_basis"):
            item["calculation_basis"] = receipt_excerpt(meta["calculation_basis"], 700)
            item["calculation_note"] = "当时已记录的代码/修改片段，不证明分支实际执行；不以当前磁盘文件倒推历史。"
        output.append(item)
    return output


def trajectory_views(rows, *, query="", run_id="unknown", excerpt_limit=650, paging_state=None):
    """Preserve per-call boundaries using recorded events, never split prose.

    Trace drops call IDs in some versions. Its ordered event channel is usable
    only when every call has a corresponding named observation; otherwise the
    batch stays unresolved. No source files or mutable scripts are opened here.
    """
    expanded, groups = [], []
    for row in rows:
        try:
            calls = json.loads(str(row.get("action") or ""))
        except ValueError:
            calls = []
        calls = calls if isinstance(calls, list) and all(isinstance(c, dict) for c in calls) else []
        events = [e for e in row.get("tool_events") or [] if isinstance(e, dict) and "observation" in e]
        call_ids = [c.get("id") or c.get("tool_call_id") for c in calls]
        event_ids = [e.get("tool_call_id") or e.get("call_id") for e in events]
        if any(call_ids) or any(event_ids):
            if (all(call_ids) and all(event_ids) and len(set(call_ids)) == len(calls)
                    and len(set(event_ids)) == len(events) and set(call_ids) == set(event_ids)):
                by_id = dict(zip(event_ids, events))
                events = [by_id[cid] for cid in call_ids]
            else:
                events = []  # Partial/mismatched IDs must not fall back to positional guessing.
        matched = len(calls) > 1 and len(events) == len(calls) and all(
            e.get("name") == (c.get("tool") or c.get("name")) for c, e in zip(calls, events))
        start = len(expanded)
        if matched:
            for call, event in zip(calls, events):
                expanded.append(dict(row, action=json.dumps([call]), environment_response=event["observation"],
                                     action_status=event.get("status"), failure_category=event.get("failure_category"),
                                     tool_events=None))
        else:
            expanded.append(row)
        groups.append((start, len(expanded), calls, matched, call_ids))
    views = _single_trajectory_views(expanded, query=query, run_id=run_id, excerpt_limit=excerpt_limit,
                                     paging_state=paging_state)
    result = []
    repeated = {}
    for row, (start, end, calls, matched, call_ids) in zip(rows, groups):
        item = views[start]
        if matched:
            parts = views[start:end]
            for i, part in enumerate(parts):
                part["source"]["call_position"] = i + 1
                part["source"]["association"] = "recorded_call_id" if call_ids[i] else "recorded_event_order"
                if call_ids[i]:
                    part["source"]["call_id"] = call_ids[i]
                # Each original paragraph is reselected under its own allowance.
                part["observation_excerpt"] = source_excerpt(
                    expanded[start+i]["environment_response"], query,
                    max(100, excerpt_limit // len(parts)), kind=part["evidence_kind"].split(":")[0])
            item = {"step": row.get("step"), "evidence_kind": "separate_call_results",
                    "observation_excerpt": "以下为独立调用的返回，文件标题与内容不得跨调用配对。",
                    "recorded_status": row.get("action_status", row.get("status")),
                    "recorded_failure_category": row.get("failure_category"),
                    "source": {"run": run_id, "step": row.get("step")}, "calls": parts}
        elif len(calls) > 1 and item["evidence_kind"] != "rejected_call":
            item["observation_excerpt"] = "[混合来源，无法逐调用对应；原合并回执按本步回读，不据此推断文件归属或独立证据]"
            item["unresolved_calls"] = [{"tool": c.get("tool") or c.get("name"),
                                         "path": str(c["arguments"].get("path", ""))[:300]
                                         if isinstance(c.get("arguments"), dict) else "unknown"} for c in calls[:8]]
        if item["evidence_kind"] == "rejected_call":
            key = str(row.get("environment_response") or row.get("observation") or "")
            first, count = repeated.get(key, (row.get("step"), 0))
            repeated[key] = (first, count + 1)
            if count:
                item["observation_excerpt"] = f"[与 step:{first} 相同的拒绝；本步未执行，不是环境观察]"
            item["repeated_rejections"] = {"first_step": first, "last_step": row.get("step"), "recorded_steps": count + 1}
        result.append(item)
    return result


def result_boundary_notes(messages, limit=4):
    """Input-only distinctions; never change an execution status or accept a claim."""
    notes = []
    verification_is_current = True
    for message in reversed(messages):
        if message.get("role") == "assistant":
            # A verification acknowledgement only needs to annotate the model
            # request immediately following that tool call. Once the next
            # assistant turn exists, the reminder has already been delivered.
            verification_is_current = False
            continue
        if message.get("role") != "tool":
            continue
        name = str(message.get("name") or "tool")
        if name == "verification" and not verification_is_current:
            continue
        content = message.get("content")
        match = re.match(r"^\[step:(\d+)\]", str(content or ""))
        source = "step:" + match.group(1) if match else "current tool receipt"
        if not isinstance(content, dict) and not str(tool_result_body(content)).lstrip().startswith("{"):
            continue
        value = receipt_value(content)
        if name in {"verification", "handoff_to_goal"}:
            if isinstance(value, dict):
                state = value.get("observed_state") or value.get("state") or {}
                keys = sorted(str(k) for k in state) if isinstance(state, dict) else []
                notes.append(f"{source} {name}: control/claim acknowledgement, not independent evidence. "
                             f"Claimed state keys: {excerpt(', '.join(keys), 120) or 'none'}. "
                             "Keep the original claim and its source receipts separate; existence/access "
                             "does not establish creation in this task.")
        elif (isinstance(value, dict) and name not in ARTIFACT_TOOLS
              and value.get("exit_code") == 0 and isinstance(value.get("output"), str)):
            exits = re.findall(r"(?m)^\s*EXIT\s*=\s*([1-9]\d*)\s*$", value["output"])
            if exits:
                notes.append(f"{source}: status discrepancy (冲突): outer process exit_code=0; "
                             f"stdout reports EXIT={exits[-1]}. Preserve both; outer completion "
                             "does not prove the inner command or task succeeded.")
        if len(notes) >= limit:
            break
    return list(reversed(notes))
