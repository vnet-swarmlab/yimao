"""Bounded, read-only evidence retrieval for Goal reflection."""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

from sn_agent.runtime.evidence_text import receipt_fingerprint
from sn_agent.runtime.context_evidence_view import (
    EVIDENCE_POLICY,
    interactive_command,
    relevant_passage,
    source_excerpt,
    trajectory_views,
)
from sn_agent.runtime.evidence_verifier import CONTROL_TOOLS, observation_events
from sn_agent.runtime.goal.startup_memory_context import strip_query_receipts
from sn_agent.runtime.trace import TraceRecorder
from sn_agent.utils.redaction import redact_secrets, redact_tree

_ANSI_ESCAPE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))"
)
_LITERAL_ANSI_ESCAPE = re.compile(
    r"\\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\\]*(?:\\x07|\\x1b\\))"
)
_TEXT_SUFFIXES = frozenset({".json", ".jsonl", ".log", ".md", ".py", ".sh", ".txt"})
_CORE_FILES = (
    "memory.md",
    "goal_state.json",
    "observations.jsonl",
    "goal_reflections.jsonl",
    "action_handoff.json",
    "history.jsonl",
    "ledger.json",  # facts the budgeted Goal ledger view omitted
)
_MAX_QUERIES = 3
_MAX_QUERY_CHARS = 120
_MAX_MATCHES = 8
_MAX_EXCERPT_CHARS = 700
_MAX_TOTAL_CHARS = 5_000
_MAX_FILE_BYTES = 32 * 1024 * 1024
_MAX_EXPLICIT_STEPS = 64


def explicit_steps(query: str) -> list[int]:
    """Literal citations and bounded inclusive ranges; never prose mentions of N."""
    result = []
    for match in re.finditer(r"(?<![\w:])step\s*:\s*(\d+)(?:\s*[-–~至]\s*(?:step\s*:\s*)?(\d+))?", query, re.I):
        first, last = int(match[1]), int(match[2] or match[1])
        for step in range(first, min(last, first + _MAX_EXPLICIT_STEPS - 1) + 1):
            if step not in result:
                result.append(step)
            if len(result) >= _MAX_EXPLICIT_STEPS:
                return result
    return result


def _goal_trajectory_views(*args, **kwargs):
    # Query results enter Goal only through the one latest-reference block.
    return strip_query_receipts(trajectory_views(*args, **kwargs))


def report_end_step(observation) -> int | None:
    """Prefer the archived lease boundary over a claim's possibly invalid refs."""
    extras = observation.extras
    archive = extras.get("trajectory_archive") or {}
    if isinstance(archive, dict) and isinstance(archive.get("last_step"), int):
        return archive["last_step"]
    recent = extras.get("recent_evidence")
    steps = [r["step"] for r in recent or [] if isinstance(r, dict) and isinstance(r.get("step"), int)]
    if steps:
        return max(steps)
    refs = [s for ref in observation.evidence for s in explicit_steps(ref.reference)]
    return max(refs) if refs else None


def _history_rows(root: Path, max_step: int | None = None):
    """Stream originals without creating TraceRecorder indexes or derived writes."""
    try:
        with (root / "history.jsonl").open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if (isinstance(row, dict) and isinstance(row.get("step"), int)
                        and (max_step is None or row["step"] <= max_step)):
                    yield line_number, row
    except OSError:
        return


def _record_source(root: Path, line: int, row: dict) -> dict[str, Any]:
    # Hash the recorded action/result, not the excerpt. Identity is not truth.
    payload = json.dumps({k: row.get(k) for k in ("step", "action", "environment_response", "tool_events")},
                         ensure_ascii=False, sort_keys=True).encode()
    return {"event_ref": f"{root.name}/step:{row['step']}", "line": line,
            "record_hash": sha256(payload).hexdigest()}


def _lookup_excerpt(views: list[dict]) -> str:
    return "\n".join(
        f"[call:{part['source'].get('call_position', 1)} kind:{part['evidence_kind']} "
        f"recorded_status:{part.get('recorded_status', 'unknown')} "
        f"process_status:{part.get('process_status', 'unknown')}] " + part["observation_excerpt"]
        for view in views for part in view.get("calls", [view])
    )


def _clean_text(value: object) -> str:
    text = str(value or "")
    text = _ANSI_ESCAPE.sub("", text)
    text = _LITERAL_ANSI_ESCAPE.sub("", text)
    text = text.replace(r"\r", " ").replace(r"\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def _bounded_excerpt(text: str, terms: tuple[str, ...], limit: int) -> str:
    cleaned = _clean_text(text)
    lowered = cleaned.casefold()
    positions = [lowered.find(term) for term in terms if lowered.find(term) >= 0]
    center = min(positions) if positions else 0
    start = max(0, center - limit // 3)
    end = min(len(cleaned), start + limit)
    if end - start < limit:
        start = max(0, end - limit)
    excerpt = cleaned[start:end]
    if start:
        excerpt = "…" + excerpt
    if end < len(cleaned):
        excerpt += "…"
    return redact_secrets(excerpt)


def recent_action_evidence(
    recorder: TraceRecorder,
    first_step: int,
    last_step: int,
    *,
    max_steps: int = 8,
    max_total_chars: int = 4_000,
    query: str = "",
) -> list[dict[str, Any]]:
    """Return a compact tail of the just-finished Action lease."""
    steps = [
        step for step in recorder.read_steps()
        if first_step <= step.step <= last_step
    ][-max_steps:]
    views = _goal_trajectory_views([asdict(step) for step in steps], query=query,
                             run_id=Path(recorder.run_dir).name if hasattr(recorder, "run_dir") else "unknown")
    result: list[dict[str, Any]] = []
    remaining = max_total_chars
    for view in reversed(views):
        if remaining <= 0:
            break
        cost = len(json.dumps(view, ensure_ascii=False))
        if cost <= remaining:
            result.append(redact_tree(view))
            remaining -= cost
    result.reverse()
    return result


def goal_transition_evidence(
    run_dir: Path, query: str, *, first_step: int, last_step: int,
    goal_ranges: list[dict[str, Any]], max_chars: int = 4500, reference_query: str = "",
) -> dict[str, Any]:
    """Carry per-call sources; reserve continuity before old acceptance citations."""
    # One ordered projection preserves help pagination. Drop unrelated trace
    # bookkeeping before annotation; never open paths mentioned by a receipt.
    rows = [{k: row[k] for k in ("step", "timestamp", "action", "environment_response",
                               "action_status", "failure_category", "tool_events", "task_epoch") if k in row}
            for _, row in _history_rows(run_dir, last_step) if row["step"] >= first_step]
    paging = {}
    selected = _select_transition_parts(_transition_parts(rows, query, run_dir.name, paging), query, goal_ranges, max_chars,
                                        reference_query=reference_query)
    return {"projection_version": 5, "as_of_step": last_step, "source_range_start": first_step,
            "observations": selected,
            "document_paging": list(paging)[-8:],
            "return_goal_ranges": goal_ranges[-8:],
            "omitted_range_count": max(0, len(goal_ranges) - 8),
            "note": "交接保留的是有界历史原文，不是实时状态或旧目标指令；未展示不等于不存在。"
                    "可按 step:N 回读 history.jsonl；返回目标的旧证据仍须与新回执核对。"
                    "命令格式样本只记录同通道的实际输入和输出，不证明通用规律或修复关系；"
                    "对象/会话不明时须核对适用范围，较新相反回执优先核对。"}


def _transition_parts(rows, query, run_id, paging=None):
    parts = []
    for row, view in zip(rows, _goal_trajectory_views(rows, query=query, run_id=run_id, excerpt_limit=500, paging_state=paging)):
        try:
            calls = json.loads(str(row.get("action") or ""))
        except ValueError:
            calls = []
        calls = calls if isinstance(calls, list) else []
        for original in view.get("calls", [view]):
            kind = original["evidence_kind"]
            if kind.startswith("assistant_statement") or kind in {
                "model_statement", "control_ack", "rejected_call", "mixed_tool_batch",
            } or (kind == "historical_mixed" and original.get("source", {}).get("operation") != "lookup"):
                continue
            part = dict(original, source=dict(original["source"]))
            source = part["source"]
            position = source.get("call_position", 1) - 1
            call = calls[position] if position < len(calls) and isinstance(calls[position], dict) else {}
            args = call.get("arguments") or {}
            args = args if isinstance(args, dict) else {}
            command = interactive_command(source.get("tool"), args)
            boundary = args.get("action") in {"connect", "disconnect", "login", "logout"} or (
                command is not None and command.strip().lower() in {"quit", "logout", "exit"})
            if boundary:
                source["session_boundary"] = True
            if command is not None and (";" in command or "\n" in command.strip()):
                source["command_format"] = "semicolon_batch" if ";" in command else "newline_batch"
                # Keep delimiters visible without interpreting game commands.
                part["action_excerpt"] = json.dumps({"tool": source.get("tool"), "command": command[:120]}, ensure_ascii=False)
            events = row.get("tool_events") or []
            if source.get("call_id"):
                events = [e for e in events if (e.get("tool_call_id") or e.get("call_id")) == source["call_id"]]
                event_position = 0
            else:
                event_position = position
            # Use the matched original, not another call's body or an already
            # shortened excerpt. Filtering acknowledgements frees this budget.
            body = (events[event_position].get("observation") if len(calls) > 1 and event_position < len(events)
                    else row.get("environment_response"))
            if body is not None:
                source.update(call_position=position + 1, call_count=len(calls), receipt_hash=receipt_fingerprint(body))
                if call.get("id") or call.get("tool_call_id"):
                    source["call_id"] = call.get("id") or call["tool_call_id"]
                focus = args.get("q") or args.get("query") or query
                part["observation_excerpt"] = source_excerpt(body, focus, 650 if source.get("operation") == "lookup" else 350,
                                                             kind=kind.split(":")[0])
                if "document_read" in kind or kind in {"artifact_read", "mixed_artifact_read"}:
                    source["content_hash"] = sha256(str(body).encode()).hexdigest()
            parts.append(part)
    return parts


def _select_transition_parts(parts, query, goal_ranges, max_chars, *, reference_query=""):
    from sn_agent.runtime.evidence_text import semantic_terms as _semantic_terms

    query_terms = _semantic_terms(query)
    cited = set(explicit_steps(query + "\n" + reference_query))
    latest, usage, documents, returning, references = {}, {}, {}, [], []
    for part in parts:
        source, kind = part["source"], part["evidence_kind"]
        channel = (source.get("tool"), source.get("session"), source.get("task_epoch"), source.get("subject"))
        if source.get("session_boundary"):
            latest.pop(channel[:3], None)
        lookup = source.get("operation") == "lookup"
        if kind == "tool_receipt" and not lookup:
            latest[channel[:3]] = part
            if source.get("command_format"):
                # One sample per format/status, not a model-written rule. Keep
                # contradictory outcomes rather than claiming a universal fix.
                key = (channel, source["command_format"], part.get("recorded_status"),
                       part.get("recorded_failure_category"))
                usage[key] = part
        if lookup or "document_read" in kind or kind in {"artifact_read", "mixed_artifact_read"}:
            if lookup or relevant_passage(part["observation_excerpt"], query):
                # Only identical bodies of the same named reading source are
                # coalesced. Separate environment executions never share identity.
                key = (channel, source.get("locator"), source.get("request_hash"),
                       (part["step"], source.get("call_position")) if lookup else source.get("content_hash", part["step"]))
                documents.setdefault(key, part)
        if any(r["first_step"] <= part["step"] <= r["last_step"] for r in goal_ranges):
            returning.append(part)
        if part["step"] in cited:
            references.append(part)
    latest = sorted(latest.values(), key=lambda p: p["step"], reverse=True)[:2]
    active = {(p["source"].get("tool"), p["source"].get("session"), p["source"].get("task_epoch"),
               p["source"].get("subject")) for p in latest}
    usage = [v for k, v in usage.items() if k[0] in active]
    selected, seen, remaining = [], set(), max_chars

    def take(candidates, role, allowance):
        nonlocal remaining
        used = 0
        for original in candidates:
            source = original["source"]
            identity = (source.get("run"), original["step"], source.get("call_position", 1), source.get("call_id"))
            if identity in seen:
                continue
            item = dict(original, carry_role=role)
            if role == "usage_sample":
                item["observation_excerpt"] = source_excerpt(item["observation_excerpt"], limit=220)
                item["applicability"] = "同工具历史样本；会话/对象须核对，不推定通用规则或修复关系"
            cost = len(json.dumps(item, ensure_ascii=False))
            if cost <= min(allowance - used, remaining):
                selected.append(item)
                seen.add(identity)
                used += cost
                remaining -= cost

    # Bounded reserve for both current continuity and verified-use samples.
    take(latest, "latest_receipt", max_chars * 30 // 100)
    # Prefer an explicit invalid-command sample, then a different format's
    # observed response. This is selection of originals, not a success verdict.
    def invalid_command(part):
        return bool(re.search(r"指令错误|unknown command|invalid command", part["observation_excerpt"], re.I))

    formats = list(dict.fromkeys(p["source"]["command_format"] for p in usage))
    failures = [max((p for p in usage if p["source"]["command_format"] == fmt and invalid_command(p)),
                    key=lambda p: p["step"], default=None) for fmt in formats]
    successes = sorted((p for p in usage if not invalid_command(p)), key=lambda p: p["step"], reverse=True)
    take([p for p in failures[:1] if p] + successes + [p for p in failures[1:] if p],
         "usage_sample", max_chars * 40 // 100)
    take(list(reversed(returning))[:2], "return_goal_evidence", remaining // 2)
    take(sorted(documents.values(), key=lambda p: (
        p["source"].get("operation") != "lookup",
        -p["step"] if p["source"].get("operation") == "lookup" else 0,
        -len(query_terms & _semantic_terms(p["observation_excerpt"])),
        "document_read" not in p["evidence_kind"], -p["step"])),
         "relevant_document", remaining)
    take(references, "historical_reference", remaining)
    take(latest, "latest_receipt", remaining)
    take(list(reversed(returning)), "return_goal_evidence", remaining)
    return sorted(selected, key=lambda p: (p["step"], p["source"].get("call_position", 1)))


def refresh_goal_checkpoint(checkpoint, rows, query, run_id):
    """Request-local freshness projection; the durable checkpoint stays historical."""
    carry = checkpoint.get("carried_evidence") or {}
    cutoff = carry.get("as_of_step", 0)
    rows = [row for row in rows if row["step"] > cutoff]
    if not rows:
        return checkpoint
    paging = {tuple(key): True for key in carry.get("document_paging", []) if isinstance(key, (list, tuple)) and len(key) == 3}
    fresh = _transition_parts(rows, query, run_id, paging)
    # Upgrade old saved combined views through per-call filtering as well.
    old = [p for v in carry.get("observations", []) for p in v.get("calls", [v])
           if not p["evidence_kind"].startswith("assistant_statement")
           and p["evidence_kind"] not in {"control_ack", "model_statement", "rejected_call", "mixed_tool_batch"}
           and (p["evidence_kind"] != "historical_mixed" or p.get("source", {}).get("operation") == "lookup")
           and p.get("source", {}).get("run") == run_id
           and carry.get("source_range_start", 0) <= p["step"] <= cutoff]
    result = dict(checkpoint, carried_evidence=dict(carry,
        as_of_step=max(row["step"] for row in rows),
        document_paging=list(paging)[-8:],
        observations=(_select_transition_parts(old + fresh, query, carry.get("return_goal_ranges", []), 4500)
                      if fresh else old)))
    if any(p["evidence_kind"] == "tool_receipt" and p["source"].get("operation") != "lookup" for p in fresh):
        previous = checkpoint.get("previous_action") or {}
        result["previous_action"] = {k: previous[k] for k in ("goal_id", "first_step", "last_step") if k in previous}
        result["state"] = "新工具回执已到达；旧报告仅保留回读入口，旧位置/提示符/目标链不作为当前状态。"
    return result


def report_execution_context(goal_agent, observation) -> dict[str, Any]:
    """Bounded read-only view after observation archival, also used on recovery.

    Read the stored report range and explicit earlier refs; never later observations
    or follow a path supplied inside a report. No trace-index creation is needed.
    """
    recent = observation.extras.get("recent_evidence")
    archive = observation.extras.get("trajectory_archive")
    archive = archive if isinstance(archive, dict) else {}
    rows = deque(maxlen=8)
    anchors, referenced = [], {}
    cited = {n for ref in observation.evidence for n in explicit_steps(ref.reference)}
    # Reports can auto-attach every step in a lease. That is an archive index,
    # not a ranking: prioritize citations actually used by the claims under review.
    summary_refs = set(explicit_steps(observation.summary))
    focused = summary_refs | set(explicit_steps(str(observation.extras.get("working_memory", ""))))
    focused |= set(explicit_steps(json.dumps(observation.extras.get("completion_contract", {}))))
    cited |= focused  # A reference need not already be verified to inspect its source.
    if not isinstance(recent, list) and not archive and not cited:
        return {}
    requested = sorted(focused or cited, key=lambda n: (n not in summary_refs, -n))[:_MAX_EXPLICIT_STEPS]
    last = report_end_step(observation)
    # Old reports can contain citations without an archive window. Their latest
    # citation is a read boundary, not permission to inspect current documents.
    if last is None and cited:
        last = max(cited)
    wanted = {n for n in requested if last is None or n <= last}
    detailed = wanted if focused or not (isinstance(recent, list) or archive) else set()
    # Deterministic bounded input projection, not a replacement verifier.
    def accept(row):
        if isinstance(row.get("step"), int) and last is not None and row["step"] > last:
            return
        action = str(row.get("action") or "")
        try:
            calls = json.loads(action)
        except ValueError:
            calls = []
        names = [c.get("tool") or c.get("name") for c in calls if isinstance(c, dict)] if isinstance(calls, list) else []
        if row.get("step") in wanted:
            referenced[row["step"]] = row
        if names and all(n in CONTROL_TOOLS for n in names):
            return
        if action != "final_answer" and len(anchors) < 2:
            anchors.append(row)
        rows.append(row)

    source_status = "provided"
    if isinstance(recent, list):
        for row in recent:
            if isinstance(row, dict):
                accept(row)
    else:
        source_status = "unavailable"
    # Even a supplied recent-20 window can cite a much earlier receipt.
    # Read originals for those references, never treat the tail as the archive.
    state_path = getattr(goal_agent, "state_path", None)
    first = archive.get("first_step")
    event_index = {}
    if state_path and last is not None:
        root = Path(state_path).parent
        for line_number, row in _history_rows(root, last):
            n = row["step"]
            if n in wanted:
                referenced[n] = row
                event_index[n] = _record_source(root, line_number, row)
            if not isinstance(recent, list) and isinstance(first, int) and first <= n <= last:
                accept(row)
        if not isinstance(recent, list) and (rows or referenced):
            source_status = "archived_range"
        elif event_index:
            source_status = "provided_and_original_refs"
    view, seen, remaining = [], set(), 6500
    priority = [referenced[n] for n in requested if n in referenced]
    tail = list(reversed(rows))
    # Claim citations get the budget before generic boundary/tail observations.
    # An automatically attached lease index alone retains the boundary policy.
    selected = (priority + anchors + tail if detailed else
                priority[:2] + anchors + tail[:2] + priority[2:] + tail[2:])
    selected_rows = {row.get("step"): row for row in selected}
    selected_rows.update(referenced)  # Original rereads outrank a supplied tail projection.
    ordered = sorted(selected_rows.values(), key=lambda r: r.get("step") or -1)
    run_id = Path(goal_agent.state_path).parent.name if getattr(goal_agent, "state_path", None) else "unknown"
    query = observation.summary + "\n" + str(observation.extras.get("working_memory", ""))
    projections = {item["step"]: item for item in _goal_trajectory_views(ordered, query=query, run_id=run_id, excerpt_limit=350)}
    if detailed:
        # Project the ordered window together to preserve process/call context.
        # Reuse the lookup excerpt allowance without adding duplicate evidence.
        projections.update({item["step"]: item for item in _goal_trajectory_views(
            ordered, query=query, run_id=run_id, excerpt_limit=_MAX_EXCERPT_CHARS,
        ) if item["step"] in detailed})
    for row in selected:
        step = row.get("step")
        if step in seen:
            continue
        seen.add(step)
        item = projections[step]
        item["source"]["report_id"] = observation.report_id
        cost = len(json.dumps(item, ensure_ascii=False))
        if cost <= remaining:
            view.append(item)
            remaining -= cost
    shown = {r["step"] for r in view}
    return {
        "latest_observations": sorted(view, key=lambda r: r["step"] if isinstance(r["step"], int) else -1),
        "evidence_view_omitted_refs": [f"step:{n}" for n in sorted(cited - shown)[:40]],
        "latest_observations_source": source_status,
        "evidence_event_index": [{"step": n, **event_index.get(n, {}),
                                  "view_status": (
                                      "beyond_report_end" if last is not None and n > last else
                                      "shown" if n in shown else "omitted_budget" if n in referenced else "not_found")}
                                 for n in requested],
        "evidence_as_of_step": last,
        "latest_observations_note": (
            "首次审阅前按报告显式 step:N/范围引用尝试只读取回原始回执；缺失情况见事件索引。"
            "报告正文引用优先于记忆引用和起始、近期记录，摘录仍共享固定预算。"
            "较早的显式引用只读到报告结束步。"
            "这是供轻量抽查的有界证据窗口，不是完整状态。"
            "对 handoff 完成声明，框架已验证的本轮引用加少量一致样本通常足以采信 Action 汇总；"
            "展示不足保持未知，但不能仅因预算省略而拒绝声明或逐条重算累计数量。" + EVIDENCE_POLICY +
            "assistant_statement 仅是陈述，tool_receipt 才是工具回执，artifact_read 是读取的原来源内容。"
            "无调用或无回执不证明执行成功；退出码与正文冲突需核实，不改写既有验证状态。"
            "报告失败不等于游戏动作失败；归档不可读时保持未知，不用 Action 自述补成事实。"
            "事件索引只标识原始记录，不自动判定成功或累计数量；同一事件回读不是新事件。"
            "只有出现具体冲突时才逐项深入核对。局部失败不证明所有途径无效；accepted 不等于后台完成。"
        ),
    }


def _query_terms(query: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        token.casefold()
        for token in re.findall(r"[\w\u3400-\u9fff.-]+", query)
        if len(token) >= 2 or re.fullmatch(r"[\u3400-\u9fff]", token)
    ))


def _candidate_files(run_dir: Path) -> Iterable[Path]:
    for name in _CORE_FILES:
        candidate = run_dir / name
        if candidate.is_file():
            yield candidate
    workspace = run_dir / "action_workspace"
    if not workspace.is_dir():
        return
    for candidate in sorted(workspace.rglob("*")):
        if candidate.is_file() and candidate.suffix.casefold() in _TEXT_SUFFIXES:
            yield candidate


def _safe_candidates(run_dir: Path) -> Iterable[Path]:
    root = run_dir.resolve()
    seen: set[Path] = set()
    for candidate in _candidate_files(root):
        try:
            resolved = candidate.resolve()
            resolved.relative_to(root)
            size = resolved.stat().st_size
            with resolved.open("rb") as sample:
                if b"\x00" in sample.read(4_096):
                    continue
        except (OSError, ValueError):
            continue
        if resolved in seen or (size > _MAX_FILE_BYTES and resolved.name != "history.jsonl"):
            continue
        seen.add(resolved)
        yield resolved


def search_run_evidence(
    run_dir: str | Path, queries: Iterable[str], *, max_step: int | None = None,
) -> dict[str, Any]:
    """Bounded read-only lookup: explicit events first, then neighboring receipts.

    A report cutoff excludes mutable documents without historical step metadata.
    Missing, omitted and non-observation records are distinct, never failure proof.
    """
    root = Path(run_dir).resolve()
    normalized_queries = tuple(dict.fromkeys(
        str(q).strip()[:_MAX_QUERY_CHARS] for q in queries if str(q).strip()
    ))[:_MAX_QUERIES]
    requests = {q: explicit_steps(q) for q in normalized_queries}
    observations, recorded, sources = {}, set(), {}
    ranked, scanned_files = [], 0
    safe_paths = list(_safe_candidates(root))
    if root / "history.jsonl" in safe_paths:
        scanned_files += 1
        for line, row in _history_rows(root, max_step):
            step = row["step"]
            recorded.add(step)
            events = [e for e in observation_events(SimpleNamespace(
                action=row.get("action", ""), action_status=row.get("action_status", ""),
                tool_events=row.get("tool_events"), environment_response=row.get("environment_response", ""),
            )) if e.get("name") not in CONTROL_TOOLS]
            if not events:
                continue
            views = _goal_trajectory_views([row], run_id=root.name, excerpt_limit=_MAX_EXCERPT_CHARS)
            if not views or all(v["evidence_kind"].startswith("assistant_statement") for v in views):
                continue
            body = "\n".join(str(e.get("observation") or "") for e in events)
            if not body:
                continue
            rank = 1 if all(e.get("result_kind") == "content" for e in events) else 3
            observations[step] = (line, body, rank, views)
            sources[step] = _record_source(root, line, row)
        for query in normalized_queries:
            terms, requested = _query_terms(query), requests[query]
            for step, (line, body, rank, views) in observations.items():
                hits = sum(term in body.casefold() for term in terms)
                if requested:
                    if step not in requested:
                        continue
                    rank, hits = 4, 0
                elif not hits:
                    continue
                # The same per-call projection as Action/Goal, not concatenated
                # observations promoted to a single successful execution.
                excerpt = _lookup_excerpt(views)
                ranked.append((rank, hits, step, line, "history.jsonl", query, excerpt, views))
    skipped_unversioned = []
    for path in safe_paths:
        if path == root / "history.jsonl":
            continue
        if max_step is not None:
            skipped_unversioned.append(str(path.relative_to(root)))
            continue
        scanned_files += 1
        try:
            with path.open(encoding="utf-8", errors="replace") as stream:
                for line, body in enumerate(stream, 1):
                    for query in normalized_queries:
                        if requests[query]:
                            continue
                        terms = _query_terms(query)
                        hits = sum(t in body.casefold() for t in terms)
                        if hits:
                            ranked.append((0, hits, -1, line, str(path.relative_to(root)), query,
                                           _bounded_excerpt(body, terms, _MAX_EXCERPT_CHARS), []))
        except OSError:
            continue
    ranked.sort(key=lambda r: r[:4], reverse=True)
    explicit = [next((r for r in ranked if r[2] == step and r[5] == q), None)
                for q in normalized_queries for step in requests[q]]
    primary = [next((r for r in ranked if r[5] == q), None)
               for q in normalized_queries if not requests[q]]
    first = [r for r in explicit + primary if r is not None]
    # A cumulative claim can name twenty events. Share the existing excerpt
    # budget across explicit sources rather than silently stopping at eight.
    explicit_quota = min(24, len({r[2] for r in first if r[0] == 4}))
    match_limit = max(_MAX_MATCHES, explicit_quota)
    excerpt_limit = min(_MAX_EXCERPT_CHARS, _MAX_TOTAL_CHARS // max(1, explicit_quota))
    followups = []
    for _, _, step, _, source, query, _, _ in first:
        if source != "history.jsonl":
            continue
        for later in range(step + 1, step + 4):
            if later in observations:
                line, body, rank, views = observations[later]
                excerpt = "[后续回执；不证明问题已解除] " + _lookup_excerpt(views)
                followups.append((rank, 0, later, line, source, query, excerpt, views))
    matches, seen = [], set()
    remaining = _MAX_TOTAL_CHARS
    for _, hits, step, line, source, query, excerpt, views in first + followups + ranked:
        key = (source, line)
        if key in seen or remaining < 100 or len(matches) >= match_limit:
            continue
        seen.add(key)
        full_length = len(excerpt)
        limit = min(excerpt_limit, remaining)
        if full_length > limit:
            excerpt = (source_excerpt(excerpt, limit=limit, kind="tool_receipt") if views else
                       _bounded_excerpt(excerpt, _query_terms(query), max(0, limit - 2)))
        item = {"query": query, "source": source, "line": line, "matched_terms": hits,
                "excerpt": excerpt, "excerpt_incomplete": full_length > limit or any(
                    token in excerpt for token in ("省略", "未展示", "不完整")),
                "source_kind": ("tool_observation" if views and all(
                    v["evidence_kind"] in {"tool_receipt", "mixed_execution"} for v in views)
                    else "historical_document" if not views else "mixed_or_reread"),
                "as_of_step": max_step}
        if step >= 0:
            item.update(step=step, provenance=sources[step],
                        action_excerpt=views[0].get("action_excerpt", "see per-call original record"),
                        recorded_status=views[0].get("recorded_status"),
                        process_status=views[0].get("process_status", "unknown"))
        matches.append(item)
        remaining -= len(excerpt)
    shown = {m.get("step") for m in matches}
    coverage = []
    for query, requested in requests.items():
        for step in requested:
            status = ("beyond_report_end" if max_step is not None and step > max_step else
                      "shown" if step in shown else "omitted_budget" if step in observations else
                      "not_tool_observation" if step in recorded else "not_found")
            coverage.append({"query": query, "step": step, "status": status})
    return redact_tree({
        "queries": list(normalized_queries), "matches": matches, "coverage": coverage,
        "as_of_step": max_step, "scanned_files": scanned_files,
        "skipped_unversioned_sources": skipped_unversioned[:20],
        "note": ("显式 step:N、step:N-M 优先于关键词和邻居；每个范围/查询最多展开64步，超过请拆分。"
                 "shown 仅表示摘录展示；哈希只标识记录，不证明事实。相同事件回读不能重复计数；"
                 "不同步的相同回显不能仅按文本合并。缺失或省略均不等于未发生，局部失败不证明所有方法无效。"
                 "有报告截止步时不读取无版本文件，以免未来状态污染历史判断；无截止步的文档是当前磁盘版本。"
                 "accepted/running 仅是受理/运行状态，不证明后台完成。原始状态和登记标签可能冲突，须核对正文。"),
        "limits": {"max_queries": _MAX_QUERIES, "max_matches": match_limit,
                   "max_excerpt_chars": _MAX_EXCERPT_CHARS, "max_total_chars": _MAX_TOTAL_CHARS,
                   "max_explicit_steps_per_query": _MAX_EXPLICIT_STEPS},
    })
