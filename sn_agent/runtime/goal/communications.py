"""Program-owned correlation of Goal/Action exchanges, never a decision policy."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


PENDING = {"awaiting_action", "awaiting_goal", "awaiting_user", "review_failed", "decision_ready"}
LABELS = {
    "awaiting_action": "等待 Action 回应",
    "awaiting_goal": "等待 Goal 处理",
    "awaiting_user": "等待用户回复；Action 保持暂停",
    "review_failed": "Goal 处理失败；尚无有效决定",
    "decision_ready": "Goal 已作出决定；尚未完成后续派发",
    "redispatched": "本轮交接已处理，Action 已重新派发；不表示目标验收通过",
    "goal_completed": "Goal 已确认根目标完成",
    "blocked": "Goal 判定阻塞；未恢复 Action",
    "framework_resumed": "框架故障恢复已派发；不是 Goal 成功回复或验收",
    "notified": "单向通知已投递；不要求回复",
    "superseded": "所属派发已结束；本轮临时交流要求不再生效",
    "terminated": "已终止",
}


class CommunicationLedger:
    """One run-local sequence, persisted as part of the handoff checkpoint."""

    def __init__(self, data: dict | None = None):
        data = data or {}
        self.rows: list[dict[str, Any]] = deepcopy(data.get("exchanges", []))
        self.sequence = max(int(data.get("sequence", 0)),
                            max((int(row["exchange_id"]) for row in self.rows), default=0))

    def to_dict(self):
        return {"sequence": self.sequence, "exchanges": deepcopy(self.rows)}

    def get(self, exchange_id):
        return next((row for row in self.rows if row["exchange_id"] == exchange_id), None)

    def for_report(self, report_id):
        if not report_id:
            return None
        return next((row for row in self.rows if row.get("report_id") == report_id), None)

    def pending_notice(self, task_id):
        return next((row for row in reversed(self.rows)
                     if row["source_task_id"] == task_id and row["status"] == "awaiting_action"
                     and row.get("notice")), None)

    def _new(self, task, kind, initiator, status):
        self.sequence += 1
        row = {"exchange_id": self.sequence, "goal_id": task.goal_id,
               "source_task_id": task.task_id, "kind": kind,
               "initiator": initiator, "status": status}
        self.rows.append(row)
        return row

    def notice(self, task, *, notice_id, requires_reply, payload):
        existing = next((row for row in self.rows if row.get("notice_id") == notice_id), None)
        if existing:
            return existing
        row = self._new(task, "proactive", "goal", "awaiting_action" if requires_reply else "notified")
        row.update(notice_id=notice_id, notice=deepcopy(payload))
        return row

    def action_request(self, task, kind):
        # A background request and the corresponding Action report are one
        # exchange. Re-entering before report persistence must not allocate twice.
        row = self.pending_notice(task.task_id)
        if row is None:
            row = next((item for item in reversed(self.rows)
                        if item["source_task_id"] == task.task_id
                        and item["status"] == "awaiting_goal" and not item.get("report_id")), None)
        if row is None:
            row = self._new(task, kind, "action", "awaiting_goal")
        row.update(status="awaiting_goal", report_kind=kind)
        return row

    def attach_report(self, task, report_id, kind):
        row = self.for_report(report_id) or self.action_request(task, kind)
        row.update(report_id=report_id, status="awaiting_goal")
        return row

    def reviewed(self, report_id, kind, *, reply="", next_goal_id=None, reply_kind=None):
        row = self.for_report(report_id)
        if row is None:
            return
        row.update(review_kind=kind, reply_excerpt=str(reply or "")[:1200])
        if reply_kind in {"suggestion", "question", "analysis"}:
            row["reply_kind"] = reply_kind
            # Whether another immediate Action response is expected is control
            # state, not something inferred later from prose in the model
            # dialogue.  Suggestions and analysis resume execution; a Goal
            # question deliberately keeps normal multi-turn discussion open.
            row["reply_required"] = reply_kind == "question"
        if next_goal_id:
            row["next_goal_id"] = next_goal_id
        # Recovery can dispatch before the reflection journal is written.
        # Journaling must not rewind that already committed boundary.
        if row["status"] not in PENDING:
            return
        row["status"] = {
            "ask": "awaiting_user", "reflection_retryable": "review_failed",
            "completed_root": "goal_completed", "blocked": "blocked",
        }.get(kind, "decision_ready")

    def dispatched(self, report_id, task, *, recovery=False):
        row = self.for_report(report_id)
        if row and row["status"] not in {"goal_completed", "terminated"}:
            row.update(status="framework_resumed" if recovery else "redispatched",
                       target_task_id=task.task_id, next_goal_id=task.goal_id,
                       goal_changed=row["goal_id"] != task.goal_id)
        # Stale pending exchanges from an earlier lease no longer apply once a new task is dispatched.
        for item in self.rows:
            if item["status"] in {"awaiting_action", "awaiting_goal"} and item["source_task_id"] != task.task_id:
                item["status"] = "superseded"

    def reply_for_task(self, task_id):
        return next((row for row in reversed(self.rows) if row.get("target_task_id") == task_id), None)

    def describe(self, row):
        return f"交流 #{row['exchange_id']}｜{LABELS[row['status']]}"

    def snapshot(self, task_id=None, *, max_exchanges=12):
        # Keep the outcome of every numbered old request addressable without
        # copying whole discussions. Consecutive IDs with the same state share
        # one range; pending exchanges and recent replies retain their details.
        ranges = []
        for row in self.rows:
            number, status = row["exchange_id"], row["status"]
            if ranges and ranges[-1]["status"] == status and ranges[-1]["last"] + 1 == number:
                ranges[-1]["last"] = number
            else:
                ranges.append({"first": number, "last": number, "status": status, "meaning": LABELS[status]})
        selected = [row for row in self.rows
                    if row["status"] in PENDING or row in self.rows[-4:]
                    or (task_id and row.get("target_task_id") == task_id)]
        omitted = 0
        if max_exchanges and len(selected) > max_exchanges:
            # Bound snapshot size in long single-round runs: prioritize current
            # task_id and the most recent tail/pending exchanges.
            must_keep_ids = {row["exchange_id"] for row in self.rows[-4:]}
            if task_id:
                task_rows = [row for row in selected if row.get("target_task_id") == task_id]
                must_keep_ids.update(row["exchange_id"] for row in task_rows[-max_exchanges:])
            kept = [row for row in selected if row["exchange_id"] in must_keep_ids]
            if len(kept) < max_exchanges:
                kept_ids = {row["exchange_id"] for row in kept}
                extras = [row for row in selected if row["exchange_id"] not in kept_ids]
                needed = max_exchanges - len(kept)
                kept_ids.update(row["exchange_id"] for row in extras[-needed:])
                kept = [row for row in selected if row["exchange_id"] in kept_ids]
            elif len(kept) > max_exchanges:
                kept = kept[-max_exchanges:]
            omitted = len(selected) - len(kept)
            selected = kept
        result = {
            "owner": "framework", "status_ranges": ranges,
            "exchanges": [{key: deepcopy(value) for key, value in row.items() if key not in {"notice", "reply_excerpt"}}
                          for row in selected],
            "note": "编号和状态由程序维护，不需模型填写。历史通知、发送确认及拒绝回执的临时等待要求"
                    "以同编号当前状态为准；已回复后派发或已替代的交流不应因旧文本再次等待或交接。"
                    "处理完成不等于任务完成，不撤销任务约束；新问题和新证据仍可正常讨论。"
                    "旧版本无编号记录仅为历史，不能单凭旧文字推断当前仍在等待；当前控制状态和派发为准。",
        }
        if omitted > 0:
            result["omitted_exchanges"] = omitted
        return result
