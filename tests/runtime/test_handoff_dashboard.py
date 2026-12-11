"""Read-only dashboard projection and HTTP response contracts."""
from __future__ import annotations

import io
import json
from types import SimpleNamespace

from sn_agent.runtime.goal_dashboard import GoalDashboard, build_dashboard_data


def test_report_and_reflection_projection_tolerates_partial_jsonl(tmp_path):
    (tmp_path / "goal_state.json").write_text(json.dumps({"tree": {
        "root_id": "g0", "focused_goal_id": "g2", "nodes": [
            {"goal_id": "g0", "description": "终极目标"},
            {"goal_id": "g1", "parent_id": "g0", "description": "已审阅目标"},
            {"goal_id": "g2", "parent_id": "g0", "description": "下一个目标"},
        ]}}))
    (tmp_path / "action_handoff.json").write_text(json.dumps({
        "state": "waiting_for_user", "current_goal_task": {"goal_id": "g2", "instruction": "下一个目标"},
        "pending_ask": {"question": "目标环境？"}}))
    (tmp_path / "goal_reflections.jsonl").write_text('\n'.join([
        'bad json', json.dumps({"goal_id": "g1", "reflection": "已经核实", "next_goal_id": "g2"}),
        json.dumps({"goal_id": "g1", "reflection": "最新判断"}), '[]']))
    (tmp_path / "observations.jsonl").write_text('\n'.join([
        json.dumps({"report_id": "old", "summary": "old"}), 'garbage',
        json.dumps({"report_id": "latest", "summary": '<script>alert("test")</script>',
                    "evidence": [{"reference": "step:2", "verified": False}]}), '{partial']))
    (tmp_path / "events.jsonl").write_text('\n'.join([
        '[]', json.dumps({"event_type": "actions_reduced", "payload": {"reason": "不要混入"}}),
        json.dumps({"event_type": "goal_reviewed", "payload": {"reason": "目标判断"}, "step": 2})]))
    data = build_dashboard_data(tmp_path)
    assert data["action_agent"]["pending_ask"]["question"] == "目标环境？"
    assert data["latest_observation"]["report_id"] == "latest"
    assert data["latest_observation"]["evidence"][0]["verified"] is False
    goals = {g["id"]: g for g in data["goals"]}
    assert [r["reflection"] for r in goals["g1"]["reflections"]] == ["最新判断", "已经核实"]
    assert goals["g2"]["reflections"] == []
    assert [e["operation"] for e in data["events"]] == ["goal_reviewed"]
    assert "action_reviews" not in data  # no implied twenty-step supervisory panel


def test_dashboard_http_is_read_only_and_uncached(tmp_path, monkeypatch):
    import sn_agent.runtime.goal.dashboard as module
    captured = {}
    def server(address, handler):
        captured["handler"] = handler
        return SimpleNamespace(server_address=(address[0], 12345), serve_forever=lambda: None,
                               shutdown=lambda: None, server_close=lambda: None)
    # 看板实际构造的是 _QuietServer（它把客户端断开的栈拦在终端之外）；
    # 打桩必须指向实际使用的类，否则会起一个真实监听端口。
    monkeypatch.setattr(module, "_QuietServer", server)
    monkeypatch.setattr(module.threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    dashboard = GoalDashboard(tmp_path, port=0)
    assert dashboard.start() == "http://127.0.0.1:12345/"
    handler_type = captured["handler"]
    for path, content_type in (
        ("/", "text/html; charset=utf-8"),
        ("/api/data?t=2", "application/json; charset=utf-8"),
        ("/usage", "text/html; charset=utf-8"),
        ("/usage?from=goal", "text/html; charset=utf-8"),
        ("/api/usage?t=2", "application/json; charset=utf-8"),
        ("/context", "text/html; charset=utf-8"),
        ("/api/context?t=2", "application/json; charset=utf-8"),
    ):
        handler = object.__new__(handler_type)
        handler.path, handler.wfile = path, io.BytesIO()
        headers, codes = {}, []
        handler.send_response = codes.append
        handler.send_header = lambda k, v: headers.update({k: v})
        handler.end_headers = lambda: None
        handler.do_GET()
        assert codes == [200]
        assert headers["Content-Type"] == content_type
        assert headers["Cache-Control"] == "no-store"
        assert int(headers["Content-Length"]) == len(handler.wfile.getvalue())
        if path == "/usage":
            assert b"/api/usage" in handler.wfile.getvalue()
        if path.startswith("/api/usage"):
            assert json.loads(handler.wfile.getvalue())["totals"]["calls"] == 0
        if path == "/context":
            assert b"/api/context" in handler.wfile.getvalue()
        if path.startswith("/api/context"):
            assert json.loads(handler.wfile.getvalue())["available"] is False  # no request compiled yet
    errors = []
    handler.send_error = errors.append
    # 用量接口精确匹配路径，相似前缀不再被当成用量接口。
    for unknown in ("/unknown", "/api/usage-x"):
        handler.path = unknown
        handler.do_GET()
    assert errors == [404, 404]
    assert not hasattr(handler_type, "do_POST")
    dashboard.stop()
