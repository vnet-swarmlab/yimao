"""看板是旁路诊断：客户端断开不得把 traceback 打进任务终端。

实证（2026-09-17）：浏览器关标签后服务端在 ``end_headers()`` 抛 BrokenPipeError，
socketserver 默认的 ``handle_error`` 用 ``traceback.print_exc()`` 把十几行栈写到
stderr，插在 agent 正在执行的轨迹中间。

这里直接测 ``handle_error`` 的契约，而不是去制造真实断连：真实竞态取决于内核
何时投递 RST，裸环境必现、pytest 下一次都没触发。一个复现不了的用例在有无修复
时都会通过，等于没有测。
"""

from __future__ import annotations

import http.client
import io
import sys
import traceback

import pytest

from sn_agent.runtime.goal.dashboard import GoalDashboard, _QuietServer


class _Probe(_QuietServer):
    """只借用 handle_error，不真正绑定端口。"""

    def __init__(self) -> None:
        pass


def _stderr_after_handling(error: BaseException) -> str:
    """在真实异常上下文里调用 handle_error，返回它写到 stderr 的内容。"""
    captured, original = io.StringIO(), sys.stderr
    sys.stderr = captured
    try:
        try:
            raise error
        except BaseException:
            _Probe().handle_error(None, ("127.0.0.1", 59000))
    finally:
        sys.stderr = original
    return captured.getvalue()


@pytest.mark.parametrize(
    "error",
    [
        BrokenPipeError(32, "Broken pipe"),
        ConnectionResetError(54, "Connection reset by peer"),
        ConnectionAbortedError(53, "Software caused connection abort"),
    ],
)
def test_client_teardown_prints_nothing(error):
    assert _stderr_after_handling(error) == ""


def test_other_errors_do_not_print_a_traceback_either():
    """真正的缺陷降级到日志文件，仍可排查，但不上任务终端。"""
    assert _stderr_after_handling(ValueError("dashboard bug")) == ""


def test_default_handler_would_have_printed_the_traceback():
    """对照组：默认实现正是把栈写到 stderr——证明上面的断言确实在测东西。"""
    captured, original = io.StringIO(), sys.stderr
    sys.stderr = captured
    try:
        try:
            raise BrokenPipeError(32, "Broken pipe")
        except BaseException:
            traceback.print_exc()
    finally:
        sys.stderr = original

    assert "BrokenPipeError" in captured.getvalue()


def _get(board, path: str):
    host, port = board.server.server_address[:2]
    connection = http.client.HTTPConnection(host, port, timeout=5)
    connection.request("GET", path)
    response = connection.getresponse()
    body = response.read()
    connection.close()
    return response.status, body


def test_live_server_still_serves_normally(tmp_path):
    board = GoalDashboard(tmp_path, host="127.0.0.1", port=0)
    board.start()
    try:
        status, body = _get(board, "/api/data")

        assert status == 200
        assert body
    finally:
        board.stop()


def test_unknown_path_still_reports_404(tmp_path):
    """静默的是连接断开，不是所有响应——404 仍须如实返回。"""
    board = GoalDashboard(tmp_path, host="127.0.0.1", port=0)
    board.start()
    try:
        assert _get(board, "/nope")[0] == 404
    finally:
        board.stop()
